# engine/model.py
from dataclasses import dataclass
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from triton_kernels.triton_ops import triton_fused_add_rmsnorm, triton_fused_swiglu
    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


@dataclass
class ModelConfig:
    vocab_size: int = 151936
    hidden_size: int = 1536
    intermediate_size: int = 8960
    num_hidden_layers: int = 28
    num_attention_heads: int = 12
    num_key_value_heads: int = 2
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    max_seq_len: int = 2048
    qkv_bias: bool = True
    tie_word_embeddings: bool = True

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_fp32 = x.float()
        normed = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(orig_dtype)


def precompute_rope(head_dim: int, max_seq_len: int, theta: float, device: torch.device):
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(max_seq_len, device=device).float()
    emb = torch.outer(t, freqs)
    emb = torch.cat((emb, emb), dim=-1)
    return emb.cos(), emb.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, D], cos/sin: [1, 1, T, D]
    half = x.shape[-1] // 2
    x_rot = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return (x * cos + x_rot * sin).to(x.dtype)


class StaticKVCache:
    """純張量預配置 Static KV Cache，支援 CUDA Graph 靜態指標重播。"""

    def __init__(self, cfg: ModelConfig, max_batch_size: int, max_seq_len: int, dtype: torch.dtype, device: torch.device):
        shape = (max_batch_size, cfg.num_key_value_heads, max_seq_len, cfg.head_dim)
        self.k_cache = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(cfg.num_hidden_layers)]
        self.v_cache = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(cfg.num_hidden_layers)]

    def update(self, layer_idx: int, input_pos: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        # 使用 index_copy_ 在固定位址原地寫入，零 torch.cat、相容 CUDA Graphs
        bsz = k.shape[0]
        self.k_cache[layer_idx][:bsz].index_copy_(2, input_pos, k)
        self.v_cache[layer_idx][:bsz].index_copy_(2, input_pos, v)
        return self.k_cache[layer_idx][:bsz], self.v_cache[layer_idx][:bsz]


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.n_heads = cfg.num_attention_heads
        self.n_kv_heads = cfg.num_key_value_heads
        self.n_rep = self.n_heads // self.n_kv_heads
        self.head_dim = cfg.head_dim

        self.q_proj = nn.Linear(cfg.hidden_size, self.n_heads * self.head_dim, bias=cfg.qkv_bias)
        self.k_proj = nn.Linear(cfg.hidden_size, self.n_kv_heads * self.head_dim, bias=cfg.qkv_bias)
        self.v_proj = nn.Linear(cfg.hidden_size, self.n_kv_heads * self.head_dim, bias=cfg.qkv_bias)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, cfg.hidden_size, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        input_pos: torch.Tensor,
        kv_cache: StaticKVCache,
        attn_mask: Optional[torch.Tensor] = None,
        is_causal: bool = False,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        k_all, v_all = kv_cache.update(self.layer_idx, input_pos, k, v)
        if is_causal:
            # Prefill 階段直接用當前連續 k, v 走 FlashAttention
            k_attn, v_attn = k, v
        else:
            k_attn, v_attn = k_all, v_all

        if self.n_rep > 1:
            k_attn = k_attn.repeat_interleave(self.n_rep, dim=1)
            v_attn = v_attn.repeat_interleave(self.n_rep, dim=1)

        out = F.scaled_dot_product_attention(q, k_attn, v_attn, attn_mask=attn_mask, is_causal=is_causal)
        return self.o_proj(out.transpose(1, 2).contiguous().view(bsz, seq_len, -1))


class SwiGLUMLP(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.use_triton = False
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_triton:
            return self.down_proj(triton_fused_swiglu(self.gate_proj(x), self.up_proj(x)))
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderBlock(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_idx: int):
        super().__init__()
        self.use_triton = False
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = Attention(cfg, layer_idx)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = SwiGLUMLP(cfg)

    def forward(self, x, cos, sin, input_pos, kv_cache, attn_mask=None, is_causal=False, residual=None):
        if self.use_triton:
            if residual is None:
                residual = x
                normed = self.input_layernorm(x)
            else:
                normed, residual = triton_fused_add_rmsnorm(
                    x, residual, self.input_layernorm.weight, self.input_layernorm.eps
                )
            attn_out = self.self_attn(normed, cos, sin, input_pos, kv_cache, attn_mask, is_causal)
            normed, residual = triton_fused_add_rmsnorm(
                attn_out, residual, self.post_attention_layernorm.weight, self.post_attention_layernorm.eps
            )
            mlp_out = self.mlp(normed)
            return mlp_out, residual

        x = x + self.self_attn(self.input_layernorm(x), cos, sin, input_pos, kv_cache, attn_mask, is_causal)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class MinimalLLM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.config = cfg
        self.use_triton = False
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([DecoderBlock(cfg, i) for i in range(cfg.num_hidden_layers)])
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        self.register_buffer("cos_cached", None, persistent=False)
        self.register_buffer("sin_cached", None, persistent=False)

    def set_use_triton(self, enabled: bool):
        if enabled and not HAS_TRITON:
            raise RuntimeError("Triton is not available in this environment (run in WSL2/Linux).")
        self.use_triton = enabled
        for layer in self.layers:
            layer.use_triton = enabled
            layer.mlp.use_triton = enabled

    def init_rope(self, max_seq_len: int, device: torch.device, dtype: torch.dtype):
        cos, sin = precompute_rope(self.config.head_dim, max_seq_len, self.config.rope_theta, device)
        self.cos_cached = cos.to(dtype)
        self.sin_cached = sin.to(dtype)

    def forward(
        self,
        input_ids: torch.Tensor,
        input_pos: torch.Tensor,
        kv_cache: StaticKVCache,
        attn_mask: Optional[torch.Tensor] = None,
        is_causal: bool = False,
    ) -> torch.Tensor:
        x = self.embed_tokens(input_ids)
        cos = self.cos_cached[input_pos].unsqueeze(0).unsqueeze(0)
        sin = self.sin_cached[input_pos].unsqueeze(0).unsqueeze(0)

        if self.use_triton:
            residual = None
            for layer in self.layers:
                x, residual = layer(x, cos, sin, input_pos, kv_cache, attn_mask, is_causal, residual=residual)
            x, _ = triton_fused_add_rmsnorm(
                x[:, -1:, :].contiguous(),
                residual[:, -1:, :].contiguous(),
                self.norm.weight,
                self.norm.eps,
            )
            return self.lm_head(x)

        for layer in self.layers:
            x = layer(x, cos, sin, input_pos, kv_cache, attn_mask, is_causal)
        x = self.norm(x[:, -1:, :])
        return self.lm_head(x)


def load_minimal_llm(model_id: str, dtype: torch.dtype, device: torch.device, max_seq_len: int = 2048) -> MinimalLLM:
    """從 HuggingFace 載入真實 Qwen2.5 或 Llama 權重至純 PyTorch 引擎。"""
    from transformers import AutoModelForCausalLM

    hf_model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype)
    hc = hf_model.config
    qkv_bias = hf_model.model.layers[0].self_attn.q_proj.bias is not None

    cfg = ModelConfig(
        vocab_size=hc.vocab_size,
        hidden_size=hc.hidden_size,
        intermediate_size=hc.intermediate_size,
        num_hidden_layers=hc.num_hidden_layers,
        num_attention_heads=hc.num_attention_heads,
        num_key_value_heads=getattr(hc, "num_key_value_heads", hc.num_attention_heads),
        rms_norm_eps=getattr(hc, "rms_norm_eps", 1e-6),
        rope_theta=getattr(hc, "rope_theta", 10000.0),
        max_seq_len=max_seq_len,
        qkv_bias=qkv_bias,
        tie_word_embeddings=getattr(hc, "tie_word_embeddings", False),
    )

    model = MinimalLLM(cfg).to(dtype=dtype)
    # 權重名稱直接對齊 HuggingFace (移除外層 "model." 前綴)
    sd = {k.replace("model.", ""): v for k, v in hf_model.state_dict().items()}
    model.load_state_dict(sd, strict=False)
    del hf_model, sd
    torch.cuda.empty_cache()

    model = model.to(device).eval()
    model.init_rope(max_seq_len, device, dtype)
    return model