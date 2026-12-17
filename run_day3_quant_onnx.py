# run_day3_quant_onnx.py
import copy
import math
import os
import matplotlib.pyplot as plt
import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from engine.quant import get_model_weight_gb, quantize_model


@torch.no_grad()
def eval_wikitext2_ppl(model, tokenizer, device="cuda", seq_len=512, max_chunks=24) -> float:
    """在 WikiText-2 test set 計算標準 Perplexity"""
    dataset = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(dataset["text"])
    enc = tokenizer(text, return_tensors="pt").input_ids[0]

    nlls = []
    num_chunks = min(max_chunks, enc.size(0) // seq_len)
    for i in range(num_chunks):
        chunk = enc[i * seq_len : (i + 1) * seq_len].unsqueeze(0).to(device)
        outputs = model(chunk)
        logits = outputs.logits if hasattr(outputs, "logits") else outputs
        shift_logits = logits[:, :-1, :].contiguous().float()
        shift_labels = chunk[:, 1:].contiguous()
        loss = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        nlls.append(loss.item())

    return math.exp(sum(nlls) / len(nlls))


# ==============================================================================
# Static-Shape ONNX Export Wrapper (對應高通 QAIC / QNN AOT 靜態圖輸入標準)
# ==============================================================================
class StaticDecodeAttentionExport(nn.Module):
    """單層 GQA Static KV Cache Decode Block（固定形狀輸入輸出，零動態控制流）"""
    def __init__(self, hidden_size=1536, num_heads=12, num_kv_heads=2, max_seq_len=512):
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = hidden_size // num_heads
        self.q_proj = nn.Linear(hidden_size, num_heads * self.head_dim, bias=True)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * self.head_dim, bias=True)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * self.head_dim, bias=True)
        self.o_proj = nn.Linear(num_heads * self.head_dim, hidden_size, bias=False)
        self.max_seq_len = max_seq_len

    def forward(self, hidden_states, past_k, past_v, attn_mask):
        # hidden_states: [1, 1, D], past_k/v: [1, H_kv, S-1, Dh], attn_mask: [1, 1, 1, S]
        B, T, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)

        present_k = torch.cat([past_k, k], dim=2)
        present_v = torch.cat([past_v, v], dim=2)

        # GQA repeat_interleave (靜態展開)
        repeat = self.num_heads // self.num_kv_heads
        k_exp = present_k.repeat_interleave(repeat, dim=1)
        v_exp = present_v.repeat_interleave(repeat, dim=1)

        scores = torch.matmul(q, k_exp.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores + attn_mask
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v_exp).transpose(1, 2).contiguous().view(B, T, -1)
        return self.o_proj(out), present_k, present_v


def export_static_onnx(out_path="results/static_decode_block.onnx"):
    print("\n=== 2. Static-Shape ONNX Graph Export (NPU Compiler-Ready) ===")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    block = StaticDecodeAttentionExport().eval()

    # 全靜態形狀 Dummy Inputs (B=1, T=1, Past=511 -> Total=512)
    hidden_states = torch.randn(1, 1, 1536)
    past_k = torch.randn(1, 2, 511, 128)
    past_v = torch.randn(1, 2, 511, 128)
    attn_mask = torch.zeros(1, 1, 1, 512)

    torch.onnx.export(
        block,
        (hidden_states, past_k, past_v, attn_mask),
        out_path,
        input_names=["hidden_states", "past_k", "past_v", "attn_mask"],
        output_names=["hidden_out", "present_k", "present_v"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    model_onnx = onnx.load(out_path)
    onnx.checker.check_model(model_onnx)
    size_mb = os.path.getsize(out_path) / (1024 ** 2)
    print(f"[PASS] Exported & verified static ONNX graph -> {out_path} ({size_mb:.2f} MB)")


def main():
    model_id = "Qwen/Qwen2.5-1.5B-Instruct"
    device = "cuda"
    print(f"=== 1. Quantization & WikiText-2 Perplexity ({model_id}) ===")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    base_model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16).to(device).eval()

    results = []
    # 1. BF16 Baseline
    bf16_gb = get_model_weight_gb(base_model)
    bf16_ppl = eval_wikitext2_ppl(base_model, tokenizer, device=device)
    results.append(("BF16 (Baseline)", bf16_gb, 1.0, bf16_ppl, 0.0))

    # 2. W8A16 (Per-Channel INT8)
    m_w8 = quantize_model(copy.deepcopy(base_model), mode="w8a16").eval()
    w8_gb = get_model_weight_gb(m_w8)
    w8_ppl = eval_wikitext2_ppl(m_w8, tokenizer, device=device)
    results.append(("W8A16 (INT8)", w8_gb, bf16_gb / w8_gb, w8_ppl, w8_ppl - bf16_ppl))
    del m_w8
    torch.cuda.empty_cache()

    # 3. W4A16 (Group-128 Bit-Packed INT4)
    m_w4 = quantize_model(copy.deepcopy(base_model), mode="w4a16", group_size=128).eval()
    w4_gb = get_model_weight_gb(m_w4)
    w4_ppl = eval_wikitext2_ppl(m_w4, tokenizer, device=device)
    results.append(("W4A16 (INT4, g=128)", w4_gb, bf16_gb / w4_gb, w4_ppl, w4_ppl - bf16_ppl))
    del m_w4, base_model
    torch.cuda.empty_cache()

    print("\n| Precision | Weight Footprint (GB) | Compression | WikiText-2 PPL | Delta PPL |")
    print("| :--- | :---: | :---: | :---: | :---: |")
    for name, gb, comp, ppl, dppl in results:
        print(f"| {name} | {gb:.2f} GB | **{comp:.2f}x** | {ppl:.3f} | {dppl:+.3f} |")

    # 繪製 Memory vs. PPL 權衡圖
    names = [r[0] for r in results]
    gbs = [r[1] for r in results]
    ppls = [r[3] for r in results]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
    b1 = ax1.bar(names, gbs, width=0.5, color=["#6c757d", "#0275d8", "#5cb85c"])
    ax1.bar_label(b1, fmt="%.2f GB", padding=3, fontweight="bold")
    ax1.set_title("Model Weight Footprint (Lower is Better)", fontweight="bold")
    ax1.set_ylabel("Memory (GB)")
    ax1.set_ylim(0, max(gbs) * 1.25)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    b2 = ax2.bar(names, ppls, width=0.5, color=["#6c757d", "#0275d8", "#5cb85c"])
    ax2.bar_label(b2, fmt="%.2f", padding=3, fontweight="bold")
    ax2.set_title("WikiText-2 Perplexity (Lower is Better)", fontweight="bold")
    ax2.set_ylabel("Perplexity")
    ax2.set_ylim(0, max(ppls) * 1.25)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)

    plt.tight_layout()
    os.makedirs("results", exist_ok=True)
    plt.savefig("results/day3_quant_ppl.png")
    print("\n[Saved] Quantization chart -> results/day3_quant_ppl.png")

    # 導出靜態 ONNX 圖
    export_static_onnx()


if __name__ == "__main__":
    main()