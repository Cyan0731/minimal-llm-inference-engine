# engine/roofline.py
from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn


# 常見 GPU 規格表：(Spec Peak Memory BW [GB/s], Peak FP16/BF16 Tensor TFLOPS [Dense])
GPU_SPECS: Dict[str, Tuple[float, float]] = {
    "H100 SXM": (3350.0, 989.0),
    "H100 PCIe": (2000.0, 756.0),
    "H100": (3350.0, 989.0),
    "A100-SXM4-80GB": (2039.0, 312.0),
    "A100-PCIE-80GB": (1935.0, 312.0),
    "A100-SXM4-40GB": (1555.0, 312.0),
    "A100": (1935.0, 312.0),
    "L40S": (864.0, 362.0),
    "L4": (300.0, 121.0),
    "RTX 5090": (1792.0, 209.5),
    "RTX 4090": (1008.0, 165.2),
    "RTX 4080": (716.8, 97.5),
    "RTX 3090": (936.2, 71.0),
    "RTX 3080": (760.3, 59.5),
    "T4": (300.0, 65.0),
}


def detect_gpu_spec(
    override_bw_gbs: Optional[float] = None,
    override_tflops: Optional[float] = None,
) -> Tuple[str, float, float]:
    name = torch.cuda.get_device_name(0)
    spec_bw, spec_tflops = 0.0, 0.0
    for key, (bw, tflops) in GPU_SPECS.items():
        if key.lower() in name.lower():
            spec_bw, spec_tflops = bw, tflops
            break
    if override_bw_gbs is not None:
        spec_bw = override_bw_gbs
    if override_tflops is not None:
        spec_tflops = override_tflops
    return name, spec_bw, spec_tflops


@torch.inference_mode()
def measure_empirical_bandwidth(
    size_mb: int = 512, warmup: int = 10, iters: int = 50
) -> float:
    """
    透過大於 L2 Cache 的張量複製量測該卡實際可達到的 HBM 記憶體頻寬 (GB/s)。
    每次 copy_ 產生 1 次讀取 + 1 次寫入 = 2 * size_bytes 的 HBM 流量。
    """
    num_elems = (size_mb * 1024 * 1024) // 2  # fp16 = 2 bytes
    src = torch.empty(num_elems, dtype=torch.float16, device="cuda")
    dst = torch.empty_like(src)
    total_bytes = 2 * src.numel() * src.element_size()

    for _ in range(warmup):
        dst.copy_(src)
    torch.cuda.synchronize()

    start_ev = torch.cuda.Event(enable_timing=True)
    end_ev = torch.cuda.Event(enable_timing=True)

    start_ev.record()
    for _ in range(iters):
        dst.copy_(src)
    end_ev.record()
    torch.cuda.synchronize()

    avg_sec = (start_ev.elapsed_time(end_ev) / 1000.0) / iters
    del src, dst
    torch.cuda.empty_cache()
    return (total_bytes / avg_sec) / 1e9


def get_active_decode_weights(model: nn.Module) -> Tuple[int, int]:
    """
    計算單步 Decode 實際從 HBM 完整讀取的權重參數量與位元組數。
    若 tie_word_embeddings=False，排除 embed_tokens（僅查表 B 列，不掃描整張矩陣），
    保留 lm_head；若為 True，embed_tokens 即 lm_head，保留計入。
    """
    tied = bool(getattr(model.config, "tie_word_embeddings", False))
    active_params = 0
    active_bytes = 0
    for name, param in model.named_parameters():
        if (not tied) and ("embed_tokens" in name):
            continue
        active_params += param.numel()
        active_bytes += param.numel() * param.element_size()
    return active_params, active_bytes


@dataclass
class DecodeRooflineReport:
    active_weight_gb: float
    avg_kv_read_mb: float
    total_bytes_per_step_gb: float
    flops_per_step_gflop: float
    arithmetic_intensity: float
    ridge_point: float
    bottleneck: str
    spec_bw_gbs: float
    empirical_bw_gbs: float
    ideal_tpot_spec_ms: float
    ideal_tpot_empirical_ms: float
    achieved_bw_gbs: float
    mbu_spec_pct: float
    mbu_empirical_pct: float


def analyze_decode_roofline(
    model: nn.Module,
    batch_size: int,
    prompt_len: int,
    gen_len: int,
    kv_dtype: torch.dtype,
    measured_tpot_ms: float,
    spec_bw_gbs: float,
    spec_tflops: float,
    empirical_bw_gbs: float,
) -> DecodeRooflineReport:
    cfg = model.config
    num_layers = cfg.num_hidden_layers
    num_q_heads = cfg.num_attention_heads
    num_kv_heads = getattr(cfg, "num_key_value_heads", num_q_heads)
    head_dim = getattr(cfg, "head_dim", cfg.hidden_size // num_q_heads)
    kv_bytes_per_elem = torch.tensor([], dtype=kv_dtype).element_size()

    active_params, weight_bytes = get_active_decode_weights(model)

    # Decode 過程第 t 步序列長度為 prompt_len + t + 1，平均長度為 prompt_len + (gen_len + 1) / 2
    avg_seq_len = prompt_len + (gen_len + 1) / 2.0
    # KV Cache 讀取量：2 (K & V) * layers * B * H_kv * avg_seq_len * head_dim * dtype_bytes
    kv_read_bytes = (
        2 * num_layers * batch_size * num_kv_heads * avg_seq_len * head_dim * kv_bytes_per_elem
    )
    total_bytes_per_step = weight_bytes + kv_read_bytes

    # Decode 單步 FLOPs = 線性層 (2 * B * N_params) + Attention (4 * B * L * H_q * avg_seq * D)
    linear_flops = 2.0 * batch_size * active_params
    attn_flops = 4.0 * batch_size * num_layers * num_q_heads * avg_seq_len * head_dim
    total_flops = linear_flops + attn_flops

    ai = total_flops / total_bytes_per_step
    bw_ref = spec_bw_gbs if spec_bw_gbs > 0 else empirical_bw_gbs
    ridge = (spec_tflops * 1e3 / bw_ref) if (spec_tflops > 0 and bw_ref > 0) else 0.0
    bottleneck = (
        "Memory-Bandwidth Bound"
        if (ridge == 0.0 or ai < ridge)
        else "Compute Bound"
    )

    achieved_bw_gbs = (total_bytes_per_step / (measured_tpot_ms / 1000.0)) / 1e9
    ideal_tpot_spec_ms = (
        (total_bytes_per_step / (spec_bw_gbs * 1e9)) * 1000.0 if spec_bw_gbs > 0 else 0.0
    )
    ideal_tpot_emp_ms = (total_bytes_per_step / (empirical_bw_gbs * 1e9)) * 1000.0

    mbu_spec = (achieved_bw_gbs / spec_bw_gbs * 100.0) if spec_bw_gbs > 0 else 0.0
    mbu_emp = (achieved_bw_gbs / empirical_bw_gbs * 100.0) if empirical_bw_gbs > 0 else 0.0

    return DecodeRooflineReport(
        active_weight_gb=weight_bytes / 1e9,
        avg_kv_read_mb=kv_read_bytes / 1e6,
        total_bytes_per_step_gb=total_bytes_per_step / 1e9,
        flops_per_step_gflop=total_flops / 1e9,
        arithmetic_intensity=ai,
        ridge_point=ridge,
        bottleneck=bottleneck,
        spec_bw_gbs=spec_bw_gbs,
        empirical_bw_gbs=empirical_bw_gbs,
        ideal_tpot_spec_ms=ideal_tpot_spec_ms,
        ideal_tpot_empirical_ms=ideal_tpot_emp_ms,
        achieved_bw_gbs=achieved_bw_gbs,
        mbu_spec_pct=mbu_spec,
        mbu_empirical_pct=mbu_emp,
    )