# run_day2_triton.py
import os
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import triton

from kernels.triton_ops import triton_fused_add_rmsnorm, triton_fused_swiglu


def eager_add_rmsnorm(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6):
    h = x + residual
    h_fp32 = h.float()
    normed = h_fp32 * torch.rsqrt(h_fp32.pow(2).mean(-1, keepdim=True) + eps)
    y = (normed * weight.float()).to(x.dtype)
    return y, h


def eager_swiglu(gate: torch.Tensor, up: torch.Tensor):
    return F.silu(gate) * up


def main():
    device = torch.device("cuda")
    dtype = torch.bfloat16

    # ---------------- 1. 數值精度驗證 ----------------
    print("=== 1. Numerical Correctness Verification (BF16) ===")
    x = torch.randn(128, 4096, device=device, dtype=dtype)
    res = torch.randn(128, 4096, device=device, dtype=dtype)
    w = torch.randn(4096, device=device, dtype=dtype)

    y_ref, h_ref = eager_add_rmsnorm(x, res, w)
    y_tri, h_tri = triton_fused_add_rmsnorm(x, res, w)
    print(f"[Add+RMSNorm] y max_abs_err = {(y_ref - y_tri).abs().max().item():.6f} | "
          f"h max_abs_err = {(h_ref - h_tri).abs().max().item():.6f}")

    g = torch.randn(128, 14336, device=device, dtype=dtype)
    u = torch.randn(128, 14336, device=device, dtype=dtype)
    s_ref = eager_swiglu(g, u)
    s_tri = triton_fused_swiglu(g, u)
    print(f"[SwiGLU]      out max_abs_err = {(s_ref - s_tri).abs().max().item():.6f}\n")

    # ---------------- 2. 效能與有效頻寬壓測 ----------------
    # 測試涵蓋 Decode (小 M) 與 Prefill (大 M) 的典型 LLM 形狀
    rmsnorm_configs = [
        ("Qwen1.5B (M=1, D=1536)", 1, 1536),
        ("Qwen1.5B (M=512, D=1536)", 512, 1536),
        ("Llama8B (M=1, D=4096)", 1, 4096),
        ("Llama8B (M=2048, D=4096)", 2048, 4096),
    ]
    swiglu_configs = [
        ("Qwen1.5B (M=1, I=8960)", 1, 8960),
        ("Qwen1.5B (M=512, I=8960)", 512, 8960),
        ("Llama8B (M=1, I=14336)", 1, 14336),
        ("Llama8B (M=2048, I=14336)", 2048, 14336),
    ]

    print("=== 2. Microbenchmark Results ===")
    print("| Kernel & Shape | Eager (ms) | Triton (ms) | Speedup | Eager Eff. BW (GB/s) | Triton Eff. BW (GB/s) |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: |")

    rms_labels, rms_speedups, rms_bw_eager, rms_bw_tri = [], [], [], []
    for name, M, N in rmsnorm_configs:
        x = torch.randn(M, N, device=device, dtype=dtype)
        res = torch.randn(M, N, device=device, dtype=dtype)
        w = torch.randn(N, device=device, dtype=dtype)

        t_eager = triton.testing.do_bench(lambda: eager_add_rmsnorm(x, res, w))
        t_tri = triton.testing.do_bench(lambda: triton_fused_add_rmsnorm(x, res, w))
        # 理論最少搬移量：讀 x, res + 寫 y, h = 4 * M * N * 2 bytes (weight 較小略計)
        min_bytes = 4 * M * N * 2
        bw_e = (min_bytes / (t_eager * 1e-3)) / 1e9
        bw_t = (min_bytes / (t_tri * 1e-3)) / 1e9
        sp = t_eager / t_tri

        print(f"| Add+RMSNorm {name} | {t_eager:.4f} | {t_tri:.4f} | **{sp:.2f}x** | {bw_e:.1f} | {bw_t:.1f} |")
        rms_labels.append(name.replace(" ", "\n"))
        rms_speedups.append(sp)
        rms_bw_eager.append(bw_e)
        rms_bw_tri.append(bw_t)

    swi_labels, swi_speedups = [], []
    for name, M, N in swiglu_configs:
        g = torch.randn(M, N, device=device, dtype=dtype)
        u = torch.randn(M, N, device=device, dtype=dtype)

        t_eager = triton.testing.do_bench(lambda: eager_swiglu(g, u))
        t_tri = triton.testing.do_bench(lambda: triton_fused_swiglu(g, u))
        # 理論最少搬移量：讀 gate, up + 寫 out = 3 * M * N * 2 bytes
        min_bytes = 3 * M * N * 2
        bw_e = (min_bytes / (t_eager * 1e-3)) / 1e9
        bw_t = (min_bytes / (t_tri * 1e-3)) / 1e9
        sp = t_eager / t_tri

        print(f"| SwiGLU {name} | {t_eager:.4f} | {t_tri:.4f} | **{sp:.2f}x** | {bw_e:.1f} | {bw_t:.1f} |")
        swi_labels.append(name.replace(" ", "\n"))
        swi_speedups.append(sp)

    # ---------------- 3. 繪製加速比圖表 ----------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), dpi=150)

    x1 = np.arange(len(rms_labels))
    b1 = ax1.bar(x1, rms_speedups, width=0.5, color="#0275d8", alpha=0.9)
    ax1.axhline(1.0, color="gray", linestyle="--", linewidth=1)
    ax1.bar_label(b1, fmt="%.2fx", padding=3, fontsize=9, fontweight="bold")
    ax1.set_title("Fused Residual + RMSNorm Speedup (vs. PyTorch Eager)", fontsize=11, fontweight="bold")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(rms_labels, fontsize=8.5)
    ax1.set_ylabel("Speedup (x)")
    ax1.set_ylim(0, max(rms_speedups) * 1.25)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    x2 = np.arange(len(swi_labels))
    b2 = ax2.bar(x2, swi_speedups, width=0.5, color="#5cb85c", alpha=0.9)
    ax2.axhline(1.0, color="gray", linestyle="--", linewidth=1)
    ax2.bar_label(b2, fmt="%.2fx", padding=3, fontsize=9, fontweight="bold")
    ax2.set_title("Fused SwiGLU Speedup (vs. PyTorch Eager)", fontsize=11, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(swi_labels, fontsize=8.5)
    ax2.set_ylabel("Speedup (x)")
    ax2.set_ylim(0, max(swi_speedups) * 1.25)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)

    plt.tight_layout()
    os.makedirs("results", exist_ok=True)
    out_path = "results/day2_triton_bench.png"
    plt.savefig(out_path)
    print(f"\n[Saved] Triton benchmark chart -> {out_path}")


if __name__ == "__main__":
    main()