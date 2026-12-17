# run_day1.py
import argparse
import os
import statistics
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch

from engine.model import HAS_TRITON, MinimalLLM, ModelConfig, StaticKVCache, load_minimal_llm
from engine.roofline import analyze_decode_roofline, detect_gpu_spec, measure_empirical_bandwidth


@torch.inference_mode()
def benchmark_decode(
    model: MinimalLLM,
    batch_size: int,
    prompt_len: int,
    gen_len: int,
    use_cudagraph: bool,
    dtype: torch.dtype,
    device: torch.device,
) -> Tuple[float, float, float]:
    """回傳 (ttft_ms, tpot_p50_ms, peak_vram_gb)。"""
    max_seq_len = prompt_len + gen_len + 16
    kv_cache = StaticKVCache(model.config, batch_size, max_seq_len, dtype, device)

    input_ids = torch.randint(0, model.config.vocab_size, (batch_size, prompt_len), device=device)
    prefill_pos = torch.arange(prompt_len, device=device, dtype=torch.long)

    # ---- 1. Prefill 計時 ----
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    # Warmup Prefill
    _ = model(input_ids, prefill_pos, kv_cache, is_causal=True)
    torch.cuda.synchronize()

    ev0.record()
    logits = model(input_ids, prefill_pos, kv_cache, is_causal=True)
    next_token = logits[:, -1:, :].argmax(dim=-1)
    ev1.record()
    torch.cuda.synchronize()
    ttft_ms = ev0.elapsed_time(ev1)

    # ---- 2. 準備靜態 Decode 輸入緩衝區與 Mask ----
    static_token = next_token.clone()
    static_pos = torch.tensor([prompt_len], device=device, dtype=torch.long)
    # 預先建立 [1, 1, 1, max_seq_len] 的布林遮罩（True 代表可 Attend）
    static_mask = torch.zeros((1, 1, 1, max_seq_len), dtype=torch.bool, device=device)
    static_mask[..., : prompt_len + 1] = True

    graph = None
    static_out = None
    if use_cudagraph:
        # CUDA Graph 錄製前必須在專屬 Stream 做 Warmup
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                _ = model(static_token, static_pos, kv_cache, attn_mask=static_mask, is_causal=False)
        torch.cuda.current_stream().wait_stream(s)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_out = model(static_token, static_pos, kv_cache, attn_mask=static_mask, is_causal=False)

    # ---- 3. Decode 迴圈計時 ----
    decode_events = [torch.cuda.Event(enable_timing=True) for _ in range(gen_len)]
    ev_dec_start = torch.cuda.Event(enable_timing=True)
    torch.cuda.reset_peak_memory_stats(device)

    ev_dec_start.record()
    for step in range(gen_len):
        cur_pos = prompt_len + step
        static_pos.fill_(cur_pos)
        static_mask[..., cur_pos] = True

        if use_cudagraph:
            graph.replay()
            static_token.copy_(static_out[:, -1:, :].argmax(dim=-1))
        else:
            out = model(static_token, static_pos, kv_cache, attn_mask=static_mask, is_causal=False)
            static_token = out[:, -1:, :].argmax(dim=-1)

        decode_events[step].record()

    torch.cuda.synchronize()
    peak_vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3)

    itls = []
    prev = ev_dec_start
    for ev in decode_events:
        itls.append(prev.elapsed_time(ev))
        prev = ev

    tpot_p50 = statistics.median(itls)
    return ttft_ms, tpot_p50, peak_vram_gb


def plot_results(results: List[Dict], gpu_name: str, spec_bw: float, spec_tflops: float, out_path: str):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), dpi=150)

    modes_cfg = [
        ("Eager", "#d9534f", "o"),
        ("CUDAGraph", "#0275d8", "s"),
        ("CUDAGraph+Triton", "#5cb85c", "^"),
    ]
    active_modes = [m for m in modes_cfg if any(r["mode"] == m[0] for r in results)]

    # --- 左圖：Roofline Model ---
    ai_range = np.logspace(-0.5, 3, 200)
    bw_roof = ai_range * spec_bw / 1e3  # TFLOP/s
    compute_roof = np.full_like(ai_range, spec_tflops)
    roofline = np.minimum(bw_roof, compute_roof)

    ax1.loglog(ai_range, roofline, "k-", linewidth=2.2, label=f"{gpu_name} Roofline")
    ridge = (spec_tflops * 1e3) / spec_bw
    ax1.axvline(ridge, color="gray", linestyle="--", alpha=0.6, label=f"Ridge Point ({ridge:.1f} FLOPs/B)")

    for mode, color, marker in active_modes:
        pts = [r for r in results if r["mode"] == mode]
        ais = [r["ai"] for r in pts]
        tflops = [r["achieved_tflops"] for r in pts]
        ax1.scatter(ais, tflops, color=color, marker=marker, s=75, zorder=5, label=f"Decode ({mode})")
        if mode == active_modes[-1][0]:
            for r in pts:
                ax1.annotate(f"B={r['bsz']}", (r["ai"], r["achieved_tflops"]), textcoords="offset points", xytext=(6, 4), fontsize=8)

    ax1.set_title("Decode Stage Roofline Analysis", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Arithmetic Intensity (FLOPs / Byte)")
    ax1.set_ylabel("Attainable Performance (TFLOP/s)")
    ax1.grid(True, which="both", linestyle=":", alpha=0.5)
    ax1.legend(loc="lower right", fontsize=8.5)

    # --- 右圖：MBU (%) ---
    bszs = sorted(list({r["bsz"] for r in results}))
    x = np.arange(len(bszs))
    n_modes = len(active_modes)
    w = 0.75 / n_modes

    for idx, (mode, color, _) in enumerate(active_modes):
        offset = (idx - (n_modes - 1) / 2) * w
        vals = [next(r["mbu_emp"] for r in results if r["mode"] == mode and r["bsz"] == b) for b in bszs]
        bars = ax2.bar(x + offset, vals, w, label=mode, color=color, alpha=0.88)
        ax2.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=7.5)

    ax2.set_title("Model Bandwidth Utilization (vs. Empirical BW)", fontsize=12, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"Batch = {b}" for b in bszs])
    ax2.set_ylabel("Decode MBU (%)")
    ax2.set_ylim(0, 105)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.legend(fontsize=9)

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path)
    print(f"\n[Saved] Roofline & MBU chart -> {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Day 1: Standalone Engine & CUDA Graph Roofline Suite")
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--mock", action="store_true", help="免下載權重，使用 Qwen2.5-1.5B 規格隨機初始化")
    parser.add_argument("--prompt-len", type=int, default=512)
    parser.add_argument("--gen-len", type=int, default=128)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 2, 4, 8])
    args = parser.parse_args()

    device = torch.device("cuda")
    dtype = torch.bfloat16
    gpu_name, spec_bw, spec_tflops = detect_gpu_spec()
    emp_bw = measure_empirical_bandwidth()
    print(f"[Hardware] {gpu_name} | Spec BW: {spec_bw:.1f} GB/s | Empirical BW: {emp_bw:.1f} GB/s | Peak TFLOPS: {spec_tflops:.1f}")

    if args.mock:
        print("[Model] Initializing Mock Qwen2.5-1.5B architecture...")
        cfg = ModelConfig(max_seq_len=args.prompt_len + args.gen_len + 32)
        model = MinimalLLM(cfg).to(device=device, dtype=dtype).eval()
        model.init_rope(cfg.max_seq_len, device, dtype)
    else:
        print(f"[Model] Loading {args.model_id} into MinimalLLM...")
        model = load_minimal_llm(args.model_id, dtype, device, max_seq_len=args.prompt_len + args.gen_len + 32)

    results = []
    print("\n| Mode | Batch | TTFT (ms) | TPOT P50 (ms) | Throughput (tok/s) | MBU vs Emp (%) | AI (FLOPs/B) | Peak VRAM (GB) |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    run_modes = [("Eager", False, False), ("CUDAGraph", True, False)]
    if HAS_TRITON:
        run_modes.append(("CUDAGraph+Triton", True, True))

    for bsz in args.batch_sizes:
        for mode, use_cg, use_tri in run_modes:
            model.set_use_triton(use_tri)
            ttft, tpot, vram = benchmark_decode(model, bsz, args.prompt_len, args.gen_len, use_cg, dtype, device)
            rep = analyze_decode_roofline(
                model=model,
                batch_size=bsz,
                prompt_len=args.prompt_len,
                gen_len=args.gen_len,
                kv_dtype=dtype,
                measured_tpot_ms=tpot,
                spec_bw_gbs=spec_bw,
                spec_tflops=spec_tflops,
                empirical_bw_gbs=emp_bw,
            )
            tput = (bsz * 1000.0) / tpot
            achieved_tflops = (rep.flops_per_step_gflop / (tpot / 1000.0)) / 1e3
            print(f"| {mode} | {bsz} | {ttft:.2f} | {tpot:.2f} | {tput:.1f} | {rep.mbu_empirical_pct:.1f}% | {rep.arithmetic_intensity:.2f} | {vram:.2f} |")
            results.append({
                "mode": mode,
                "bsz": bsz,
                "tpot": tpot,
                "mbu_emp": rep.mbu_empirical_pct,
                "ai": rep.arithmetic_intensity,
                "achieved_tflops": achieved_tflops,
            })

    if spec_bw > 0 and spec_tflops > 0:
        plot_results(results, gpu_name, spec_bw, spec_tflops, "results/day1_roofline.png")


if __name__ == "__main__":
    main()