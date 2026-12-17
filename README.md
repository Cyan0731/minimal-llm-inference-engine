# Minimal LLM Inference Engine & Accelerator Performance Study

A from-scratch, pure-PyTorch LLM inference engine (loading real **Qwen2.5-1.5B-Instruct** weights) built to dissect and optimize the core hardware bottlenecks of autoregressive decoding—bridging **GPU micro-architectural optimization** (CUDA Graphs, Triton Operator Fusion, Roofline Modeling) with **ASIC/NPU compiler-friendly design** (Static KV Cache, Bit-Packed Quantization, Static-Shape ONNX).

---

## Key Engineering Highlights & Hardware Mapping

While benchmarked on an **NVIDIA RTX 3090 (24GB, ~936 GB/s HBM)**, every architectural refactoring in this repo targets hardware-agnostic accelerator principles directly transferable to **NPU / ASIC inference stacks (e.g., Qualcomm Cloud AI 100 / QAIC / QNN)**:

| Optimization Implemented | Hardware Bottleneck Solved | NPU / ASIC Architectural Equivalent |
| :--- | :--- | :--- |
| **Static KV Cache & CUDA Graphs** | Eliminates Host-to-Device kernel launch overhead & dynamic memory allocation during `B=1` Decode | **AOT Static Graph Compilation (QPC / Context Binary)** & static DMA/memory planning |
| **Triton Fused Kernels (`Add+RMSNorm`, `SwiGLU`)** | Eliminates intermediate HBM read/write round-trips; keeps activations in on-chip SRAM/Registers | **On-Chip SRAM / VTCM Operator Fusion** to minimize off-chip DDR traffic & power |
| **W8A16 / W4A16 Bit-Packed Quantization** | Reduces weight memory footprint & memory-bandwidth pressure during Decode | **Low-Bit Integer Inference (INT8/INT4)** & Accuracy-vs-Memory Pareto analysis |
| **Static-Shape ONNX Export** | Zero dynamic control flow, fixed tensor shapes, explicit KV cache I/O | **Compiler-Ready IR** for AOT NPU graph compilers |

---

## 1. Static-Graph Engine, CUDA Graphs & End-to-End Triton Integration (Day 1 + Integration)

* Implemented a dependency-free `MinimalLLM` supporting **GQA**, **RoPE**, **SwiGLU**, and **pre-allocated Static KV Cache** (`index_copy_` in-place updates) to eliminate `torch.cat` memory reallocation.
* Captured the Decode step into a **CUDA Graph** and integrated custom **Triton fused kernels** (`Add+RMSNorm` and `SwiGLU`) directly into the graph execution path:
  * **Decode (`B=1`)**: Cut single-token TPOT by **1.79x** (`12.59 ms` $\rightarrow$ `7.65 ms` $\rightarrow$ **`7.02 ms`**), boosting throughput to **142.5 tok/s** and raising empirical MBU from **29.8%** to **53.5%**.
  * **Prefill (`TTFT`, `L=512`)**: Reduced end-to-end Prefill latency by **10%–17%** across batch sizes (`B=1`: `34.87 ms` $\rightarrow$ `28.90 ms`; `B=8`: `205.00 ms` $\rightarrow$ `182.92 ms`).

| Mode | Batch | TTFT (ms) | TPOT P50 (ms) | Throughput (tok/s) | MBU vs Emp (%) | AI (FLOPs/B) | Peak VRAM (GB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Eager | 1 | 34.87 | 12.59 | 79.4 | 29.8% | 1.03 | 2.91 |
| CUDAGraph | 1 | 31.72 | 7.65 | 130.7 | 49.0% | 1.03 | 2.89 |
| **CUDAGraph+Triton** | **1** | **28.90** | **7.02** | **142.5** | **53.5%** | 1.03 | 2.89 |
| Eager | 2 | 58.54 | 12.71 | 157.3 | 29.7% | 2.04 | 2.93 |
| CUDAGraph | 2 | 58.70 | 8.47 | 236.0 | 44.5% | 2.04 | 2.91 |
| **CUDAGraph+Triton** | **2** | **52.65** | **7.82** | **255.6** | **48.2%** | 2.04 | 2.91 |
| Eager | 4 | 103.87 | 13.33 | 300.0 | 28.6% | 4.04 | 3.00 |
| CUDAGraph | 4 | 103.88 | 9.11 | 438.9 | 41.8% | 4.04 | 2.98 |
| **CUDAGraph+Triton** | **4** | **92.65** | **8.44** | **473.7** | **45.1%** | 4.04 | 2.98 |
| Eager | 8 | 205.00 | 14.86 | 538.5 | 26.2% | 7.92 | 3.06 |
| CUDAGraph | 8 | 204.90 | 11.08 | 722.2 | 35.1% | 7.92 | 3.02 |
| **CUDAGraph+Triton** | **8** | **182.92** | **10.38** | **770.8** | **37.5%** | 7.92 | 3.02 |

![Day 1 Roofline](results/day1_roofline.png)

---

## 2. Custom Triton Fused Kernels Micro-Benchmark (Day 2)

Hand-wrote two memory-bound Triton kernels in `triton_kernels/triton_ops.py` to keep intermediate tensors resident in on-chip SRAM/registers:
1. **Fused Residual Add + RMSNorm**: Merges `h = x + residual` and `RMSNorm(h)` into a single pass (covering 56/57 norm layers in Qwen2.5-1.5B).
2. **Fused SwiGLU (`SiLU(gate) * up`)**: Reduces HBM tensor transfers from 5 to 3 (matching the theoretical $5/3 = \mathbf{1.67\text{x}}$ roofline limit).

| Kernel & Shape (BF16) | PyTorch Eager (ms) | Triton Fused (ms) | Speedup | Eager Eff. BW (GB/s) | Triton Eff. BW (GB/s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Add+RMSNorm Qwen1.5B (`M=1, D=1536`) | 0.0559 | 0.0051 | **10.90x** | 0.2 | 2.4 |
| Add+RMSNorm Qwen1.5B (`M=512, D=1536`) | 0.0738 | 0.0111 | **6.65x** | 85.2 | 567.0 |
| Add+RMSNorm Llama8B (`M=1, D=4096`) | 0.0554 | 0.0058 | **9.49x** | 0.6 | 5.6 |
| Add+RMSNorm Llama8B (`M=2048, D=4096`) | 0.4890 | 0.0832 | **5.88x** | 137.2 | **806.6** |
| SwiGLU Qwen1.5B (`M=1, I=8960`) | 0.0079 | 0.0045 | **1.73x** | 6.8 | 11.9 |
| SwiGLU Qwen1.5B (`M=512, I=8960`) | 0.0622 | 0.0371 | **1.68x** | 442.2 | 742.3 |
| SwiGLU Llama8B (`M=1, I=14336`) | 0.0077 | 0.0046 | **1.66x** | 11.2 | 18.6 |
| SwiGLU Llama8B (`M=2048, I=14336`) | 0.3570 | 0.2128 | **1.68x** | 493.5 | **827.9** |

* **Diagnostic Insight**: At `M=1` (Decode), the **10.90x** speedup comes from collapsing 6 eager kernel launches into 1 (eliminating CPU launch overhead). At `M=2048` (Prefill), both kernels saturate **>96%** of empirical RTX 3090 HBM bandwidth (**806–828 GB/s**).

![Day 2 Triton Benchmark](results/day2_triton_bench.png)

---

## 3. Weight-Only Quantization Ablation (W8A16 / W4A16) & Static ONNX Export (Day 3)

Implemented pure-PyTorch **Per-Channel INT8 (W8A16)** and **Group-wise Bit-Packed INT4 (W4A16, 2-in-1 `uint8` packing)**—comparing Symmetric vs. Asymmetric zero-point mapping and group sizes (`g=128` vs. `g=64`)—in `engine/quant.py` (retaining `embed_tokens` and `lm_head` in BF16), evaluated on **WikiText-2**:

| Precision | Weight Footprint (GB) | Compression | WikiText-2 PPL | Delta PPL |
| :--- | :---: | :---: | :---: | :---: |
| BF16 (Baseline) | 2.88 GB | **1.00x** | 13.021 | +0.000 |
| W8A16 (Per-Channel INT8) | 1.66 GB | **1.74x** | 13.072 | **+0.051** |
| W4A16 Sym (`g=128`) | 1.06 GB | **2.70x** | 16.028 | +3.008 |
| W4A16 Asym (`g=128`) | 1.08 GB | **2.65x** | 14.803 | +1.782 |
| **W4A16 Asym (`g=64`)** | **1.12 GB** | **2.56x** | **14.360** | **+1.340** |

* **Ablation & Trade-off Analysis**:
  * **W8A16 Sweet Spot**: Achieves **42.4% memory reduction** with `<0.4%` PPL degradation (`+0.051`) without calibration.
  * **Asymmetric + Finer Grouping**: Switching from Symmetric to Asymmetric (`g=128`) cuts 4-bit PPL error by **40.8%** (`+3.008` $\rightarrow$ `+1.782`) at only `+20 MB` zero-point overhead; further reducing group size to `g=64` lowers total error by **55.5%** (`+1.340`) while maintaining **2.56x** compression. The residual gap on a compact 1.5B model highlights why calibration-aware PTQ (e.g., AWQ/GPTQ/AdaRound) is critical for sub-8-bit production deployment.
* **NPU Compiler-Ready Export**: Exported and verified (`onnx.checker`) a static-shape GQA Decode block (`results/static_decode_block.onnx`) with fixed tensor dimensions and explicit KV cache I/O.

![Day 3 Quantization](results/day3_quant_ppl.png)

---

## Repository Structure

```text
├── engine/
│   ├── model.py              # Pure-PyTorch MinimalLLM (GQA, RoPE, SwiGLU, Static KV Cache, Triton toggle)
│   ├── roofline.py           # TTFT/TPOT/MBU profiler & Roofline visualizer
│   └── quant.py              # W8A16 & Symmetric/Asymmetric Bit-Packed W4A16 quantization modules
├── triton_kernels/
│   └── triton_ops.py         # Fused Residual+RMSNorm & Fused SwiGLU Triton kernels
├── results/                  # Generated benchmark charts & verified static ONNX graph
├── run_day1.py               # End-to-end Eager / CUDA Graph / Triton benchmark & Roofline plot
├── run_day2_triton.py        # Triton kernel correctness & effective bandwidth micro-benchmark
└── run_day3_quant_onnx.py    # W8/W4 WikiText-2 PPL ablation & static ONNX export