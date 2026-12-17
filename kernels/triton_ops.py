# kernels/triton_ops.py
import torch
import triton
import triton.language as tl


# ==============================================================================
# 1. Fused Residual Add + RMSNorm Kernel
#    h = x + residual
#    y = (h / sqrt(mean(h^2) + eps)) * weight
#    單次 Kernel 同時輸出 y (供下一層使用) 與 h (更新後的 residual)
# ==============================================================================
@triton.jit
def _fused_add_rmsnorm_kernel(
    X_ptr,
    RES_ptr,
    W_ptr,
    Y_ptr,
    H_ptr,
    stride_row,
    N: tl.constexpr,
    eps: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    # 每個 Triton Program (Block) 負責處理 1 個 token (1 個 row)
    row_idx = tl.program_id(0)
    row_offset = row_idx * stride_row
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N

    # 1. 從 HBM 讀取 x 與 residual，升精度到 FP32 確保累加與開根號數值穩定
    x = tl.load(X_ptr + row_offset + cols, mask=mask, other=0.0).to(tl.float32)
    res = tl.load(RES_ptr + row_offset + cols, mask=mask, other=0.0).to(tl.float32)

    # 2. 在片上 SRAM / Register 完成 Residual Add，並寫回更新後的 residual (H_ptr)
    h = x + res
    tl.store(H_ptr + row_offset + cols, h.to(X_ptr.dtype.element_ty), mask=mask)

    # 3. 直接利用留在 Register 裡的 h 計算 RMSNorm（零額外 HBM 讀取）
    var = tl.sum(h * h, axis=0) / N
    rstd = tl.rsqrt(var + eps)

    w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y = h * rstd * w

    # 4. 降回原始精度 (BF16/FP16) 寫回 HBM
    tl.store(Y_ptr + row_offset + cols, y.to(Y_ptr.dtype.element_ty), mask=mask)


def triton_fused_add_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
):
    assert x.shape == residual.shape and x.is_contiguous() and residual.is_contiguous()
    orig_shape = x.shape
    N = orig_shape[-1]
    M = x.numel() // N

    x_2d = x.view(M, N)
    res_2d = residual.view(M, N)
    y_2d = torch.empty_like(x_2d)
    h_2d = torch.empty_like(x_2d)

    BLOCK_SIZE = triton.next_power_of_2(N)
    # 每個 row 分配 1 個 Program，Grid 大小為 (M,)
    _fused_add_rmsnorm_kernel[(M,)](
        x_2d, res_2d, weight, y_2d, h_2d,
        x_2d.stride(0),
        N=N,
        eps=eps,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    return y_2d.view(orig_shape), h_2d.view(orig_shape)


# ==============================================================================
# 2. Fused SwiGLU Kernel: out = SiLU(gate) * up
#    消除 Eager Mode 中 SiLU 輸出寫回 HBM 再讀出的多餘流量 (5x -> 3x 元素搬運)
# ==============================================================================
@triton.jit
def _fused_swiglu_kernel(
    GATE_ptr,
    UP_ptr,
    OUT_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    gate = tl.load(GATE_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(UP_ptr + offsets, mask=mask, other=0.0).to(tl.float32)

    # SiLU(x) = x * sigmoid(x)，全部在暫存器內融合完成
    out = (gate * tl.sigmoid(gate)) * up
    tl.store(OUT_ptr + offsets, out.to(OUT_ptr.dtype.element_ty), mask=mask)


def triton_fused_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    assert gate.shape == up.shape and gate.is_contiguous() and up.is_contiguous()
    out = torch.empty_like(gate)
    n_elements = gate.numel()
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n_elements, BLOCK_SIZE),)

    _fused_swiglu_kernel[grid](
        gate, up, out, n_elements, BLOCK_SIZE=BLOCK_SIZE
    )
    return out