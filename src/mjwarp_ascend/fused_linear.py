"""One FP32 system per Ascend vector program, with no device-host pivots."""

import torch
import triton
import triton.language as tl


@triton.jit
def _kernel(A, B, X, n: tl.constexpr, width: tl.constexpr, symmetric: tl.constexpr):
    batch = tl.program_id(0)
    idx = tl.arange(0, width)
    row = idx[:, None]
    col = idx[None, :]
    a = tl.load(A + batch * n * n + row * n + col, (row < n) & (col < n), 0.0)
    b = tl.load(B + batch * n + idx, idx < n, 0.0)
    # Keep normalized pivot rows for back substitution. Only the trailing
    # submatrix and the remaining RHS entries contribute to later pivots.
    for k in range(n):
        pivot_row = tl.sum(tl.where(row == k, a, 0.0), 0)
        pivot_col = tl.sum(tl.where(col == k, a, 0.0), 1)
        pivot = tl.sum(tl.where(idx == k, pivot_row, 0.0), 0)
        if symmetric:
            pivot = tl.where(pivot > 0.0, pivot, float("nan"))
        else:
            pivot = tl.where(pivot != 0.0, pivot, float("nan"))
        top = pivot_row / pivot
        y = tl.sum(tl.where(idx == k, b, 0.0), 0) / pivot
        a = tl.where(
            row == k, top[None, :], tl.where(row > k, a - pivot_col[:, None] * top[None, :], a)
        )
        b = tl.where(idx == k, y, tl.where(idx > k, b - pivot_col * y, b))
    x = tl.full((width,), 0.0, tl.float32)
    for r in range(n):
        i = n - 1 - r
        coeff = tl.sum(tl.where(row == i, a, 0.0), 0)
        correction = tl.sum(tl.where(idx > i, coeff * x, 0.0), 0)
        x = tl.where(idx == i, b - correction, x)
    tl.store(X + batch * n + idx, x, idx < n)


def solve(matrix: torch.Tensor, rhs: torch.Tensor, *, symmetric: bool) -> torch.Tensor:
    """Validate the device and shapes before launching a single program per world."""
    if matrix.ndim != 3 or rhs.shape != matrix.shape[:2] or matrix.shape[1] != matrix.shape[2]:
        raise ValueError("Expected [B,n,n] matrices and [B,n] vectors")
    n = matrix.shape[-1]
    if (
        matrix.device.type != "npu"
        or matrix.device != rhs.device
        or matrix.dtype != torch.float32
        or rhs.dtype != matrix.dtype
        or rhs.ndim != 2
        or not 1 <= n <= 32
        or not matrix.shape[0]
    ):
        raise ValueError(
            "Fused elimination requires nonempty FP32 Ascend systems with n<=32 and vector RHS"
        )
    x = torch.empty_like(rhs, memory_format=torch.contiguous_format)
    _kernel[(rhs.shape[0],)](matrix.contiguous(), rhs.contiguous(), x, n, 32, symmetric)
    return x
