"""Batch linear algebra for small, dense rigid-body systems."""

from __future__ import annotations

import torch
from torch import Tensor


def solve_spd(matrix: Tensor, rhs: Tensor, *, fused: bool = False) -> Tensor:
    """Solve A x = b using symmetric elimination across independent worlds.

    A is positive definite with shape (worlds, n, n). The right hand side
    may have one or more columns. Static bounds avoid data-dependent CPU
    synchronization and permit execution without a device LAPACK backend.
    Nonpositive pivots indicate singular dynamics and propagate NaN to the
    affected worlds, detectable by Data.invalid(), without biasing healthy ones.
    """
    return _eliminate(matrix, rhs, symmetric=True, fused=fused)


def solve_implicit(matrix: Tensor, rhs: Tensor, *, fused: bool = False) -> Tensor:
    """No-pivot LU for the generally nonsymmetric implicit velocity system."""
    return _eliminate(matrix, rhs, symmetric=False, fused=fused)


def _eliminate(matrix: Tensor, rhs: Tensor, symmetric: bool, fused: bool) -> Tensor:
    n = matrix.shape[-1]
    if matrix.ndim != 3 or matrix.shape[-2] != n or n < 1:
        raise ValueError("expected a nonempty batch of square matrices")
    if rhs.ndim not in (2, 3) or rhs.shape[:2] != matrix.shape[:2]:
        raise ValueError("rhs must have shape (worlds, n) or (worlds, n, k)")

    if fused:
        if matrix.device.type != "npu":
            raise ValueError("Fused elimination requires Ascend")
        from .fused_linear import solve

        return solve(matrix, rhs, symmetric=symmetric)

    vector = rhs.ndim == 2
    b = rhs.unsqueeze(-1) if vector else rhs
    a = matrix
    rows = []
    for i in range(n):
        pivot = a[:, :1, :1]
        pivot = torch.where((pivot > 0) if symmetric else (pivot != 0), pivot, float("nan"))
        y = b[:, :1] / pivot
        if i == n - 1:
            break
        column = a[:, 1:, :1]
        row = a[:, :1, 1:] / pivot
        rows.append((row, y))
        a = a[:, 1:, 1:] - column * row
        b = b[:, 1:] - column * y

    x = y
    for row, y in reversed(rows):
        leading = y - (row.transpose(1, 2) * x).sum(dim=1, keepdim=True)
        x = torch.cat((leading, x), dim=1)
    return x.squeeze(-1) if vector else x
