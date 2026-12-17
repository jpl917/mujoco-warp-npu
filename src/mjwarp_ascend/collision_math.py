"""Shared narrow-phase algebra for independent worlds on CPU and Ascend."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class Manifold:
    """Signed gaps (B, P) and world vectors (B, P, 3) or (B, 1, 3).

    A singleton normal or tangent axis applies to all points. Inactive slots
    have positive finite gaps so weighted residuals cannot evaluate 0 * inf.
    """

    gap: Tensor
    point: Tensor
    normal: Tensor
    tangent_hint: Tensor | None = None


def dot(a: Tensor, b: Tensor) -> Tensor:
    return (a * b).sum(-1, keepdim=True)


def length(x: Tensor) -> Tensor:
    return dot(x, x).sqrt()


def unit(x: Tensor, fallback: Tensor, eps: float = 1e-15) -> Tensor:
    norm = length(x)
    return torch.where(norm > eps, x / norm.clamp_min(eps), fallback)


def signed_unit(x: Tensor) -> Tensor:
    """Return ±1, using the positive sign at zero."""
    one = torch.ones_like(x)
    return torch.where(x >= 0, one, -one)


def select(values: Tensor, index: Tensor) -> Tensor:
    """Gather (world, row, column) tensors at (world, count) row indices."""
    return torch.gather(values, 1, index.unsqueeze(-1).expand(-1, -1, values.shape[-1]))


def mask_gap(gap: Tensor, valid: Tensor) -> Tensor:
    return torch.where(valid, gap, torch.full_like(gap, 1e6))


def plane_points(origin: Tensor, normal: Tensor, surface: Tensor) -> Manifold:
    """Return contact midpoints between surface samples and their projection."""
    gap = dot(surface - origin[:, None], normal[:, None])
    return Manifold(gap.squeeze(-1), surface - 0.5 * normal[:, None] * gap, normal[:, None])
