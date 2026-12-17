# Adapted from MuJoCo Warp solver.py, Copyright 2025 The Newton Developers.
# SPDX-License-Identifier: Apache-2.0
"""Mass-preconditioned nonlinear conjugate gradient for primal constraints."""

from typing import NamedTuple

import torch
from torch import Tensor

from .linear import solve_spd


class Search(NamedTuple):
    gradient: Tensor
    preconditioned: Tensor
    direction: Tensor


def _dot(a: Tensor, b: Tensor) -> Tensor:
    return (a * b).sum(-1, keepdim=True)


def conjugate_direction(mass: Tensor, gradient: Tensor, previous: Search | None) -> Search:
    """Polak-Ribière plus with a per-world restart for non-descent directions."""
    z = solve_spd(mass, gradient)
    direction = -z
    if previous is not None:
        denom = _dot(previous.gradient, previous.preconditioned).clamp_min(1e-30)
        beta = (_dot(gradient, z - previous.preconditioned) / denom).clamp_min(0)
        candidate = direction + beta * previous.direction
        direction = torch.where(_dot(candidate, gradient) < 0, candidate, direction)
    return Search(gradient, z, direction)


def secant_step(slope: Tensor, trials: Tensor, start: Tensor) -> Tensor:
    """Interpolate monotonically increasing slopes on descending step sizes."""
    # The count of positive derivatives selects the adjacent bounding trials.
    index = (slope > 0).to(torch.int64).sum(-1, keepdim=True)
    limits = torch.cat((trials, trials.new_zeros(1))).expand(slope.shape[0], -1)
    values = torch.cat((slope, start), -1)
    upper = (index - 1).clamp_min(0)
    lo, hi = limits.gather(1, index), limits.gather(1, upper)
    a, b = values.gather(1, index), values.gather(1, upper)
    return lo + (hi - lo) * (-a / (b - a).clamp_min(1e-30)).clamp(0, 1)
