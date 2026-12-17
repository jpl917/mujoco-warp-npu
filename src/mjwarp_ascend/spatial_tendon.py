# Adapted from MuJoCo Warp smooth.py, Copyright 2025 The Newton Developers.
# SPDX-License-Identifier: Apache-2.0
"""Spatial tendon lengths and Jacobians over fixed-topology site chains."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import mujoco
import torch
from torch import Tensor

from .math3d import cross, matvec

if TYPE_CHECKING:
    from .dynamics import Kinematics
    from .tendon_wrap import Obstacle


class _Point(NamedTuple):
    body: int
    position: Tensor
    jacobian: Tensor


def _point(k: Kinematics, body: int, position: Tensor) -> _Point:
    """Shift a body-origin Jacobian to a point on the body, rows indexed by DOF."""
    offset = position - k.xpos[:, body]
    angular = k.jacr[:, body].transpose(-1, -2)
    jac = k.jacp[:, body].transpose(-1, -2) + cross(angular, offset[:, None])
    return _Point(body, position, jac)


def _segment(a: _Point, b: _Point, fallback: Tensor) -> tuple[Tensor, Tensor]:
    delta = b.position - a.position
    length = delta.square().sum(-1, keepdim=True).sqrt()
    if a.body == b.body:
        return length, torch.zeros_like(a.jacobian[..., 0])
    unit = torch.where(length < 1e-15, fallback, delta / length.clamp_min(1e-15))
    return length, matvec(b.jacobian - a.jacobian, unit)


class SpatialTendon:
    """A pulley starts a disconnected branch with its own divisor."""

    def __init__(self, m: mujoco.MjModel, tid: int, device: torch.device, dtype: torch.dtype):
        self._sites: dict[int, tuple[int, Tensor]] = {}
        self._links: list[tuple[int, int, float, Obstacle | None]] = []
        self._fallback = torch.tensor([1.0, 0.0, 0.0], device=device, dtype=dtype)
        start = int(m.tendon_adr[tid])
        scale = 1.0
        last = None
        obstacle = None
        kind = mujoco.mjtWrap
        for i in range(start, start + int(m.tendon_num[tid])):
            tag = m.wrap_type[i]
            if tag == kind.mjWRAP_PULLEY:
                scale = 1.0 / float(m.wrap_prm[i])
                last = None
            elif tag == kind.mjWRAP_SITE:
                site = int(m.wrap_objid[i])
                local = torch.tensor(m.site_pos[site], device=device, dtype=dtype)
                self._sites[site] = (int(m.site_bodyid[site]), local)
                if last is not None:
                    self._links.append((last, site, scale, obstacle))
                last, obstacle = site, None
            elif tag in (kind.mjWRAP_SPHERE, kind.mjWRAP_CYLINDER):
                from .tendon_wrap import Obstacle

                obstacle = Obstacle(m, i, device, dtype)
            else:
                raise NotImplementedError(f"Unsupported tendon path element {tag}")

    def evaluate(self, k: Kinematics) -> tuple[Tensor, Tensor]:
        points = {
            i: _point(k, b, k.xpos[:, b] + matvec(k.xmat[:, b], local))
            for i, (b, local) in self._sites.items()
        }
        length = k.xpos.new_zeros((k.xpos.shape[0], 1))
        jac = k.jacp.new_zeros((k.xpos.shape[0], k.jacp.shape[-1]))
        for i, j, scale, obstacle in self._links:
            a, b = points[i], points[j]
            dist, row = _segment(a, b, self._fallback)
            if obstacle is not None:
                active, arc, x, y = obstacle.wrap(k, a.position, b.position)
                # The free straight segments meet the obstacle tangentially.
                # Their endpoint Jacobians already include the moving obstacle.
                left, jleft = _segment(a, _point(k, obstacle.body, x), self._fallback)
                right, jright = _segment(_point(k, obstacle.body, y), b, self._fallback)
                dist = torch.where(active, left + arc + right, dist)
                row = torch.where(active, jleft + jright, row)
            length = length + scale * dist
            jac = jac + scale * row
        return length.squeeze(-1), jac
