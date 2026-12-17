# Adapted from MuJoCo Warp smooth.py, Copyright 2025 The Newton Developers.
# SPDX-License-Identifier: Apache-2.0
"""Tendon inertia and bias for site paths, including pulley branches."""

from __future__ import annotations

from typing import TYPE_CHECKING

import mujoco
import numpy as np
import torch
from torch import Tensor

from .math3d import cross, matvec

if TYPE_CHECKING:
    from .dynamics import Kinematics


class TendonInertia:
    """Project armature through the length Jacobian into the compiled mass pattern."""

    def __init__(self, m: mujoco.MjModel, basis: Tensor):
        self.armature = basis.new_tensor(m.tendon_armature)
        # Even sibling axes on a simple body can have a diagonal-only pattern.
        rows = np.repeat(np.arange(m.nv), m.M_rownnz)
        mask = np.zeros((m.nv, m.nv), dtype=bool)
        mask[rows, m.M_colind] = True
        self.mask = basis.new_tensor(mask | mask.T)
        self.site_pos = basis.new_tensor(m.site_pos)
        self.body = tuple(map(int, m.site_bodyid))
        self.segments = []
        wrap = mujoco.mjtWrap
        for t in np.flatnonzero(m.tendon_armature):
            previous = None
            divisor = 1.0
            start = int(m.tendon_adr[t])
            for i in range(start, start + int(m.tendon_num[t])):
                kind = m.wrap_type[i]
                if kind == wrap.mjWRAP_JOINT:
                    break
                if kind == wrap.mjWRAP_PULLEY:
                    previous = None
                    divisor = float(m.wrap_prm[i])
                    continue
                if kind != wrap.mjWRAP_SITE:
                    raise NotImplementedError(
                        "Tendon armature requires a fixed or site/pulley path"
                    )
                current = int(m.wrap_objid[i])
                if previous is not None and self.body[previous] != self.body[current]:
                    self.segments.append(
                        (int(t), previous, current, float(m.tendon_armature[t]) / divisor)
                    )
                previous = current

    def _site(self, k: Kinematics, vel: Tensor, site: int) -> tuple[Tensor, Tensor, Tensor]:
        b = self.body[site]
        offset = matvec(k.xmat[:, b], self.site_pos[site])
        omega = matvec(k.jacr[:, b], vel)
        spin = cross(omega, offset)
        return (
            k.xpos[:, b] + offset,
            matvec(k.jacp[:, b], vel) + spin,
            k.acc[:, b] + cross(k.alpha[:, b], offset) + cross(omega, spin),
        )

    def project(self, k: Kinematics, vel: Tensor) -> tuple[Tensor, Tensor]:
        """Use the second derivative of ||p2 - p1|| at zero joint acceleration."""
        jac = k.ten_J
        mass = k.mass + self.mask * torch.bmm(jac.transpose(1, 2), jac * self.armature[:, None])
        bias = k.bias
        for t, a, b, scale in self.segments:
            pa, va, aa = self._site(k, vel, a)
            pb, vb, ab = self._site(k, vel, b)
            delta = pb - pa
            length = delta.square().sum(-1, keepdim=True).sqrt()
            denom = length.clamp_min(1e-15)
            unit = delta / denom
            relative = vb - va
            transverse = relative - (relative * unit).sum(-1, keepdim=True) * unit
            curvature = transverse.square().sum(-1, keepdim=True) / denom
            acc = (unit * (ab - aa)).sum(-1, keepdim=True) + curvature
            acc = torch.where(length > 1e-15, acc, (ab - aa)[:, :1])
            bias = bias + jac[:, t] * (scale * acc)
        return mass, bias
