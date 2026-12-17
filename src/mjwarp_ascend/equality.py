# Adapted from MuJoCo Warp constraint.py, Copyright 2025 The Newton Developers.
# SPDX-License-Identifier: Apache-2.0
"""Batched equality geometry, including site-based loops and tendons."""

from __future__ import annotations

import mujoco
import numpy as np
import torch
from torch import Tensor

from .collision import point_jacobian
from .dynamics import Kinematics
from .math3d import cross, matmul3, matvec, normalize_quat, quat_matrix

_EQ = mujoco.mjtEq


def _from_rotation(r: Tensor) -> Tensor:
    """Select the longest column of 4 q qᵀ, including rotations near pi."""
    x, y, z = r.unbind(-2)
    a, b, c = x.unbind(-1)
    d, e, f = y.unbind(-1)
    g, h, i = z.unbind(-1)
    columns = (
        torch.stack((1 + a + e + i, h - f, c - g, d - b), -1),
        torch.stack((h - f, 1 + a - e - i, b + d, c + g), -1),
        torch.stack((c - g, b + d, 1 - a + e - i, f + h), -1),
        torch.stack((d - b, c + g, f + h, 1 - a - e + i), -1),
    )
    best, length = columns[0], columns[0][:, :1]
    for k, col in enumerate(columns[1:], 1):
        diag = col[:, k : k + 1]
        best = torch.where(diag > length, col, best)
        length = torch.maximum(diag, length)
    return normalize_quat(best)


class Coordinate:
    """A scalar joint coordinate or a configuration-dependent tendon length."""

    def __init__(self, m: mujoco.MjModel, index: int, tendon: bool, basis: Tensor):
        self.tendon = tendon
        if tendon:
            self.index = index
            self.inv = float(m.tendon_invweight0[index])
            self.ref = float(m.tendon_length0[index])
        else:
            dof = int(m.jnt_dofadr[index])
            self.jac = basis[dof]
            self.inv = float(m.dof_invweight0[dof])
            self.q = int(m.jnt_qposadr[index])
            self.ref = float(m.qpos0[self.q])

    def evaluate(self, k: Kinematics, qpos: Tensor) -> tuple[Tensor, Tensor]:
        if self.tendon:
            return k.ten_length[:, self.index : self.index + 1], k.ten_J[:, self.index]
        return qpos[:, self.q : self.q + 1], self.jac.expand(qpos.shape[0], -1)


class Equality:
    """Map equality errors and their Jacobians into generalized coordinates."""

    def __init__(self, m: mujoco.MjModel, i: int, basis: Tensor):
        self.index = i
        self.enabled = bool(m.eq_active0[i])
        kind = m.eq_type[i]
        a, b = int(m.eq_obj1id[i]), int(m.eq_obj2id[i])
        params = m.eq_data[i]
        self.scalar = kind in (_EQ.mjEQ_JOINT, _EQ.mjEQ_TENDON)
        if self.scalar:
            tendon = kind == _EQ.mjEQ_TENDON
            self.first = Coordinate(m, a, tendon, basis)
            self.second = Coordinate(m, b, tendon, basis) if b >= 0 else None
            self.inv = self.first.inv + (self.second.inv if self.second else 0)
            self.poly = tuple(map(float, params[:5]))
            self.size = 1
            return
        if kind not in (_EQ.mjEQ_WELD, _EQ.mjEQ_CONNECT):
            raise NotImplementedError(f"unsupported equality {kind}")
        self.weld = kind == _EQ.mjEQ_WELD
        self.size = 6 if self.weld else 3
        if m.eq_objtype[i] == mujoco.mjtObj.mjOBJ_SITE:
            self.a, self.b = int(m.site_bodyid[a]), int(m.site_bodyid[b])
            self.offsets = basis.new_tensor(m.site_pos[[a, b]])
            self.axes = quat_matrix(basis.new_tensor(m.site_quat[[a, b]]))
        else:
            self.a, self.b = a, b
            order = [1, 0] if self.weld else [0, 1]
            self.offsets = basis.new_tensor(params[:6].reshape(2, 3)[order])
            if self.weld:
                self.axes = quat_matrix(basis.new_tensor(np.stack([params[6:10], [1, 0, 0, 0]])))
        self.scale = float(params[10])
        diag = m.body_invweight0[self.a] + m.body_invweight0[self.b]
        self.inv = basis.new_tensor(np.repeat(diag, 3)[: self.size])

    def evaluate(self, k: Kinematics, qpos: Tensor) -> tuple[Tensor, Tensor]:
        if self.scalar:
            c0, c1, c2, c3, c4 = self.poly
            x, jac = self.first.evaluate(k, qpos)
            err = x - self.first.ref - c0
            if self.second:
                x, jac2 = self.second.evaluate(k, qpos)
                x = x - self.second.ref
                err = err - x * (c1 + x * (c2 + x * (c3 + x * c4)))
                slope = c1 + x * (2 * c2 + x * (3 * c3 + x * 4 * c4))
                jac = jac - slope * jac2
            return err, jac[:, None]
        a, b = self.a, self.b
        ra, rb = k.xmat[:, a], k.xmat[:, b]
        pa = k.xpos[:, a] + matvec(ra, self.offsets[0])
        pb = k.xpos[:, b] + matvec(rb, self.offsets[1])
        jac = (point_jacobian(k, a, pa[:, None]) - point_jacobian(k, b, pb[:, None]))[:, 0]
        if not self.weld:
            return pa - pb, jac
        # q = inverse(qB) qA. Express the relative rate in frame B.
        local = matmul3(rb, self.axes[1]).transpose(1, 2)
        q = _from_rotation(matmul3(local, matmul3(ra, self.axes[0])))
        rate = matmul3(local, k.jacr[:, a] - k.jacr[:, b]).transpose(1, 2)
        rot = 0.5 * self.scale * (q[:, None, :1] * rate + cross(rate, q[:, None, 1:]))
        return torch.cat((pa - pb, self.scale * q[:, 1:]), 1), torch.cat(
            (jac, rot.transpose(1, 2)), 1
        )
