# Adapted from MuJoCo Warp smooth.py, Copyright 2025 The Newton Developers.
# SPDX-License-Identifier: Apache-2.0
"""Spatial site wrenches, relative pose servos and slider-crank drives."""

from __future__ import annotations

import mujoco
import numpy as np
import torch
from torch import Tensor

from .dynamics import Kinematics
from .math3d import cross, matmul3, matvec, quat_matrix


def _log_rotation(r: Tensor, eye: Tensor) -> Tensor:
    """Principal rotation vector of each relative orientation."""
    x, y, z = r.unbind(-2)
    v = torch.stack((z[:, 1] - y[:, 2], x[:, 2] - z[:, 0], y[:, 0] - x[:, 1]), -1)
    c = (x[:, :1] + y[:, 1:2] + z[:, 2:3] - 1) * 0.5
    s = 0.5 * v.square().sum(-1, keepdim=True).sqrt()
    angle = torch.atan2(s, c)
    # Near pi recover the axis from the symmetric part, since sin(angle)
    # can vanish even when the orientation error is large.
    diag = torch.stack((x[:, 0], y[:, 1], z[:, 2]), -1)
    rows = r + r.transpose(-1, -2) - 2 * c.unsqueeze(-1) * eye
    axis = torch.where(diag[:, :1] >= diag[:, 1:2], rows[:, 0], rows[:, 1])
    axis = torch.where(diag[:, :2].amax(-1, keepdim=True) >= diag[:, 2:3], axis, rows[:, 2])
    axis = torch.where((axis * v).sum(-1, keepdim=True) < 0, -axis, axis)
    axis = torch.where(c < -0.99, axis, v)
    return axis * (angle / axis.square().sum(-1, keepdim=True).sqrt().clamp_min(1e-15))


def _ancestors(m: mujoco.MjModel, site: int) -> set[int]:
    body = m.site_bodyid[site]
    result = set()
    while body:
        first = int(m.body_dofadr[body])
        result.update(range(first, first + int(m.body_dofnum[body])))
        body = m.body_parentid[body]
    return result


class SiteDrive:
    """Compiled geometry for one drive that depends on spatial Jacobians."""

    def __init__(self, m: mujoco.MjModel, u: int, device: torch.device, dtype: torch.dtype):
        def tensor(x: np.ndarray) -> Tensor:
            return torch.tensor(x, device=device, dtype=dtype)

        self.u = u
        self._crank = m.actuator_trntype[u] == mujoco.mjtTrn.mjTRN_SLIDERCRANK
        self._rod = float(m.actuator_cranklength[u])
        self._gear = tensor(m.actuator_gear[u])
        self._angular = bool(np.any(m.actuator_gear[u, 3:]))
        self._eye = tensor(np.eye(3))
        site, ref = map(int, m.actuator_trnid[u])
        self._mounts = [
            (int(m.site_bodyid[s]), tensor(m.site_pos[s]), quat_matrix(tensor(m.site_quat[s])))
            for s in (site, ref)
            if s >= 0
        ]
        if ref >= 0:
            keep = np.ones(m.nv)
            keep[list(_ancestors(m, site) & _ancestors(m, ref))] = 0
            self._mask = tensor(keep)

    def _pose(self, kin: Kinematics, index: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        body, pos, rot = self._mounts[index]
        base = kin.xmat[:, body]
        offset = matvec(base, pos)
        angular = kin.jacr[:, body].transpose(-1, -2)
        linear = kin.jacp[:, body].transpose(-1, -2) + cross(angular, offset[:, None])
        return kin.xpos[:, body] + offset, matmul3(base, rot), linear, angular

    def evaluate(self, kin: Kinematics) -> tuple[Tensor, Tensor]:
        pos, rot, linear, angular = self._pose(kin, 0)
        if len(self._mounts) == 1:
            force, torque = matvec(rot, self._gear[:3]), matvec(rot, self._gear[3:])
            return torch.zeros_like(pos[:, 0]), matvec(linear, force) + matvec(angular, torque)
        origin, frame, jp, jr = self._pose(kin, 1)
        delta = pos - origin
        if self._crank:
            axis = frame[:, :, 2]
            axial = (delta * axis).sum(-1, keepdim=True)
            det = axial.square() + self._rod**2 - delta.square().sum(-1, keepdim=True)
            root = det.clamp_min(0).sqrt()
            inv = torch.where(det > 0, root.clamp_min(1e-15).reciprocal(), 0.0)
            scale = 1 - axial * inv
            row = matvec(linear - jp, axis * scale + delta * inv)
            row = row + matvec(cross(jr, axis[:, None]), delta * scale)
            return (axial - root).squeeze(-1) * self._gear[:1], row * self._gear[:1]
        force = matvec(frame, self._gear[:3])
        length = (delta * force).sum(-1)
        row = matvec(linear - jp, force)
        if self._angular:
            # MuJoCo 3.5 composes site_quat * body_quat for the angular
            # displacement. The world wrench still uses site_xmat above.
            body, _, relative = self._mounts[0]
            base, _, reference = self._mounts[1]
            active = matmul3(relative, kin.xmat[:, body])
            fixed = matmul3(reference, kin.xmat[:, base])
            rv = _log_rotation(matmul3(fixed.transpose(-1, -2), active), self._eye)
            length = length + (rv * self._gear[3:]).sum(-1)
            row = row + matvec(angular - jr, matvec(frame, self._gear[3:]))
        return length, row * self._mask
