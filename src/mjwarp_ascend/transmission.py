# Adapted from MuJoCo Warp smooth.py and passive.py, Copyright 2025 The Newton Developers.
# SPDX-License-Identifier: Apache-2.0
"""Compile joint, site and tendon transmission maps for batched evaluation."""

from __future__ import annotations

import mujoco
import numpy as np
import torch
from torch import Tensor

from .dynamics import Kinematics
from .math3d import cross, matvec, normalize_quat, quat_matrix
from .site_drive import SiteDrive
from .spatial_tendon import SpatialTendon

_J = mujoco.mjtJoint
_T = mujoco.mjtTrn


def tendon_moment(m: mujoco.MjModel) -> np.ndarray:
    """Return the fixed part of the tendon Jacobian, zero for spatial rows."""
    moment = np.zeros((m.ntendon, m.nv))
    for tid in range(m.ntendon):
        start = int(m.tendon_adr[tid])
        if m.wrap_type[start] != mujoco.mjtWrap.mjWRAP_JOINT:
            continue
        for i in range(start, start + int(m.tendon_num[tid])):
            if m.wrap_type[i] != mujoco.mjtWrap.mjWRAP_JOINT:
                raise NotImplementedError("Cannot mix fixed and spatial segments in a tendon")
            j = int(m.wrap_objid[i])
            moment[tid, m.jnt_dofadr[j]] += m.wrap_prm[i]
    return moment


def _rotation_vector(q: Tensor, reference: Tensor | None = None) -> Tensor:
    """Shortest quaternion logarithm, relative to the local spring rest frame."""
    w, v = q[..., :1], q[..., 1:]
    if reference is not None:
        a, b = reference[..., :1], reference[..., 1:]
        w, v = a * w + (b * v).sum(-1, keepdim=True), a * v - b * w - cross(b, v)
    norm = v.square().sum(-1, keepdim=True).sqrt()
    angle = 2 * torch.atan2(norm, w.abs())
    return v * (torch.where(w < 0, -angle, angle) / norm.clamp_min(1e-15))


class Transmission:
    """Map joint coordinates to actuator lengths and force moment arms.

    Fixed tendons and scalar joint gears have constant moment arms. Parent-
    frame torques, sites and spatial tendons use the current body poses.
    Contact adhesion uses the current contact normals and moment arms.
    """

    def __init__(self, m: mujoco.MjModel, device: torch.device, dtype: torch.dtype):
        def tensor(value: np.ndarray) -> Tensor:
            return torch.tensor(value, device=device, dtype=dtype)

        fixed = tendon_moment(m)
        self.tendon = tensor(fixed)
        self.has_tendons = bool(m.ntendon)
        self._spatial = {
            i: SpatialTendon(m, i, device, dtype)
            for i in range(m.ntendon)
            if m.wrap_type[m.tendon_adr[i]] != mujoco.mjtWrap.mjWRAP_JOINT
        }
        self.has_spatial = bool(self._spatial)
        self._tendon_drives: list[tuple[int, int, float]] = []
        self._position = torch.tensor(m.jnt_qposadr[m.dof_jntid], device=device, dtype=torch.long)
        self._scalar = m.nv == m.nq
        self._spring_ref = tensor(m.qpos_spring)
        self._rotations = tuple(
            (int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j]), kind == _J.mjJNT_FREE)
            for j, kind in enumerate(m.jnt_type)
            if kind in (_J.mjJNT_FREE, _J.mjJNT_BALL)
        )
        self.tendon_drives = np.zeros((m.ntendon, m.nu))
        self.adhesion: list[tuple[int, int]] = []
        self._rotating: list[tuple[int, int, int]] = []
        self._sites: list[SiteDrive] = []
        moment = np.zeros((m.nu, m.nv))
        length = np.zeros_like(moment)
        for u, kind in enumerate(m.actuator_trntype):
            j = int(m.actuator_trnid[u, 0])
            gear = m.actuator_gear[u]
            if kind == _T.mjTRN_BODY:
                self.adhesion.append((u, j))
                continue
            if kind in (_T.mjTRN_SITE, _T.mjTRN_SLIDERCRANK):
                self._sites.append(SiteDrive(m, u, device, dtype))
                continue
            if kind == _T.mjTRN_TENDON:
                moment[u] = length[u] = gear[0] * fixed[j]
                self.tendon_drives[j, u] = 1
                self._tendon_drives.append((u, j, float(gear[0])))
                continue
            if kind not in (_T.mjTRN_JOINT, _T.mjTRN_JOINTINPARENT):
                raise NotImplementedError(f"Unsupported transmission {kind}")
            v = int(m.jnt_dofadr[j])
            q = int(m.jnt_qposadr[j])
            if m.jnt_type[j] == _J.mjJNT_FREE:
                moment[u, v : v + 6] = gear
                v, q = v + 3, q + 3
            elif m.jnt_type[j] == _J.mjJNT_BALL:
                moment[u, v : v + 3] = gear[:3]
                length[u] = moment[u]
            else:
                moment[u, v] = length[u, v] = gear[0]
                continue
            if kind == _T.mjTRN_JOINTINPARENT:
                self._rotating.append((u, v, q))
        self._moment = tensor(moment)
        self._length = tensor(length)

    def coordinates(self, qpos: Tensor, *, spring: bool = False) -> Tensor:
        """Use one value per DOF, with rotations expressed in radians."""
        q = qpos - self._spring_ref if spring else qpos
        if self._scalar:
            return q
        values = q.index_select(1, self._position)
        for p, v, free in self._rotations:
            if free:
                values[:, v : v + 3] = q[:, p : p + 3]
                p, v = p + 3, v + 3
            rest = self._spring_ref[p : p + 4] if spring else None
            values[:, v : v + 3] = _rotation_vector(qpos[:, p : p + 4], rest)
        return values

    def moment(self, qpos: Tensor) -> Tensor:
        """Return a broadcastable [world, actuator, DOF] moment matrix."""
        result = self._moment.unsqueeze(0)
        if not self._rotating:
            return result
        result = result.expand(qpos.shape[0], -1, -1).clone()
        for u, v, p in self._rotating:
            rotation = quat_matrix(normalize_quat(qpos[:, p : p + 4]))
            local = matvec(rotation.transpose(-1, -2), self._moment[u, v : v + 3])
            result[:, u, v : v + 3] = local
        return result

    def actuators(
        self, qpos: Tensor, kin: Kinematics | None, *, need_length: bool = True
    ) -> tuple[Tensor, Tensor]:
        """Return actuator lengths and force projection; omit lengths for pure motors."""
        if kin is not None and kin.drives is not None:
            return kin.drives
        moment = self.moment(qpos)
        length = matvec(self._length, self.coordinates(qpos)) if need_length else qpos[:, :0]
        if self.adhesion or self._tendon_drives or self._sites:
            moment = moment.expand(qpos.shape[0], -1, -1).clone()
        if self.adhesion:
            if kin is None or kin.adhesion is None:
                raise ValueError("Adhesion actuators require contact kinematics")
            for u, body in self.adhesion:
                moment[:, u] = kin.adhesion[body]
        if self._tendon_drives:
            ten_length, jac = self.tendon_kinematics(qpos, kin)
            for u, j, gear in self._tendon_drives:
                moment[:, u] = jac[:, j] * gear
                if need_length:
                    length[:, u] = ten_length[:, j] * gear
        if self._sites:
            if kin is None:
                raise ValueError("Site and slider-crank transmissions require body kinematics")
            for site in self._sites:
                value, row = site.evaluate(kin)
                moment[:, site.u] = row
                if need_length:
                    length[:, site.u] = value
        return length, moment

    def tendon_kinematics(self, qpos: Tensor, k: Kinematics | None) -> tuple[Tensor, Tensor]:
        """Return lengths [B, nt] and Jacobians [B, nt, nv] for all tendons."""
        if k is not None and k.ten_length is not None and k.ten_J is not None:
            return k.ten_length, k.ten_J
        # MuJoCo 3.5 fixed paths use qpos[jnt_qposadr] and the first DOF,
        # even for non-scalar joints in legacy models.
        raw = qpos if self._scalar else qpos.index_select(1, self._position)
        length = matvec(self.tendon, raw)
        jac = self.tendon.expand(qpos.shape[0], -1, -1)
        if self._spatial:
            if k is None:
                raise ValueError("Spatial tendons require body kinematics")
            jac = jac.clone()
            for tid, chain in self._spatial.items():
                length[:, tid], jac[:, tid] = chain.evaluate(k)
        return length, jac
