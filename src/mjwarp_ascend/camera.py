# Adapted from MuJoCo Warp smooth.py and render_util.py.
# Copyright 2025 The Newton Developers. SPDX-License-Identifier: Apache-2.0
"""Batched world poses and pinhole or orthographic camera rays."""

from __future__ import annotations

import math

import mujoco
import numpy as np
import torch
from torch import Tensor

from .math3d import cross, matmul3, matvec, quat_matrix

DEFAULT_IMAGE_SIZE = 384

_Mode = mujoco.mjtCamLight


def _unit(v: Tensor, fallback: Tensor) -> Tensor:
    norm = v.square().sum(-1, keepdim=True).sqrt()
    return torch.where(norm > 1e-15, v / norm.clamp_min(1e-15), fallback)


class CameraPose:
    """Compile one body-mounted, tracking or target-facing camera."""

    def __init__(self, m: mujoco.MjModel, cid: int, device: torch.device, dtype: torch.dtype):
        def tensor(value: np.ndarray) -> Tensor:
            return torch.tensor(value, device=device, dtype=dtype)

        self._body = int(m.cam_bodyid[cid])
        self._mode = int(m.cam_mode[cid])
        self._target = int(m.cam_targetbodyid[cid])
        self._track = self._mode in (_Mode.mjCAMLIGHT_TRACK, _Mode.mjCAMLIGHT_TRACKCOM)
        self._look_at = self._target >= 0 and self._mode in (
            _Mode.mjCAMLIGHT_TARGETBODY,
            _Mode.mjCAMLIGHT_TARGETBODYCOM,
        )
        self._com = self._mode in (_Mode.mjCAMLIGHT_TRACKCOM, _Mode.mjCAMLIGHT_TARGETBODYCOM)
        if self._track:
            self._offset = tensor(m.cam_poscom0[cid] if self._com else m.cam_pos0[cid])
            self._rot = tensor(m.cam_mat0[cid].reshape(3, 3))
        else:
            self._offset = tensor(m.cam_pos[cid])
            self._rot = quat_matrix(tensor(m.cam_quat[cid]))
        if self._look_at:
            self._axes = tensor(np.eye(3))
        if self._com and (self._look_at or self._track):
            root = self._target if self._look_at else self._body
            end = root + 1
            while end < m.nbody and m.body_parentid[end] >= root:
                end += 1
            self._subtree = slice(root, end)
            masses = m.body_mass[self._subtree]
            if masses.sum() > 1e-15:
                self._weights = tensor((masses / masses.sum())[:, None])
            else:
                self._weights = None
            self._ipos = tensor(m.body_ipos[self._subtree])

    def _point(self, xpos: Tensor, xmat: Tensor, body: int) -> Tensor:
        if not self._com:
            return xpos[:, body]
        if self._weights is None:
            return xpos[:, body] + matvec(xmat[:, body], self._ipos[0])
        centers = xpos[:, self._subtree] + matvec(xmat[:, self._subtree], self._ipos)
        return (centers * self._weights).sum(1)

    def compute(self, xpos: Tensor, xmat: Tensor) -> tuple[Tensor, Tensor]:
        """Return camera position and local-to-world rotation for every world."""
        if self._track:
            eye = self._point(xpos, xmat, self._body) + self._offset
            return eye, self._rot.expand(xpos.shape[0], 3, 3)
        rotation = xmat[:, self._body]
        eye = xpos[:, self._body] + matvec(rotation, self._offset)
        if not self._look_at:
            return eye, matmul3(rotation, self._rot)
        target = self._point(xpos, xmat, self._target)
        # Straight overhead: the horizontal heading is ambiguous; use +X.
        z = _unit(eye - target, self._axes[2])
        x = _unit(cross(self._axes[2], z), self._axes[0])
        y = _unit(cross(z, x), self._axes[1])
        return eye, torch.stack((x, y, z), -1)


def camera_rays(
    m: mujoco.MjModel, cid: int, width: int, height: int
) -> tuple[np.ndarray, np.ndarray | None]:
    """Precompute ray directions and optional offsets at pixel centers."""
    y, x = np.indices((height, width), dtype=np.float64)
    x, y = x + 0.5 - 0.5 * width, 0.5 * height - y - 0.5
    projection = (
        int(m.cam_projection[cid]) if hasattr(m, "cam_projection") else int(m.cam_orthographic[cid])
    )
    if projection == 1:
        scale = m.cam_fovy[cid] / height
        offsets = np.stack((x * scale, y * scale, np.zeros_like(x)), -1)
        return np.broadcast_to([0.0, 0.0, -1.0], offsets.shape).copy(), offsets
    if projection != 0:
        raise NotImplementedError(f"Unsupported camera projection {projection}")
    sw, sh = m.cam_sensorsize[cid]
    if sw > 0 and sh > 0:
        fx, fy, cx, cy = m.cam_intrinsic[cid]
        if min(fx, fy) <= 0:
            raise ValueError("focal lengths must be positive")
        pitch = min(sw / width, sh / height)
        x, y = (x * pitch + cx) / fx, (y * pitch - cy) / fy
    else:
        scale = 2.0 * math.tan(math.radians(m.cam_fovy[cid]) / 2.0) / height
        x, y = x * scale, y * scale
    return np.stack((x, y, -np.ones_like(x)), -1), None
