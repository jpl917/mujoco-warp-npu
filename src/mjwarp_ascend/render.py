# Adapted from MuJoCo Warp render.py, ray.py and render_util.py.
# Copyright 2025-2026 The Newton Developers. SPDX-License-Identifier: Apache-2.0
"""Batched primitive camera observations following MJWarp's render and ray stages.

Camera-space rays are parameterized by optical-axis depth (local z = -1),
so distances need no cosine correction. The scene is small and static in
topology: stream one geom at a time to avoid a worlds × pixels × geoms buffer.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import mujoco
import numpy as np
import torch
from torch import Tensor

from .camera import DEFAULT_IMAGE_SIZE, CameraPose, camera_rays
from .math3d import matmul3, matvec, quat_matrix
from .model import Data, resolve_device
from .ray import MISS as _MISS
from .ray import TriangleMesh, intersector

_MAX_BATCH_PIXELS = 262144


@dataclass(frozen=True, eq=False)
class Frame:
    """RGB, axial depth and geom indices. Camera lists add an axis after B."""

    rgb: Tensor
    depth: Tensor
    geom_id: Tensor


class Camera:
    """Compile one named camera or a sequence of equal-resolution views."""

    def __init__(
        self,
        mjm: mujoco.MjModel,
        camera: str | Sequence[str],
        width: int = DEFAULT_IMAGE_SIZE,
        height: int = DEFAULT_IMAGE_SIZE,
        *,
        device: str | torch.device = "npu:0",
        dtype: torch.dtype = torch.float32,
    ):
        if type(width) is not int or type(height) is not int or min(width, height) < 1:
            raise ValueError("width and height must be positive integers")
        names = [camera] if isinstance(camera, str) else list(camera)
        self._single = isinstance(camera, str)
        if not names:
            raise ValueError("camera sequence must contain at least one name")
        ids = []
        for name in names:
            cid = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_CAMERA, name)
            if cid < 0:
                raise ValueError(f"unknown camera {name!r}")
            ids.append(cid)

        self._device = resolve_device(device, dtype)
        self._dtype = dtype

        def tensor(value: np.ndarray) -> Tensor:
            return torch.tensor(value, device=self._device, dtype=dtype)

        self._nbody = mjm.nbody
        self._poses = [CameraPose(mjm, cid, self._device, dtype) for cid in ids]
        self._near = float(mjm.vis.map.znear * mjm.stat.extent)
        self._chunk = max(1, _MAX_BATCH_PIXELS // (width * height * len(ids)))
        rays = [camera_rays(mjm, cid, width, height) for cid in ids]
        self._rays = tensor(np.stack([r for r, _ in rays]))
        self._offsets = None
        if any(offset is not None for _, offset in rays):
            self._offsets = tensor(
                np.stack(
                    [offset if offset is not None else np.zeros_like(ray) for ray, offset in rays]
                )
            )
        self._geoms = []
        meshes: dict[int, TriangleMesh] = {}
        for i in range(mjm.ngeom):
            color = mjm.geom_rgba[i]
            mat = int(mjm.geom_matid[i])
            if mat >= 0 and np.array_equal(color, [0.5, 0.5, 0.5, 1]):
                color = mjm.mat_rgba[mat]
            if color[3] == 0:
                continue
            query = intersector(mjm, i, self._device, dtype, meshes)
            self._geoms.append((i, int(mjm.geom_bodyid[i]), query, tensor(color[:3])))
        self._pos = tensor(mjm.geom_pos)
        self._rot = quat_matrix(tensor(mjm.geom_quat))
        self._size = tensor(mjm.geom_size)

    def _trace(self, xpos: Tensor, xmat: Tensor) -> Frame:
        ray_shape = (xpos.shape[0], *self._rays.shape[:-1])
        depth = xpos.new_full(ray_shape, _MISS)
        rgb = xpos.new_zeros((*ray_shape, 3))
        ids = torch.full(ray_shape, -1, device=xpos.device, dtype=torch.int32)
        poses = [view.compute(xpos, xmat) for view in self._poses]
        eye = torch.stack([p for p, _ in poses], 1)
        axes = torch.stack([r for _, r in poses], 1)
        for i, body, intersect, color in self._geoms:
            center = xpos[:, body] + matvec(xmat[:, body], self._pos[i])
            local = matmul3(xmat[:, body], self._rot[i]).transpose(-1, -2)
            rotation = matmul3(local[:, None], axes)
            direction = matvec(rotation[:, :, None, None], self._rays)
            origin = (
                matvec(local[:, None], eye - center[:, None])[:, :, None, None]
                + direction * self._near
            )
            if self._offsets is not None:
                origin = origin + matvec(rotation[:, :, None, None], self._offsets)
            t, normal = intersect(origin, direction, self._size[i])
            hit = (t >= 0) & (t < _MISS) & (t <= depth)
            depth = torch.where(hit, t, depth)
            ids = torch.where(hit, i, ids)
            # Fixed headlight pointing along camera -Z with weak ambient light.
            cosine = (normal * rotation[:, :, None, None, :, 2]).sum(-1).clamp(0, 1)
            shaded = color * (0.2 + 0.8 * cosine[..., None])
            rgb = torch.where(hit[..., None], shaded, rgb)
        depth = torch.where(ids >= 0, depth + self._near, 0.0)
        rgb = (rgb.clamp(0, 1) * 255).round().to(torch.uint8)
        if self._single:
            return Frame(rgb[:, 0], depth[:, 0], ids[:, 0])
        return Frame(rgb, depth, ids)

    @torch.no_grad()
    def render(self, d: Data) -> Frame:
        """Trace the current body poses. Run forward after changing positions."""
        if d.xpos.shape != (d.nworld, self._nbody, 3) or d.xmat.shape != (*d.xpos.shape, 3):
            raise ValueError("body layout does not match the camera model")
        if any(t.device != self._device or t.dtype != self._dtype for t in (d.xpos, d.xmat)):
            raise ValueError("camera and body buffers must have the same dtype and device")
        if d.nworld <= self._chunk:
            return self._trace(d.xpos, d.xmat)
        frames = [
            self._trace(p, r)
            for p, r in zip(d.xpos.split(self._chunk), d.xmat.split(self._chunk), strict=True)
        ]
        return Frame(
            torch.cat([f.rgb for f in frames]),
            torch.cat([f.depth for f in frames]),
            torch.cat([f.geom_id for f in frames]),
        )
