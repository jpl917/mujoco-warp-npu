# Adapted from MuJoCo Warp render.py, ray.py and render_util.py.
# Copyright 2025-2026 The Newton Developers. SPDX-License-Identifier: Apache-2.0
"""Batched primitive camera observations following MJWarp's render and ray stages.

Camera-space rays are parameterized by optical-axis depth (local z = -1),
so distances need no cosine correction. The scene is small and static in
topology: stream one geom at a time to avoid a worlds × pixels × geoms buffer.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np
import torch
from torch import Tensor

from .math3d import matmul3, matvec, quat_matrix
from .model import Data, resolve_device

_MISS = 1.0e20
_EPS = 1.0e-8
_MAX_BATCH_PIXELS = 262144


@dataclass(frozen=True, eq=False)
class Frame:
    """RGB bytes (B,H,W,3), axial depth and geom indices (B,H,W)."""

    rgb: Tensor
    depth: Tensor
    geom_id: Tensor


def _dot(a: Tensor, b: Tensor) -> Tensor:
    return (a * b).sum(-1)


def _roots(origin: Tensor, direction: Tensor, radius: Tensor) -> tuple[Tensor, Tensor]:
    """Intersect an infinite cylinder (xy) or sphere (xyz) with a ray."""
    a = _dot(direction, direction)
    b = _dot(origin, direction)
    c = _dot(origin, origin) - radius.square()
    discriminant = b.square() - a * c
    valid = (a > _EPS**2) & (discriminant >= 0)
    delta = discriminant.clamp_min(0).sqrt()
    denom = a.clamp_min(_EPS**2)
    return (
        torch.where(valid, (-b - delta) / denom, _MISS),
        torch.where(valid, (-b + delta) / denom, _MISS),
    )


def _sphere(o: Tensor, d: Tensor, size: Tensor) -> tuple[Tensor, Tensor]:
    near, far = _roots(o, d, size[0])
    t = torch.where(near >= 0, near, far)
    return t, (o + t[..., None] * d) / size[0]


def _capsule(o: Tensor, d: Tensor, size: Tensor) -> tuple[Tensor, Tensor]:
    radius, half = size[0], size[1]
    best = torch.full_like(d[..., 0], _MISS)
    # Check both roots for rays starting inside or crossing a cap's inner half.
    for t in _roots(o[..., :2], d[..., :2], radius):
        z = o[..., 2] + t * d[..., 2]
        best = torch.where((t >= 0) & (t < best) & (z.abs() <= half), t, best)
    for sign in (-1, 1):
        cap = torch.cat((o[..., :2], o[..., 2:] - sign * half), -1)
        for t in _roots(cap, d, radius):
            z = cap[..., 2] + t * d[..., 2]
            best = torch.where((t >= 0) & (t < best) & (sign * z >= 0), t, best)
    point = o + best[..., None] * d
    z = point[..., 2:]
    normal = torch.cat((point[..., :2], z - z.clamp(-half, half)), -1) / radius
    return best, normal


def _box(o: Tensor, d: Tensor, size: Tensor) -> tuple[Tensor, Tensor]:
    parallel = d.abs() < _EPS
    safe = torch.where(parallel, 1.0, d)
    a, b = (-size - o) / safe, (size - o) / safe
    low = torch.where(parallel, -_MISS, torch.minimum(a, b)).amax(-1)
    high = torch.where(parallel, _MISS, torch.maximum(a, b)).amin(-1)
    outside = (parallel & (o.abs() > size)).any(-1)
    t = torch.where(low >= 0, low, high)
    t = torch.where(outside | (low > high), _MISS, t)
    hit = (o + t[..., None] * d) / size
    face = hit.abs() == hit.abs().amax(-1, keepdim=True)
    return t, hit.sign() * face


def _plane(o: Tensor, d: Tensor, size: Tensor) -> tuple[Tensor, Tensor]:
    t = -o[..., 2] / d[..., 2].clamp_max(-_EPS)
    xy = o[..., :2] + t[..., None] * d[..., :2]
    within = ((size[:2] <= 0) | (xy.abs() <= size[:2])).all(-1)
    normal = torch.cat((torch.zeros_like(d[..., :2]), torch.ones_like(d[..., 2:])), -1)
    return torch.where(within & (d[..., 2] < -_EPS), t, _MISS), normal


_INTERSECT = {
    int(mujoco.mjtGeom.mjGEOM_SPHERE): _sphere,
    int(mujoco.mjtGeom.mjGEOM_BOX): _box,
    int(mujoco.mjtGeom.mjGEOM_CAPSULE): _capsule,
    int(mujoco.mjtGeom.mjGEOM_PLANE): _plane,
}


class Camera:
    """Compile a named fixed-mode pinhole camera attached to a MuJoCo body."""

    def __init__(
        self,
        mjm: mujoco.MjModel,
        camera: str,
        width: int,
        height: int,
        *,
        device: str | torch.device = "npu:0",
        dtype: torch.dtype = torch.float32,
    ):
        if type(width) is not int or type(height) is not int or min(width, height) < 1:
            raise ValueError("width and height must be positive integers")
        cid = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_CAMERA, camera)
        if cid < 0:
            raise ValueError(f"unknown camera {camera!r}")
        if mjm.cam_mode[cid] != mujoco.mjtCamLight.mjCAMLIGHT_FIXED:
            raise NotImplementedError("only fixed camera attachment is supported")
        if mjm.cam_sensorsize[cid].any() or any(
            getattr(mjm, field)[cid]
            for field in ("cam_orthographic", "cam_projection")
            if hasattr(mjm, field)
        ):
            raise NotImplementedError("only perspective cameras defined by fovy are supported")

        self._device = resolve_device(device, dtype)
        self._dtype = dtype

        def tensor(value: np.ndarray) -> Tensor:
            return torch.tensor(value, device=self._device, dtype=dtype)

        self._body = int(mjm.cam_bodyid[cid])
        self._nbody = mjm.nbody
        self._eye = tensor(mjm.cam_pos[cid])
        self._axes = quat_matrix(tensor(mjm.cam_quat[cid]))
        self._near = float(mjm.vis.map.znear * mjm.stat.extent)
        self._chunk = max(1, _MAX_BATCH_PIXELS // (width * height))
        scale = 2.0 * math.tan(math.radians(mjm.cam_fovy[cid]) / 2.0) / height
        y, x = np.indices((height, width), dtype=np.float64)
        x = (x + 0.5 - 0.5 * width) * scale
        y = (0.5 * height - y - 0.5) * scale
        self._rays = tensor(np.stack((x, y, -np.ones_like(x)), -1))
        self._geoms = []
        for i in range(mjm.ngeom):
            color = mjm.geom_rgba[i]
            mat = int(mjm.geom_matid[i])
            if mat >= 0 and np.array_equal(color, [0.5, 0.5, 0.5, 1]):
                color = mjm.mat_rgba[mat]
            if color[3] == 0:
                continue
            kind = int(mjm.geom_type[i])
            if kind not in _INTERSECT:
                raise NotImplementedError(f"geom {i} has unsupported rendering type {kind}")
            self._geoms.append((i, int(mjm.geom_bodyid[i]), _INTERSECT[kind], tensor(color[:3])))
        self._pos = tensor(mjm.geom_pos)
        self._rot = quat_matrix(tensor(mjm.geom_quat))
        self._size = tensor(mjm.geom_size)

    def _trace(self, xpos: Tensor, xmat: Tensor) -> Frame:
        ray_shape = (xpos.shape[0], *self._rays.shape[:-1])
        depth = xpos.new_full(ray_shape, _MISS)
        rgb = xpos.new_zeros((*ray_shape, 3))
        ids = torch.full(ray_shape, -1, device=xpos.device, dtype=torch.int32)
        eye = xpos[:, self._body] + matvec(xmat[:, self._body], self._eye)
        axes = matmul3(xmat[:, self._body], self._axes)
        for i, body, intersect, color in self._geoms:
            center = xpos[:, body] + matvec(xmat[:, body], self._pos[i])
            local = matmul3(xmat[:, body], self._rot[i]).transpose(-1, -2)
            rotation = matmul3(local, axes)
            direction = matvec(rotation[:, None, None], self._rays)
            origin = matvec(local, eye - center)[:, None, None] + direction * self._near
            t, normal = intersect(origin, direction, self._size[i])
            hit = (t >= 0) & (t < _MISS) & (t <= depth)
            depth = torch.where(hit, t, depth)
            ids = torch.where(hit, i, ids)
            # Fixed headlight pointing along camera -Z with weak ambient light.
            cosine = _dot(normal, rotation[:, None, None, :, 2]).clamp(0, 1)
            shaded = color * (0.2 + 0.8 * cosine[..., None])
            rgb = torch.where(hit[..., None], shaded, rgb)
        depth = torch.where(ids >= 0, depth + self._near, 0.0)
        return Frame((rgb.clamp(0, 1) * 255).round().to(torch.uint8), depth, ids)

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
