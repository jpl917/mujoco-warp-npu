# Adapted from MuJoCo Warp ray.py, Copyright 2025 The Newton Developers.
# SPDX-License-Identifier: Apache-2.0
"""Local-space ray queries shared by imaging and range sensors."""

from __future__ import annotations

from collections.abc import Callable

import mujoco
import numpy as np
import torch
from torch import Tensor

from .math3d import cross

MISS = 1.0e20
_EPS = 1.0e-8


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
        torch.where(valid, (-b - delta) / denom, MISS),
        torch.where(valid, (-b + delta) / denom, MISS),
    )


def _sphere(o: Tensor, d: Tensor, size: Tensor) -> tuple[Tensor, Tensor]:
    near, far = _roots(o, d, size[0])
    t = torch.where(near >= 0, near, far)
    return t, (o + t[..., None] * d) / size[0]


def _capsule(o: Tensor, d: Tensor, size: Tensor) -> tuple[Tensor, Tensor]:
    radius, half = size[0], size[1]
    best = torch.full_like(d[..., 0], MISS)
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
    low = torch.where(parallel, -MISS, torch.minimum(a, b)).amax(-1)
    high = torch.where(parallel, MISS, torch.maximum(a, b)).amin(-1)
    outside = (parallel & (o.abs() > size)).any(-1)
    t = torch.where(low >= 0, low, high)
    t = torch.where(outside | (low > high), MISS, t)
    hit = (o + t[..., None] * d) / size
    face = hit.abs() == hit.abs().amax(-1, keepdim=True)
    return t, hit.sign() * face


def _plane(o: Tensor, d: Tensor, size: Tensor) -> tuple[Tensor, Tensor]:
    t = -o[..., 2] / d[..., 2].clamp_max(-_EPS)
    xy = o[..., :2] + t[..., None] * d[..., :2]
    within = ((size[:2] <= 0) | (xy.abs() <= size[:2])).all(-1)
    normal = torch.cat((torch.zeros_like(d[..., :2]), torch.ones_like(d[..., 2:])), -1)
    return torch.where(within & (d[..., 2] < -_EPS), t, MISS), normal


def _cylinder(o: Tensor, d: Tensor, size: Tensor) -> tuple[Tensor, Tensor]:
    radius, half = size[0], size[1]
    best = torch.full_like(d[..., 0], MISS)
    for t in _roots(o[..., :2], d[..., :2], radius):
        z = o[..., 2] + t * d[..., 2]
        best = torch.where((t >= 0) & (t < best) & (z.abs() <= half), t, best)
    side = torch.cat(
        ((o[..., :2] + best[..., None] * d[..., :2]) / radius, torch.zeros_like(d[..., 2:])), -1
    )
    dz = d[..., 2]
    safe = torch.where(dz.abs() > _EPS, dz, 1.0)
    for sign in (-1, 1):
        t = (sign * half - o[..., 2]) / safe
        xy = o[..., :2] + t[..., None] * d[..., :2]
        hit = (t >= 0) & (t < best) & (dz.abs() > _EPS) & (_dot(xy, xy) <= radius.square())
        cap = torch.cat((torch.zeros_like(xy), torch.full_like(d[..., 2:], sign)), -1)
        side = torch.where(hit[..., None], cap, side)
        best = torch.where(hit, t, best)
    return best, side


def _ellipsoid(o: Tensor, d: Tensor, size: Tensor) -> tuple[Tensor, Tensor]:
    near, far = _roots(o / size, d / size, torch.ones_like(size[0]))
    t = torch.where(near >= 0, near, far)
    # The world normal is the normalized gradient of the implicit surface.
    gradient = (o + t[..., None] * d) / size.square()
    return t, gradient / _dot(gradient, gradient).sqrt().clamp_min(_EPS)[..., None]


class TriangleMesh:
    """Two-sided Möller–Trumbore intersections over blocks of local triangles.

    Cache vertices in MuJoCo's compiled mesh frame. Bound temporary storage
    independently of total face count by reducing the nearest face per block.
    """

    def __init__(self, m: mujoco.MjModel, mesh: int, device: torch.device, dtype: torch.dtype):
        start, count = int(m.mesh_faceadr[mesh]), int(m.mesh_facenum[mesh])
        indices = m.mesh_face[start : start + count] + m.mesh_vertadr[mesh]
        triangles = np.asarray(m.mesh_vert[indices], dtype=np.float64)
        vertices, v1, v2 = triangles.transpose(1, 0, 2)
        e1, e2 = v1 - vertices, v2 - vertices
        normals = np.cross(e1, e2)
        area = np.linalg.norm(normals, axis=-1)
        valid = area > 1e-15
        if not valid.any():
            raise ValueError(f"mesh {mesh} has no non-degenerate triangles")
        self._triangles = torch.tensor(
            np.stack(
                (vertices[valid], e1[valid], e2[valid], normals[valid] / area[valid, None]), 1
            ),
            device=device,
            dtype=dtype,
        )

    def __call__(self, o: Tensor, d: Tensor, size: Tensor) -> tuple[Tensor, Tensor]:
        best = torch.full_like(d[..., 0], MISS)
        normal = torch.zeros_like(d)
        block = min(256, max(1, 524288 // best.numel()))
        origin, direction = o.unsqueeze(-2), d.unsqueeze(-2)
        for triangles in self._triangles.split(block):
            base, e1, e2, face = triangles.unbind(1)
            p, r = cross(direction, e2), origin - base
            q = cross(r, e1)
            det = _dot(e1, p)
            valid = _dot(direction, face).abs() > _EPS
            inv = torch.where(valid, det, 1.0).reciprocal()
            u, v = _dot(r, p) * inv, _dot(direction, q) * inv
            t = _dot(e2, q) * inv
            hit = valid & (u >= 0) & (v >= 0) & (u + v <= 1) & (t >= 0)
            depth, index = torch.where(hit, t, MISS).min(-1)
            closer = depth < best
            selected = face.index_select(0, index.flatten()).reshape_as(normal)
            visible = torch.where(_dot(d, selected)[..., None] > 0, -selected, selected)
            normal = torch.where(closer[..., None], visible, normal)
            best = torch.where(closer, depth, best)
        return best, normal


Intersect = Callable[[Tensor, Tensor, Tensor], tuple[Tensor, Tensor]]
PRIMITIVES: dict[int, Intersect] = {
    int(mujoco.mjtGeom.mjGEOM_SPHERE): _sphere,
    int(mujoco.mjtGeom.mjGEOM_BOX): _box,
    int(mujoco.mjtGeom.mjGEOM_CAPSULE): _capsule,
    int(mujoco.mjtGeom.mjGEOM_PLANE): _plane,
    int(mujoco.mjtGeom.mjGEOM_CYLINDER): _cylinder,
    int(mujoco.mjtGeom.mjGEOM_ELLIPSOID): _ellipsoid,
}


def intersector(
    m: mujoco.MjModel,
    i: int,
    device: torch.device,
    dtype: torch.dtype,
    cache: dict[int, TriangleMesh],
) -> Intersect:
    """Return a primitive query or a compiled mesh shared across instances."""
    kind = int(m.geom_type[i])
    if kind == mujoco.mjtGeom.mjGEOM_MESH:
        mesh = int(m.geom_dataid[i])
        if mesh not in cache:
            cache[mesh] = TriangleMesh(m, mesh, device, dtype)
        return cache[mesh]
    if kind not in PRIMITIVES:
        raise NotImplementedError(f"geom {i} has unsupported ray-query type {kind}")
    return PRIMITIVES[kind]
