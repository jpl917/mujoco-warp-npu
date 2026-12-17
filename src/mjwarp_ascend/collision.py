"""Fixed-size primitive collision manifolds for batched rigid bodies.

The pair set and shape dispatch are static. Contact distances, normals,
midpoints and Jacobians remain on the device, with no host compaction.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from itertools import combinations

import mujoco
import numpy as np
import torch
from torch import Tensor

from .dynamics import Kinematics
from .math3d import cross, matmul3, matvec, quat_matrix

_PLANE = int(mujoco.mjtGeom.mjGEOM_PLANE)
_SPHERE = int(mujoco.mjtGeom.mjGEOM_SPHERE)
_CAPSULE = int(mujoco.mjtGeom.mjGEOM_CAPSULE)
_BOX = int(mujoco.mjtGeom.mjGEOM_BOX)
_SUPPORTED = {
    (_PLANE, _SPHERE),
    (_PLANE, _BOX),
    (_PLANE, _CAPSULE),
    (_SPHERE, _SPHERE),
    (_SPHERE, _BOX),
    (_SPHERE, _CAPSULE),
}


def _ordered(m: mujoco.MjModel, i: int, j: int) -> tuple[int, int]:
    if m.geom_type[i] > m.geom_type[j]:
        i, j = j, i
    if (m.geom_type[i], m.geom_type[j]) not in _SUPPORTED:
        kinds = [mujoco.mjtGeom(int(m.geom_type[g])).name for g in (i, j)]
        raise NotImplementedError(f"Unsupported collision pair {i}, {j}: {' / '.join(kinds)}")
    return i, j


def candidates(m: mujoco.MjModel) -> Iterator[tuple[int, int, int | None]]:
    """Yield explicit pairs first, then apply MuJoCo's dynamic collision filters."""
    explicit = set()
    for pair in range(m.npair):
        i, j = int(m.pair_geom1[pair]), int(m.pair_geom2[pair])
        key = (min(i, j), max(i, j))
        if key in explicit:
            raise NotImplementedError(f"Duplicate explicit contact pair {key}")
        if m.body_weldid[m.geom_bodyid[i]] == m.body_weldid[m.geom_bodyid[j]]:
            raise NotImplementedError(f"Explicit contact within a welded body {key}")
        explicit.add(key)
        yield (*_ordered(m, i, j), pair)

    excluded = set(map(int, m.exclude_signature))
    parent_filter = not (m.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_FILTERPARENT))
    for i, j in combinations(range(m.ngeom), 2):
        if (i, j) in explicit:
            continue
        if not (
            (m.geom_contype[i] & m.geom_conaffinity[j])
            or (m.geom_contype[j] & m.geom_conaffinity[i])
        ):
            continue
        a, b = sorted((int(m.geom_bodyid[i]), int(m.geom_bodyid[j])))
        if (a << 16) + b in excluded:
            continue
        wa, wb = int(m.body_weldid[a]), int(m.body_weldid[b])
        if wa == wb:
            continue
        if (
            parent_filter
            and wa
            and wb
            and (
                m.body_weldid[m.body_parentid[wa]] == wb or m.body_weldid[m.body_parentid[wb]] == wa
            )
        ):
            continue
        yield (*_ordered(m, i, j), None)


def _length(x: Tensor) -> Tensor:
    return (x * x).sum(-1, keepdim=True).sqrt()


def tangents(normal: Tensor, hint: Tensor | None = None) -> tuple[Tensor, Tensor]:
    """Construct orthonormal pyramid axes with MuJoCo's preferred tangent."""
    x, y, z = normal.unbind(-1)
    use_y = y.abs() < 0.5
    zero = torch.zeros_like(x)
    default = torch.stack(
        (torch.where(use_y, -z, y), torch.where(use_y, zero, -x), torch.where(use_y, x, zero)), -1
    )
    if hint is not None:
        axis = cross(normal, hint)
        default = torch.where(_length(axis) > 1e-7, axis, default)
    second = default / _length(default).clamp_min(1e-15)
    return cross(second, normal), second


@dataclass(frozen=True)
class Manifold:
    """Signed gaps (B, P) and corresponding world vectors (B, P, 3)."""

    gap: Tensor
    point: Tensor
    normal: Tensor
    tangent_hint: Tensor | None = None


def point_jacobian(kin: Kinematics, body: int, points: Tensor) -> Tensor:
    """Translate body origin Jacobians to instantaneous contact points."""
    offset = points - kin.xpos[:, body, None]
    angular = kin.jacr[:, body, None].transpose(-2, -1)
    return kin.jacp[:, body, None] + cross(angular, offset.unsqueeze(-2)).transpose(-2, -1)


class PrimitivePair:
    """Geometry shared by all worlds for one candidate pair."""

    def __init__(self, m: mujoco.MjModel, i: int, j: int, device: torch.device, dtype: torch.dtype):
        def constant(value: np.ndarray) -> Tensor:
            return torch.tensor(value, device=device, dtype=dtype)

        self.a, self.b = int(m.geom_bodyid[i]), int(m.geom_bodyid[j])
        self._first, self._second = int(m.geom_type[i]), int(m.geom_type[j])
        self._offset_a, self._offset_b = constant(m.geom_pos[i]), constant(m.geom_pos[j])
        self._rot_a = quat_matrix(constant(m.geom_quat[i]))
        self._rot_b = quat_matrix(constant(m.geom_quat[j]))
        self._radius_a = float(m.geom_size[i, 0])
        self._radius_b = float(m.geom_size[j, 0])
        self._half = float(m.geom_size[j, 1])
        self._size = constant(m.geom_size[j])
        if self._first == _PLANE and self._second == _BOX:
            # Opposite corners have opposite projection onto any plane normal.
            # One representative per pair suffices to pick the four lower corners.
            signs = 2 * ((np.arange(4)[:, None] >> np.arange(3)) & 1) - 1
            self._corners = constant(signs * m.geom_size[j])

    def collide(self, kin: Kinematics) -> Manifold:
        """Compute the contact candidates, including separated points."""
        ra, rb = kin.xmat[:, self.a], kin.xmat[:, self.b]
        a = kin.xpos[:, self.a] + matvec(ra, self._offset_a)
        b = kin.xpos[:, self.b] + matvec(rb, self._offset_b)
        if self._first == _PLANE:
            normal = matvec(ra, self._rot_a[:, 2])[:, None]
            hint = None
            if self._second == _BOX:
                rotation = matmul3(rb, self._rot_b)
                corner = matvec(rotation[:, None], self._corners)
                upwards = (corner * normal).sum(-1, keepdim=True) > 0
                surface = b[:, None] + torch.where(upwards, -corner, corner)
            else:
                centers = b[:, None]
                if self._second == _CAPSULE:
                    axis = matvec(rb, self._rot_b[:, 2])
                    centers = centers + self._half * torch.stack((axis, -axis), 1)
                    hint = axis[:, None]
                surface = centers - normal * self._radius_b
            gap = ((surface - a[:, None]) * normal).sum(-1)
            return Manifold(gap, surface - 0.5 * gap[..., None] * normal, normal, hint)

        if self._second == _BOX:
            return self._sphere_box(a, b, matmul3(rb, self._rot_b))
        axis = matvec(rb, self._rot_b[:, 2])
        if self._second == _CAPSULE:
            along = ((a - b) * axis).sum(-1, keepdim=True)
            b = b + axis * along.clamp(-self._half, self._half)
        length = _length(b - a)
        fallback = torch.cat((torch.ones_like(length), torch.zeros_like(b[:, 1:])), -1)
        perpendicular = cross(matvec(ra, self._rot_a[:, 2]), axis)
        norm = _length(perpendicular)
        fallback = torch.where(norm >= 1e-15, perpendicular / norm.clamp_min(1e-15), fallback)
        normal = torch.where(length > 1e-15, (b - a) / length.clamp_min(1e-15), fallback)
        gap = length - self._radius_a - self._radius_b
        point = a + normal * (self._radius_a + 0.5 * gap)
        return Manifold(gap, point[:, None], normal[:, None])

    def _sphere_box(self, a: Tensor, b: Tensor, rotation: Tensor) -> Manifold:
        center = matvec(rotation.transpose(-2, -1), a - b)
        delta = torch.minimum(torch.maximum(center, -self._size), self._size) - center
        length = _length(delta)
        # Embedded centers resolve against the nearest face; break ties by axis.
        clearance = self._size - center.abs()
        x, y, z = clearance.unbind(-1)
        use_x = (x <= y) & (x <= z)
        use_y = ~use_x & (y <= z)
        mask = torch.stack((use_x, use_y, ~(use_x | use_y)), -1).to(center.dtype)
        inward = torch.where(center > 0, -mask, mask)
        inside = length <= 1e-15
        local = torch.where(inside, inward, delta / length.clamp_min(1e-15))
        normal = matvec(rotation, local)
        gap = (
            torch.where(inside, -(clearance * mask).sum(-1, keepdim=True), length) - self._radius_a
        )
        point = a + normal * (self._radius_a + 0.5 * gap)
        return Manifold(gap, point[:, None], normal[:, None])
