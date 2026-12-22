"""Fixed-size primitive collision manifolds for batched rigid bodies.

The pair set and shape dispatch are static. Contact distances, normals,
midpoints and Jacobians remain on the device, with no host compaction.
"""

from __future__ import annotations

from collections.abc import Iterator
from itertools import combinations, product

import mujoco
import numpy as np
import torch
from torch import Tensor

from .collision_box import box_box, capsule_box, sphere_box
from .collision_heightfield import HeightField
from .collision_math import Manifold
from .collision_math import length as _length
from .collision_mesh import ConvexHull
from .collision_round import (
    capsule_capsule,
    cylinder_cylinder,
    parallel_cylinders,
    plane_cylinder,
    plane_ellipsoid,
    sphere_cylinder,
    sphere_ellipsoid,
)
from .dynamics import Kinematics
from .math3d import cross, matmul3, matvec, quat_matrix

_PLANE = int(mujoco.mjtGeom.mjGEOM_PLANE)
_HFIELD = int(mujoco.mjtGeom.mjGEOM_HFIELD)
_SPHERE = int(mujoco.mjtGeom.mjGEOM_SPHERE)
_CAPSULE = int(mujoco.mjtGeom.mjGEOM_CAPSULE)
_CYLINDER = int(mujoco.mjtGeom.mjGEOM_CYLINDER)
_ELLIPSOID = int(mujoco.mjtGeom.mjGEOM_ELLIPSOID)
_BOX = int(mujoco.mjtGeom.mjGEOM_BOX)
_MESH = int(mujoco.mjtGeom.mjGEOM_MESH)
_SUPPORTED = {
    (_PLANE, _SPHERE),
    (_PLANE, _BOX),
    (_PLANE, _CAPSULE),
    (_PLANE, _CYLINDER),
    (_PLANE, _ELLIPSOID),
    (_PLANE, _MESH),
    (_HFIELD, _SPHERE),
    (_HFIELD, _CAPSULE),
    (_SPHERE, _SPHERE),
    (_SPHERE, _BOX),
    (_SPHERE, _CAPSULE),
    (_SPHERE, _CYLINDER),
    (_SPHERE, _ELLIPSOID),
    (_SPHERE, _MESH),
    (_CAPSULE, _CAPSULE),
    (_CAPSULE, _BOX),
    (_CAPSULE, _MESH),
    (_BOX, _BOX),
    (_CYLINDER, _CYLINDER),
}


def _ordered(m: mujoco.MjModel, i: int, j: int) -> tuple[int, int]:
    if m.geom_type[i] > m.geom_type[j]:
        i, j = j, i
    if m.geom_type[i] == m.geom_type[j] == _CYLINDER and not parallel_cylinders(m, i, j):
        raise NotImplementedError(
            f"Unsupported collision pair {i}, {j}: cylinder axes must stay parallel"
        )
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


def point_jacobian(kin: Kinematics, body: int | Tensor, points: Tensor) -> Tensor:
    """Translate body origin Jacobians to instantaneous contact points."""
    if isinstance(body, Tensor):
        offset = points - kin.xpos.index_select(1, body).unsqueeze(2)
        angular = kin.jacr.index_select(1, body).unsqueeze(2).transpose(-2, -1)
        linear = kin.jacp.index_select(1, body).unsqueeze(2)
        return linear + cross(angular, offset.unsqueeze(-2)).transpose(-2, -1)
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
        self._half_a = float(m.geom_size[i, 1])
        self._half = float(m.geom_size[j, 1])
        self._size = constant(m.geom_size[j])
        if self._second == _MESH:
            self._hull = ConvexHull(m, j, device, dtype, capsule=self._first == _CAPSULE)
        if self._first == _BOX:
            self._size_a = constant(m.geom_size[i])
        if self._first == _CAPSULE and self._second == _BOX:
            self._features = constant(
                np.array([x for x in product((-1, 0, 1), repeat=3) if any(x)])
            )
        self._margin = float(m.geom_margin[i] + m.geom_margin[j])
        for k in range(m.npair):
            if {i, j} == {m.pair_geom1[k], m.pair_geom2[k]}:
                self._margin = float(m.pair_margin[k])
                break
        if m.opt.enableflags & int(mujoco.mjtEnableBit.mjENBL_OVERRIDE):
            self._margin = float(m.opt.o_margin)
        if self._first == _HFIELD:
            if self._margin:
                raise NotImplementedError("Height field collisions require zero margin")
            half = self._half if self._second == _CAPSULE else 0.0
            self._field = HeightField(m, i, self._radius_b, half, device, dtype)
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
        if self._first == _HFIELD:
            axis = matvec(rb, self._rot_b[:, 2]) if self._second == _CAPSULE else None
            return self._field.collide(a, matmul3(ra, self._rot_a), b, axis)
        if self._second == _MESH:
            rotation = matmul3(rb, self._rot_b)
            if self._first == _PLANE:
                normal = matvec(ra, self._rot_a[:, 2])
                return self._hull.plane(a, normal, b, rotation, self._margin)
            if self._first == _CAPSULE:
                axis = matvec(ra, self._rot_a[:, 2])
                return self._hull.capsule(a, axis, self._radius_a, self._half_a, b, rotation)
            return self._hull.sphere(a, self._radius_a, b, rotation)
        if self._first == _PLANE:
            normal = matvec(ra, self._rot_a[:, 2])[:, None]
            if self._second == _CYLINDER:
                return plane_cylinder(
                    a, normal[:, 0], b, matmul3(rb, self._rot_b), self._radius_b, self._half
                )
            if self._second == _ELLIPSOID:
                return plane_ellipsoid(a, normal[:, 0], b, matmul3(rb, self._rot_b), self._size)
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

        if self._first == _BOX:
            return box_box(
                a, matmul3(ra, self._rot_a), self._size_a, b, matmul3(rb, self._rot_b), self._size
            )
        if self._first == _CAPSULE and self._second == _BOX:
            return capsule_box(
                a,
                matvec(ra, self._rot_a[:, 2]),
                self._radius_a,
                self._half_a,
                b,
                matmul3(rb, self._rot_b),
                self._size,
                self._features,
            )
        if self._first == _CAPSULE:
            return capsule_capsule(
                a,
                matvec(ra, self._rot_a[:, 2]),
                self._radius_a,
                self._half_a,
                b,
                matvec(rb, self._rot_b[:, 2]),
                self._radius_b,
                self._half,
                self._margin,
            )
        if self._first == _CYLINDER:
            return cylinder_cylinder(
                a,
                matmul3(ra, self._rot_a),
                self._radius_a,
                self._half_a,
                b,
                self._radius_b,
                self._half,
            )
        if self._second == _CYLINDER:
            return sphere_cylinder(
                a, self._radius_a, b, matmul3(rb, self._rot_b), self._radius_b, self._half
            )
        if self._second == _ELLIPSOID:
            return sphere_ellipsoid(a, self._radius_a, b, matmul3(rb, self._rot_b), self._size)
        if self._second == _BOX:
            return sphere_box(a, self._radius_a, b, matmul3(rb, self._rot_b), self._size)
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


class BoxPairBatch:
    """Evaluate box pairs in a single narrow phase, with worlds as the outer axis."""

    def __init__(self, shapes: list[PrimitivePair]):
        device = shapes[0]._size.device
        self.a = torch.tensor([s.a for s in shapes], device=device, dtype=torch.long)
        self.b = torch.tensor([s.b for s in shapes], device=device, dtype=torch.long)
        self.first = (
            self.a,
            torch.stack([s._offset_a for s in shapes]),
            torch.stack([s._rot_a for s in shapes]),
            torch.stack([s._size_a for s in shapes]),
        )
        self.second = (
            self.b,
            torch.stack([s._offset_b for s in shapes]),
            torch.stack([s._rot_b for s in shapes]),
            torch.stack([s._size for s in shapes]),
        )

    def collide(self, kin: Kinematics) -> tuple[Manifold, Tensor]:
        def pose(body, offset, local, size):
            rotation = kin.xmat.index_select(1, body)
            center = kin.xpos.index_select(1, body) + matvec(rotation, offset)
            return (
                center.flatten(0, 1),
                matmul3(rotation, local).flatten(0, 1),
                size.expand(center.shape).flatten(0, 1),
            )

        contact = box_box(*pose(*self.first), *pose(*self.second))
        points = contact.point.unflatten(0, (-1, self.a.numel()))
        jac = point_jacobian(kin, self.b, points) - point_jacobian(kin, self.a, points)
        return contact, jac.flatten(0, 1)
