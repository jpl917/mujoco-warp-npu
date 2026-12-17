"""Analytic contacts for capsules, cylinders and an ellipsoid on a plane."""

from __future__ import annotations

import math

import mujoco
import numpy as np
import torch
from torch import Tensor

from .collision_math import Manifold, dot, length, mask_gap, plane_points, signed_unit, unit
from .math3d import cross, matvec


def parallel_cylinders(m: mujoco.MjModel, i: int, j: int) -> bool:
    """Prove invariant parallelism on both paths to the common ancestor.

    The common ancestor may rotate freely because it transforms both axes
    identically. Below it, only slides and hinges preserving the local axis
    can be certified using the compiled rigid-body tree.
    """

    def rotate(quat: np.ndarray, vector: np.ndarray) -> np.ndarray:
        w, xyz = quat[0], quat[1:]
        v = 2 * np.cross(xyz, vector)
        return vector + w * v + np.cross(xyz, v)

    def ancestry(body: int) -> list[int]:
        result = [body]
        while body:
            body = int(m.body_parentid[body])
            result.append(body)
        return result

    path_i = ancestry(int(m.geom_bodyid[i]))
    path_j = ancestry(int(m.geom_bodyid[j]))
    ancestor = next(b for b in path_j if b in path_i)
    axes = []
    for geom, path in ((i, path_i), (j, path_j)):
        axis = rotate(m.geom_quat[geom], np.array([0.0, 0.0, 1.0]))
        for body in path:
            if body == ancestor:
                break
            if m.body_mocapid[body] >= 0:
                return False
            first = int(m.body_jntadr[body])
            for joint in range(first, first + int(m.body_jntnum[body])):
                if m.jnt_type[joint] == mujoco.mjtJoint.mjJNT_SLIDE:
                    continue
                if m.jnt_type[joint] != mujoco.mjtJoint.mjJNT_HINGE:
                    return False
                if np.linalg.norm(np.cross(axis, m.jnt_axis[joint])) > 1e-10:
                    return False
            axis = rotate(m.body_quat[body], axis)
        axes.append(axis)
    return bool(np.linalg.norm(np.cross(*axes)) <= 1e-10)


def cylinder_cylinder(
    a: Tensor,
    rotation: Tensor,
    radius_a: float,
    half_a: float,
    b: Tensor,
    radius_b: float,
    half_b: float,
) -> Manifold:
    """Exact distance for two cylinders with invariant parallel axes.

    Their Minkowski difference is a cylinder with summed radii and heights.
    Split the overlap witness proportionally when the contact is not unique.
    """
    axis = rotation[..., 2]
    height = dot(b - a, axis)
    radial = b - a - height * axis
    direction = unit(radial, rotation[..., 0], eps=1e-8)
    cap_axis = signed_unit(height) * axis
    radii = radius_a + radius_b
    halves = half_a + half_b
    side = length(radial) - radii
    cap = height.abs() - halves
    rim = side.clamp_min(0) * direction + cap.clamp_min(0) * cap_axis
    gap = length(rim) + torch.maximum(side, cap).clamp_max(0)
    normal = unit(rim, torch.where(side > cap, direction, cap_axis))
    across = torch.where(
        (side > cap) | (side > 0),
        direction * (radius_a + 0.5 * side),
        radial * (radius_a / radii),
    )
    along = torch.where(
        (cap >= side) | (cap > 0),
        cap_axis * (half_a + 0.5 * cap),
        axis * height * (half_a / halves),
    )
    return Manifold(gap, (a + across + along)[:, None], normal[:, None])


def capsule_capsule(
    a: Tensor,
    u: Tensor,
    radius_a: float,
    half_a: float,
    b: Tensor,
    v: Tensor,
    radius_b: float,
    half_b: float,
    margin: float,
) -> Manifold:
    """Closest segment witnesses, or two endpoint projections for parallel axes."""
    delta = b - a
    du, dv, uv = dot(delta, u), dot(delta, v), dot(u, v)
    perpendicular = cross(u, v)
    det = dot(perpendicular, perpendicular)
    parallel = det * (half_a * half_b) ** 2 < 1e-15

    # The cross-product form avoids subtracting near-equal dot products.
    s = (dot(cross(delta, v), perpendicular) / det.clamp_min(1e-20)).clamp(-half_a, half_a)
    t = (s * uv - dv).clamp(-half_b, half_b)
    s = (du + t * uv).clamp(-half_a, half_a)
    closest_a = a + u * s
    closest_b = b + v * t

    # Parallel patches use the first two valid witnesses in MuJoCo order.
    tips_a = a[:, None] + half_a * torch.stack((u, -u), 1)
    tips_b = b[:, None] + half_b * torch.stack((v, -v), 1)
    on_a = dot(tips_b - a[:, None], u[:, None]).clamp(-half_a, half_a)
    on_b = dot(tips_a - b[:, None], v[:, None]).clamp(-half_b, half_b)
    ends_a = torch.cat((tips_a, a[:, None] + on_a * u[:, None]), 1)
    ends_b = torch.cat((b[:, None] + on_b * v[:, None], tips_b), 1)
    offset = ends_a - ends_b
    valid = dot(offset, offset) <= (radius_a + radius_b + margin) ** 2
    rank = valid.to(a.dtype).cumsum(1)
    keep = torch.cat((valid & (rank == 1), valid & (rank == 2)), -1)

    def witnesses(ends: Tensor, nearest: Tensor) -> Tensor:
        selected = (keep.unsqueeze(-1) * ends.unsqueeze(-2)).sum(1)
        return torch.where(parallel[:, None], selected, nearest[:, None])

    first = witnesses(ends_a, closest_a)
    second = witnesses(ends_b, closest_b)
    fallback = torch.cat((torch.ones_like(uv), torch.zeros_like(u[:, 1:])), -1)
    normal = unit(second - first, unit(perpendicular, fallback)[:, None])
    gap = length(second - first) - radius_a - radius_b
    point = first + normal * (radius_a + 0.5 * gap)
    single = torch.cat((~parallel, torch.zeros_like(parallel)), 1)
    active = torch.where(parallel, keep.any(1), single)
    return Manifold(mask_gap(gap.squeeze(-1), active), point, normal)


def sphere_cylinder(
    a: Tensor,
    radius_a: float,
    b: Tensor,
    rot: Tensor,
    radius_b: float,
    half: float,
) -> Manifold:
    """Exact signed distance to the side, cap or rim of a finite cylinder."""
    axis = rot[..., 2]
    height = dot(a - b, axis)
    radial = (a - b) - height * axis
    axial_gap = height.abs() - half
    radial_gap = length(radial) - radius_b
    cap = torch.where(height > 0, axis, -axis)
    # On the cylinder axis the nearest side is not unique. The normal from
    # sphere to cylinder must point along local +X, matching MuJoCo's tie.
    side = unit(radial, -rot[..., 0])
    corner = radial_gap.clamp_min(0) * side + axial_gap.clamp_min(0) * cap
    interior = torch.maximum(axial_gap, radial_gap).clamp_max(0)
    normal = -unit(corner, torch.where(axial_gap > radial_gap, cap, side))
    gap = length(corner) + interior - radius_a
    point = a + normal * (radius_a + 0.5 * gap)
    return Manifold(gap, point[:, None], normal[:, None])


def plane_cylinder(
    origin: Tensor,
    n: Tensor,
    center: Tensor,
    rot: Tensor,
    radius: float,
    half: float,
) -> Manifold:
    """Sample the two supporting rims and a triangle on the lower cap."""
    axis = rot[..., 2]
    axis = torch.where(dot(n, axis) > 0, -axis, axis)
    radial = radius * unit(axis * dot(axis, n) - n, rot[..., 0], eps=1e-6)
    side = (math.sqrt(3) / 2) * cross(radial, axis)
    lower = center + half * axis
    surface = torch.stack(
        (
            lower + radial,
            center - half * axis + radial,
            lower - 0.5 * radial + side,
            lower - 0.5 * radial - side,
        ),
        1,
    )
    return plane_points(origin, n, surface)


def plane_ellipsoid(
    origin: Tensor,
    n: Tensor,
    center: Tensor,
    rot: Tensor,
    size: Tensor,
) -> Manifold:
    """Transform the ellipsoid's exact support point along the plane normal."""
    scaled = size * matvec(rot.transpose(-2, -1), n)
    local = size * scaled / length(scaled).clamp_min(1e-15)
    return plane_points(origin, n, (center - matvec(rot, local))[:, None])


def sphere_ellipsoid(
    sphere: Tensor,
    radius: float,
    center: Tensor,
    rot: Tensor,
    size: Tensor,
) -> Manifold:
    """Closest point on a triaxial ellipsoid, including interior sphere centers.

    Shift the Lagrange multiplier by the shortest squared semi-axis. In this
    parameter the secular equation is monotone on [0, |size * local|] even
    for interior queries. Fixed bisection bounds avoid device synchronization.
    """
    local = matvec(rot.transpose(-2, -1), sphere - center)
    squares = size.square()
    offset = squares - squares.amin()
    weighted = size * local
    lower = (weighted.abs() - offset).amax(-1, keepdim=True).clamp_min(0)
    upper = length(weighted)
    for _ in range(32 if sphere.dtype == torch.float32 else 56):
        mid = 0.5 * (lower + upper)
        scaled = weighted / (offset + mid).clamp_min(1e-30)
        outside = dot(scaled, scaled) > 1
        lower = torch.where(outside, mid, lower)
        upper = torch.where(outside, upper, mid)

    # At the medial axis the multiplier can sit at the pole. The remaining
    # norm belongs to the shortest eigenspace; choose its first basis vector.
    short = offset == 0
    regular = weighted / torch.where(short, torch.ones_like(offset), offset)
    free = (1 - dot(regular, regular)).clamp_min(0).sqrt()
    singular = ((weighted * short).abs().sum(-1, keepdim=True) == 0) & (free > 0)
    basis = short & (short.to(size.dtype).cumsum(0) == 1)
    scaled = weighted / (offset + upper).clamp_min(1e-30)
    witness = size * torch.where(singular, regular + basis * free, scaled)
    outward = unit(witness / squares, rot[..., 0])
    gap = dot(local - witness, outward) - radius
    normal = -matvec(rot, outward)
    point = sphere + normal * (radius + 0.5 * gap)
    return Manifold(gap, point[:, None], normal[:, None])
