"""Finite box features and clipped manifolds in a static batch layout."""

from __future__ import annotations

import torch
from torch import Tensor

from .collision_math import Manifold, dot, length, mask_gap, select, signed_unit
from .math3d import cross, matvec


def _sphere_box_local(center: Tensor, size: Tensor, radius: float) -> tuple[Tensor, Tensor]:
    """Signed sphere distance and inward normal in the local frame of the box."""
    delta = torch.minimum(torch.maximum(center, -size), size) - center
    norm = length(delta)
    clearance = size - center.abs()
    x, y, z = clearance.unbind(-1)
    use_x = (x <= y) & (x <= z)
    use_y = ~use_x & (y <= z)
    mask = torch.stack((use_x, use_y, ~(use_x | use_y)), -1).to(center.dtype)
    inward = torch.where(center > 0, -mask, mask)
    inside = norm <= 1e-15
    normal = torch.where(inside, inward, delta / norm.clamp_min(1e-15))
    gap = torch.where(inside, -dot(clearance, mask), norm) - radius
    return gap, normal


def sphere_box(a: Tensor, radius: float, b: Tensor, rotation: Tensor, size: Tensor) -> Manifold:
    center = matvec(rotation.transpose(-2, -1), a - b)
    gap, local = _sphere_box_local(center, size, radius)
    normal = matvec(rotation, local)
    point = a + normal * (radius + 0.5 * gap)
    return Manifold(gap, point[:, None], normal[:, None])


def _other_witness(
    nearest: Tensor,
    direction: Tensor,
    t: Tensor,
    half: float,
    size: Tensor,
) -> tuple[Tensor, Tensor]:
    """Clip the second capsule witness according to its supporting feature.

    A face allows travel until the projected axis leaves that face. On an
    edge or corner, the relative octants choose which neighbouring feature
    is reached. MuJoCo emits both rows even if the displacement clips to zero.
    """
    eps = 1e-6 if nearest.dtype == torch.float32 else 1e-12
    constrained = nearest.abs() >= (1 - eps) * size
    count = constrained.to(nearest.dtype).sum(-1, keepdim=True)
    flip = (direction > 0) != (nearest > 0)
    flipped = (flip & constrained).to(nearest.dtype).sum(-1, keepdim=True)
    along = direction.abs()
    extent = 2 * size / along.clamp_min(1e-20)
    bound = torch.full_like(nearest, 2 * half)
    ones = torch.ones_like(t)

    def reach(sign: Tensor) -> Tensor:
        slack = size - nearest * signed_unit(direction) * sign
        return torch.where(along > 1e-15, slack.clamp_min(0) / along.clamp_min(1e-20), bound)

    face_dir = -signed_unit(t)
    face_step = torch.where(constrained, bound, reach(face_dir)).amin(-1, keepdim=True)
    face_step = face_dir * torch.minimum(half - face_dir * t, face_step)
    face_valid = (count == 1) & (nearest.abs() > size).any(-1, keepdim=True)

    # On an edge, follow the face tangent closest to the capsule axis.
    dominant = (along * constrained).argmax(-1, keepdim=True)
    mask = torch.cat(tuple(dominant == i for i in range(3)), -1)
    edge_dir = torch.where((flip & mask).any(-1, keepdim=True), ones, -ones)
    edge_bound = torch.where(mask, extent, torch.where(constrained, bound, reach(edge_dir)))
    edge_step = edge_dir * torch.minimum(half - edge_dir * t, edge_bound.amin(-1, keepdim=True))
    edge_valid = (count == 2) & (flipped == 1)

    # At a corner only a mixed octant permits an adjacent contact.
    exceptional = flip == (flipped == 1)
    along_edge = (direction.square() * exceptional).sum(-1, keepdim=True) > 0.5
    corner_dir = torch.where((flipped == 1) == along_edge, ones, -ones)
    span = torch.where(exceptional == along_edge, extent, bound).amin(-1, keepdim=True)
    corner_step = corner_dir * torch.minimum(half - corner_dir * t, span)
    corner_valid = (count == 3) & (flipped > 0) & (flipped < 3)
    step = torch.where(face_valid, face_step, torch.where(edge_valid, edge_step, corner_step))
    return t + step, face_valid | edge_valid | corner_valid


def capsule_box(
    a: Tensor,
    axis: Tensor,
    radius: float,
    half: float,
    b: Tensor,
    rotation: Tensor,
    size: Tensor,
    features: Tensor,
) -> Manifold:
    """Minimize squared segment-to-box distance on each face, edge and vertex.

    Each row of features fixes 1, 2 or 3 coordinates at a signed half-extent.
    The exact minimum lies at a stationary point of one such quadratic or
    at a segment endpoint. Evaluate actual clamped distances to discard roots
    outside the part of the line belonging to that feature.
    """
    inverse = rotation.transpose(-2, -1)
    origin = matvec(inverse, a - b)
    direction = matvec(inverse, axis)
    projected = direction[:, None] * features.abs()
    numerator = dot(features * size - origin[:, None], projected)
    parameter = numerator / dot(projected, projected).clamp_min(1e-20)
    endpoint = torch.full_like(parameter[:, :1], half)
    ts = torch.cat((-endpoint, endpoint, parameter.clamp(-half, half)), 1)
    centers = origin[:, None] + ts * direction[:, None]
    outside = (centers.abs() - size).clamp_min(0)
    index = dot(outside, outside).argmin(1, keepdim=True)
    t = torch.gather(ts, 1, index).squeeze(1)
    nearest = origin + direction * t
    other, use_other = _other_witness(nearest, direction, t, half, size)
    local = torch.stack((nearest, origin + direction * other), 1)
    gap, normal = _sphere_box_local(local, size, radius)
    point = local + normal * (radius + 0.5 * gap)
    active = torch.cat((torch.ones_like(use_other), use_other), 1)
    return Manifold(
        mask_gap(gap.squeeze(-1), active),
        b[:, None] + matvec(rotation[:, None], point),
        matvec(rotation[:, None], normal),
    )


def _face(center: Tensor, axes: Tensor, size: Tensor, out: Tensor) -> tuple[Tensor, ...]:
    """Face center, outward unit normal and two half-edges."""
    local = matvec(axes, out)
    index = local.abs().argmax(-1, keepdim=True)
    direction = select(axes, index)[:, 0]
    normal = direction * signed_unit(dot(direction, out))
    scaled = axes * size[..., None]
    surface = center + select(scaled, index)[:, 0] * signed_unit(dot(direction, out))
    u = select(scaled, (index + 1) % 3)[:, 0]
    v = select(scaled, (index + 2) % 3)[:, 0]
    return surface, normal, u, v


def _corners(center: Tensor, u: Tensor, v: Tensor) -> Tensor:
    return center[:, None] + torch.stack((u + v, v - u, -u - v, u - v), 1)


def _inside(points: Tensor, center: Tensor, u: Tensor, v: Tensor, eps: float) -> Tensor:
    delta = points - center[:, None]
    x = dot(delta, u[:, None]).abs() <= dot(u, u)[:, None] * (1 + eps)
    y = dot(delta, v[:, None]).abs() <= dot(v, v)[:, None] * (1 + eps)
    return (x & y).squeeze(-1)


def _face_patch(
    reference: tuple[Tensor, ...], incident: tuple[Tensor, ...], eps: float
) -> tuple[Tensor, Tensor]:
    """Clip incident face to reference side planes using all 16 edge crossings."""
    ref, normal, ru, rv = reference
    inc, inward, iu, iv = incident
    a = _corners(ref, ru, rv)
    b = _corners(inc, iu, iv)

    # Lift reference vertices onto the incident plane along the separating axis.
    depth = dot(inc[:, None] - a, inward[:, None]) / dot(normal, inward)[:, None].clamp_max(-1e-12)
    lifted = a + depth * normal[:, None]
    b_ok = _inside(b, ref, ru, rv, eps)
    a_ok = _inside(lifted, inc, iu, iv, eps)
    # Reject coincident corners already represented by the incident rectangle.
    sep = lifted[:, :, None] - b[:, None]
    scale_sq = dot(iu, iu) + dot(iv, iv)
    a_ok = a_ok & (dot(sep, sep).squeeze(-1).amin(-1) > eps**2 * scale_sq)

    # Solve the two line parameters in projection onto the reference plane.
    ea = (torch.cat((a[:, 1:], a[:, :1]), 1) - a)[:, :, None]
    eb = (torch.cat((b[:, 1:], b[:, :1]), 1) - b)[:, None]
    diff = b[:, None] - a[:, :, None]
    n = normal[:, None, None]
    determinant = dot(cross(ea, eb), n)
    nonparallel = determinant.abs() > eps * length(ea) * length(eb)
    denominator = torch.where(nonparallel, determinant, torch.ones_like(determinant))
    ta = dot(cross(diff, eb), n) / denominator
    tb = dot(cross(diff, ea), n) / denominator
    # Endpoints are accounted for in the two sets of vertices above.
    crosses = nonparallel & (ta > eps) & (ta < 1 - eps) & (tb > eps) & (tb < 1 - eps)
    cuts = (b[:, None] + eb * tb).flatten(1, 2)
    valid = torch.cat((b_ok, a_ok, crosses.flatten(1)), 1)
    points = torch.cat((b, lifted, cuts), 1)
    distance = dot(points - ref[:, None], normal[:, None]).squeeze(-1)
    distance = mask_gap(distance, valid)
    # Intersection of two quadrilaterals has at most eight vertices.
    _, indices = torch.topk(distance, 8, dim=1, largest=False)
    gap = torch.gather(distance, 1, indices)
    midpoints = select(points, indices) - 0.5 * gap[..., None] * normal[:, None]
    midpoints = torch.where(torch.gather(valid, 1, indices)[..., None], midpoints, ref[:, None])
    return gap, midpoints


def _support_edge(
    center: Tensor,
    axes: Tensor,
    size: Tensor,
    normal: Tensor,
    index: Tensor,
) -> tuple[Tensor, Tensor]:
    """A point on the supporting line and its unit direction."""
    support = center + matvec(axes.transpose(1, 2), signed_unit(matvec(axes, normal)) * size)
    return support, select(axes, index)[:, 0]


def box_box(
    a: Tensor,
    rot_a: Tensor,
    size_a: Tensor,
    b: Tensor,
    rot_b: Tensor,
    size_b: Tensor,
) -> Manifold:
    """Separating-axis test with face clipping and an edge-edge witness."""
    eps = 1e-6 if a.dtype == torch.float32 else 1e-12
    axes_a, axes_b = rot_a.transpose(1, 2), rot_b.transpose(1, 2)
    edges = cross(axes_a[:, :, None], axes_b[:, None]).flatten(1, 2)
    norm = length(edges)
    directions = torch.cat((axes_a, axes_b, edges / norm.clamp_min(eps)), 1)
    delta = matvec(directions, b - a)
    projections_a = dot(directions[:, :, None], axes_a[:, None]).abs().squeeze(-1)
    projections_b = dot(directions[:, :, None], axes_b[:, None]).abs().squeeze(-1)
    gaps = delta.abs() - matvec(projections_a, size_a) - matvec(projections_b, size_b)
    edge_gaps = -mask_gap(-gaps[:, 6:], norm.squeeze(-1) > eps)
    # Prefer a face manifold over a numerically indistinguishable edge witness.
    face_gap, face_id = gaps[:, :6].max(-1, keepdim=True)
    edge_gap, edge_id = edge_gaps.max(-1, keepdim=True)
    edge = edge_gap > face_gap + eps * (size_a.sum(-1, keepdim=True) + size_b.sum(-1, keepdim=True))
    winner = torch.where(edge, edge_id + 6, face_id)
    n = select(directions, winner)[:, 0] * signed_unit(torch.gather(delta, 1, winner))

    # Use the winning face's frame as the reference and point its normal outwards.
    face_a = _face(a, axes_a, size_a, n)
    face_b = _face(b, axes_b, size_b, -n)
    ref_a = face_id < 3
    ref = tuple(torch.where(ref_a, x, y) for x, y in zip(face_a, face_b, strict=True))
    inc = tuple(torch.where(ref_a, y, x) for x, y in zip(face_a, face_b, strict=True))
    gap, points = _face_patch(ref, inc, eps)

    # Cross-axis winner: the closest point on each supporting line lies on its edge.
    p, u = _support_edge(a, axes_a, size_a, n, edge_id // 3)
    q, v = _support_edge(b, axes_b, size_b, -n, edge_id % 3)
    perp = cross(u, v)
    det = dot(perp, perp).clamp_min(eps**2)
    witness_a = p + u * (dot(cross(q - p, v), perp) / det)
    midpoint = witness_a + 0.5 * edge_gap * n
    edge_dist = torch.cat((edge_gap, torch.full_like(gap[:, 1:], 1e6)), 1)
    return Manifold(
        torch.where(edge, edge_dist, gap),
        torch.where(edge[:, None], midpoint[:, None], points),
        n[:, None],
    )
