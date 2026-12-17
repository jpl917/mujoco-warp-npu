"""Device-side height field collisions against MuJoCo's triangular prisms."""

from __future__ import annotations

import math

import mujoco
import numpy as np
import torch
from torch import Tensor

from .collision_math import Manifold, dot, length, mask_gap, select, signed_unit, unit
from .math3d import cross, matvec


def _rounded_prism(
    center: Tensor,
    top: Tensor,
    bottom: Tensor,
    up: Tensor,
    axis: Tensor | None,
    half: float,
) -> tuple[Tensor, Tensor, Tensor]:
    """Signed segment distance to a triangular prism and outward normal.

    The closest face plane gives the exact interior distance. For exterior
    points whose projection leaves that face, also check the nine finite edges.
    """
    next_top = torch.cat((top[..., 1:, :], top[..., :1, :]), -2)
    next_bottom = torch.cat((bottom[..., 1:, :], bottom[..., :1, :]), -2)
    top_edges = next_top - top
    # Both triangle windings are counter-clockwise when viewed from above.
    roof = unit(cross(top_edges[..., 0, :], top_edges[..., 1, :]), up)
    walls = unit(cross(top_edges, up), up)
    normals = torch.cat((roof.unsqueeze(-2), -up.expand_as(roof).unsqueeze(-2), walls), -2)
    origins = torch.cat((top[..., :1, :], bottom[..., :1, :], top), -2)
    points = center[:, None, None]
    if axis is not None:
        axis = axis[:, None, None]
        points = points - half * signed_unit(dot(normals, axis)) * axis
    plane = dot(points - origins, normals).squeeze(-1)
    distance, face = plane.max(-1, keepdim=True)
    normal = torch.gather(normals, 2, face.unsqueeze(-1).expand(-1, -1, 1, 3)).squeeze(2)
    anchor = center[:, None].expand_as(normal)
    if axis is not None:
        anchor = torch.gather(points, 2, face.unsqueeze(-1).expand(-1, -1, 1, 3)).squeeze(2)
    projected = anchor - distance * normal
    outside = dot(projected[:, :, None] - origins, normals).amax(2) > 1e-7
    use_edge = (distance > 0) & outside

    base = torch.cat((top, bottom, bottom), -2)
    edges = torch.cat((top_edges, next_bottom - bottom, top - bottom), -2)
    delta = center[:, None, None] - base
    edge_sq = dot(edges, edges).clamp_min(1e-30)
    if axis is not None:
        # Closest points of the bounded capsule axis and each prism edge.
        ortho = cross(axis, edges)
        det = dot(ortho, ortho)
        s = (-dot(cross(delta, edges), ortho) / det.clamp_min(1e-20)).clamp(-half, half)
        t = (dot(delta + s * axis, edges) / edge_sq).clamp(0, 1)
        s = dot(t * edges - delta, axis).clamp(-half, half)
        delta = delta + s * axis
    t = dot(delta, edges) / edge_sq
    offsets = delta - t.clamp(0, 1) * edges
    best = dot(offsets, offsets).argmin(2, keepdim=True)
    closest = torch.gather(offsets, 2, best.expand(-1, -1, -1, 3)).squeeze(2)
    if axis is None:
        return (
            torch.where(use_edge, length(closest), distance),
            torch.where(use_edge, unit(closest, normal), normal),
            anchor,
        )

    # Segment extrusion adds supporting planes parallel to a prism edge and
    # the capsule axis. Test them to distinguish penetration from separation.
    vertices = torch.cat((top, bottom), 2)
    extra = unit(ortho, torch.zeros_like(ortho))
    interior = vertices.mean(2, keepdim=True)
    extra = extra * signed_unit(dot(extra, base - interior))
    support = dot(vertices[:, :, None] - base[..., None, :], extra[..., None, :]).amax(3)
    eligible = (support < 1e-6) & (det > 1e-16)
    extra_gap = -mask_gap(-dot(delta, extra), eligible)
    edge_depth, side = extra_gap.max(2)
    side_index = side.unsqueeze(-1).expand(-1, -1, 1, 3)
    edge_normal = torch.gather(extra, 2, side_index).squeeze(2)
    edge_anchor = center[:, None] + torch.gather(s * axis, 2, side_index).squeeze(2)
    edge_wins = edge_depth > distance
    outside_axis = (distance > 0) | (edge_depth > 0)
    use_edge = outside_axis & (outside | edge_wins)
    nearest = center[:, None] + torch.gather(s * axis, 2, best.expand(-1, -1, -1, 3)).squeeze(2)
    # A parallel segment spanning a whole face has a non-unique witness.
    anchor = torch.where(outside, nearest, anchor)
    normal = torch.where(edge_wins, edge_normal, normal)
    return (
        torch.where(use_edge, length(closest), torch.maximum(distance, edge_depth)),
        torch.where(use_edge, unit(closest, normal), normal),
        torch.where(use_edge, nearest, torch.where(edge_wins, edge_anchor, anchor)),
    )


class HeightField:
    """Gather a fixed-size footprint around each rounded geometry, per world."""

    def __init__(
        self,
        m: mujoco.MjModel,
        geom: int,
        radius: float,
        half: float,
        device: torch.device,
        dtype: torch.dtype,
    ):
        field = int(m.geom_dataid[geom])
        self.nx, self.ny = int(m.hfield_ncol[field]), int(m.hfield_nrow[field])
        x, y, height, self.base = map(float, m.hfield_size[field])
        if self.nx < 2 or self.ny < 2 or self.base <= 0:
            raise NotImplementedError(
                "Height fields require at least 2x2 samples and a positive base"
            )
        self.radius, self.half = radius, half
        self.bound = radius + half
        self.x, self.y = x, y
        self.dx, self.dy = 2 * x / (self.nx - 1), 2 * y / (self.ny - 1)
        start = int(m.hfield_adr[field])
        data = m.hfield_data[start : start + self.nx * self.ny]
        self.heights = torch.tensor(data * height, device=device, dtype=dtype)
        width = min(self.nx - 1, math.ceil(2 * self.bound / self.dx) + 1)
        depth = min(self.ny - 1, math.ceil(2 * self.bound / self.dy) + 1)
        rows, cols = np.indices((depth, width))
        self.rows = torch.tensor(rows.flatten(), device=device, dtype=dtype)
        self.cols = torch.tensor(cols.flatten(), device=device, dtype=dtype)
        self.up = torch.tensor([0.0, 0.0, 1.0], device=device, dtype=dtype)
        self.limit = min(int(mujoco.mjMAXCONPAIR), 2 * width * depth)
        if self.limit < 2 * width * depth:
            self.order = torch.arange(2 * width * depth, device=device, dtype=dtype)

    def collide(
        self, origin: Tensor, rotation: Tensor, body: Tensor, axis: Tensor | None
    ) -> Manifold:
        """Emit one contact per intersected prism, capped in row-major order."""
        center = matvec(rotation.transpose(-2, -1), body - origin)
        if axis is not None:
            axis = matvec(rotation.transpose(-2, -1), axis)
        col = ((center[:, :1] + self.x - self.bound) / self.dx).floor().clamp_min(0) + self.cols
        row = ((center[:, 1:2] + self.y - self.bound) / self.dy).floor().clamp_min(0) + self.rows
        valid = (col < self.nx - 1) & (row < self.ny - 1)
        col, row = col.clamp_max(self.nx - 2), row.clamp_max(self.ny - 2)
        index = row.long() * self.nx + col.long()

        def vertex(dc: int, dr: int) -> Tensor:
            ids = index + (dr * self.nx + dc)
            z = torch.index_select(self.heights, 0, ids.flatten()).reshape_as(col)
            return torch.stack(
                ((col + dc) * self.dx - self.x, (row + dr) * self.dy - self.y, z), -1
            )

        ll, lr, ul, ur = vertex(0, 0), vertex(1, 0), vertex(0, 1), vertex(1, 1)
        first = torch.stack((ul, ll, ur), 2)
        second = torch.stack((ll, lr, ur), 2)
        top = torch.stack((first, second), 2).flatten(1, 2)
        bottom = torch.cat((top[..., :2], torch.full_like(top[..., 2:], -self.base)), -1)
        distance, normal, anchor = _rounded_prism(center, top, bottom, self.up, axis, self.half)
        gap = distance.squeeze(-1) - self.radius
        valid = torch.stack((valid, valid), -1).flatten(1)
        gap = mask_gap(gap, valid)
        if gap.shape[1] > self.limit:
            rank = self.order + (gap >= 0).to(gap.dtype) * gap.shape[1]
            _, chosen = torch.topk(rank, self.limit, dim=1, largest=False)
            gap = torch.gather(gap, 1, chosen)
            normal = select(normal, chosen)
            anchor = select(anchor, chosen)
        normal = matvec(rotation[:, None], normal)
        point = (
            origin[:, None]
            + matvec(rotation[:, None], anchor)
            - normal * (self.radius + 0.5 * gap.clamp_max(self.radius)[..., None])
        )
        return Manifold(gap, point, normal)
