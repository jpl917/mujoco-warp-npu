"""Immutable convex hulls for plane, sphere and capsule contacts.

Read the hull that the MuJoCo compiler selected for collision detection.
All topology decoding and orientation checks happen before simulation.
"""

from __future__ import annotations

import mujoco
import numpy as np
import torch
from torch import Tensor

from .collision_math import Manifold, dot, length, mask_gap, plane_points, select, signed_unit, unit
from .math3d import cross, matvec


class ConvexHull:
    """Compiled hull vertices, adjacency and triangle half-spaces."""

    def __init__(
        self,
        m: mujoco.MjModel,
        geom: int,
        device: torch.device,
        dtype: torch.dtype,
        *,
        capsule: bool = False,
    ):
        mesh = int(m.geom_dataid[geom])
        address = int(m.mesh_graphadr[mesh])
        if address < 0:
            raise NotImplementedError(f"Mesh {mesh} has no compiled convex hull")
        graph = m.mesh_graph[address:]
        nv, nf = int(graph[0]), int(graph[1])
        if nv < 4 or nf < 4:
            raise NotImplementedError(f"Mesh {mesh} needs a volumetric convex hull")
        start, count = int(m.mesh_vertadr[mesh]), int(m.mesh_vertnum[mesh])
        vertices = np.asarray(m.mesh_vert[start : start + count], dtype=np.float64)
        ids = graph[2 + nv : 2 + 2 * nv]
        self.vertices = torch.tensor(vertices[ids], device=device, dtype=dtype)
        self.radius = float(m.geom_rbound[geom])

        # CSR adjacency, padded with the row vertex (explicitly masked at runtime).
        offsets = np.append(graph[2 : 2 + nv], nv + 3 * nf)
        edges = graph[2 + 2 * nv : 2 + 3 * nv + 3 * nf]
        neighbors = np.tile(np.arange(nv)[:, None], (1, int(np.diff(offsets).max()) - 1))
        for k in range(nv):
            edge = edges[offsets[k] : offsets[k + 1] - 1]
            neighbors[k, : len(edge)] = edge
        self.neighbors = torch.tensor(neighbors, device=device, dtype=torch.long)

        face_start = 2 + 3 * nv + 3 * nf
        faces = graph[face_start : face_start + 3 * nf].reshape(-1, 3)
        triangles = vertices[faces]
        vectors = np.roll(triangles, -1, axis=1) - triangles
        normals = np.cross(vectors[:, 0], vectors[:, 1])
        magnitude = np.linalg.norm(normals, axis=1, keepdims=True)
        valid = magnitude[:, 0] > 1e-20
        if valid.sum() < 4:
            raise NotImplementedError(f"Mesh {mesh} has a degenerate hull")
        normals = normals[valid] / magnitude[valid]
        triangles, vectors = triangles[valid], vectors[valid]
        inward = np.cross(normals[:, None], vectors)
        center = vertices[ids].mean(axis=0)
        outside = ((triangles[:, 0] - center) * normals).sum(-1, keepdims=True) > 0
        normals = np.where(outside, normals, -normals)
        self.normals = torch.tensor(normals, device=device, dtype=dtype)
        self.triangles = torch.tensor(triangles, device=device, dtype=dtype)
        self.edges = torch.tensor(vectors, device=device, dtype=dtype)
        self.inward = torch.tensor(inward, device=device, dtype=dtype)
        self.edge_inverse = dot(self.edges, self.edges).clamp_min(1e-30).reciprocal()
        if capsule:
            # The silhouette of a convex polyhedron consists of edges shared
            # by front- and back-facing facets. Precompute this adjacency once.
            face_ids = faces[valid]
            pairs = np.stack((face_ids, np.roll(face_ids, -1, axis=1)), -1).reshape(-1, 2)
            pairs.sort(axis=1)
            unique, incidence, counts = np.unique(
                pairs,
                axis=0,
                return_inverse=True,
                return_counts=True,
            )
            if not np.all(counts == 2):
                raise NotImplementedError("Capsules require a closed, nondegenerate mesh hull")
            adjacent = incidence.argsort().reshape(-1, 2) // 3
            lines = vertices[unique[:, 1]] - vertices[unique[:, 0]]
            self.starts = torch.tensor(vertices[unique[:, 0]], device=device, dtype=dtype)
            self.lines = torch.tensor(lines, device=device, dtype=dtype)
            self.adjacent = torch.tensor(normals[adjacent], device=device, dtype=dtype)
            self.centroid = torch.tensor(center, device=device, dtype=dtype)

    def plane(
        self,
        origin: Tensor,
        normal: Tensor,
        center: Tensor,
        rotation: Tensor,
        margin: float,
    ) -> Manifold:
        """Deepest vertex and up to two separated neighbours, as in MuJoCo 3.5."""
        local_n = matvec(rotation.transpose(-2, -1), normal)
        support = matvec(self.vertices, local_n).argmin(-1)
        first = torch.index_select(self.vertices, 0, support)
        vertex_ids = torch.index_select(self.neighbors, 0, support)
        neighbors = select(self.vertices.expand(center.shape[0], -1, -1), vertex_ids)
        first_gap = dot(first, local_n) + dot(center - origin, normal)
        first_mid = first - 0.5 * first_gap * local_n
        relative = neighbors - first_mid[:, None]
        above = dot(neighbors, local_n[:, None]).squeeze(-1) + dot(center - origin, normal)
        valid = (
            (vertex_ids != support[:, None])
            & (above < margin)
            & (dot(relative, relative).squeeze(-1) >= (self.radius * 0.3) ** 2)
        )
        rank = valid.to(center.dtype).cumsum(1)
        chosen = torch.stack((valid & (rank == 1), valid & (rank == 2)), 1)
        extra = (chosen[..., None] * neighbors[:, None]).sum(2)
        local = torch.cat((first[:, None], extra), 1)
        surface = center[:, None] + matvec(rotation[:, None], local)
        manifold = plane_points(origin, normal, surface)
        active = torch.cat((torch.ones_like(valid[:, :1]), chosen.any(-1)), 1)
        return Manifold(mask_gap(manifold.gap, active), manifold.point, manifold.normal)

    def sphere(
        self,
        sphere: Tensor,
        radius: float,
        center: Tensor,
        rotation: Tensor,
    ) -> Manifold:
        """Exact closest point over hull triangles, including edge and vertex regions."""
        local = matvec(rotation.transpose(-2, -1), sphere - center)
        delta = local[:, None, None] - self.triangles
        signed = dot(delta[:, :, 0], self.normals)
        inside_face = (dot(delta, self.inward) >= 0).all(2)
        face_delta = -signed * self.normals
        parameter = (dot(delta, self.edges) * self.edge_inverse).clamp(0, 1)
        edge_delta = parameter * self.edges - delta
        # For each face use its projection when interior, else its closest edge.
        distances = dot(edge_delta, edge_delta).squeeze(-1)
        nearest = distances.argmin(-1, keepdim=True).unsqueeze(-1)
        edge = torch.gather(edge_delta, 2, nearest.expand(-1, -1, 1, 3)).squeeze(2)
        offset = torch.where(inside_face, face_delta, edge)
        best = dot(offset, offset).argmin(1)
        witness = select(offset, best)[:, 0]
        depth, side = signed.squeeze(-1).max(-1, keepdim=True)
        inward = -torch.index_select(self.normals, 0, side.squeeze(-1))
        normal = torch.where(depth <= 0, inward, unit(witness, inward))
        normal = matvec(rotation, normal)
        gap = torch.where(depth <= 0, depth, length(witness)) - radius
        point = sphere + (radius + 0.5 * gap) * normal
        return Manifold(gap, point[:, None], normal[:, None])

    def capsule(
        self,
        capsule: Tensor,
        axis: Tensor,
        radius: float,
        half: float,
        center: Tensor,
        rotation: Tensor,
    ) -> Manifold:
        """Contact between a finite swept sphere and the compiled convex hull.

        The hull extruded along the capsule axis has the original supporting
        planes plus one new plane per silhouette edge. Their largest signed
        distance gives exact penetration when the axis intersects the hull.
        For a separated axis, a projection that misses the supporting facet
        is resolved by finite segment-to-edge witnesses.
        """
        inverse = rotation.transpose(-2, -1)
        local = matvec(inverse, capsule - center)[:, None]
        u = matvec(inverse, axis)[:, None]
        direction = dot(self.normals, u)
        ends = local - half * signed_unit(direction) * u
        offset = ends[:, :, None] - self.triangles
        face_gap = dot(offset[:, :, 0], self.normals)
        face_depth = face_gap.amax(1)
        eps = 2e-6 if capsule.dtype == torch.float32 else 1e-12
        in_face = (dot(offset, self.inward) >= -eps * self.radius**2).all(2)
        # A planar polygon may have several triangles at the maximal depth.
        preferred = in_face & (face_gap >= face_depth[:, None] - eps * self.radius)
        chosen = (face_gap + preferred * (2 * eps * self.radius)).argmax(1)
        face_normal = torch.index_select(self.normals, 0, chosen.squeeze(1))
        face_point = select(ends, chosen)[:, 0]

        # For a parallel patch, clip the projected segment against all hull
        # planes. Its midpoint avoids a spurious torque from an arbitrary tip.
        projected = local - (face_depth * face_normal)[:, None]
        slack = dot(self.triangles[:, 0] - projected, self.normals)
        stationary = direction.abs() <= eps
        bound = slack / torch.where(stationary, torch.ones_like(direction), direction)
        extent = torch.full_like(bound, half)
        lo = torch.where(direction < -eps, bound, -extent).amax(1).clamp_min(-half)
        hi = torch.where(direction > eps, bound, extent).amin(1).clamp_max(half)
        parallel = (dot(face_normal, u[:, 0]).abs() <= eps) & (lo <= hi)
        parallel = parallel & (~stationary | (slack >= -eps * self.radius)).all(1)
        midpoint = local[:, 0] + 0.5 * (lo + hi) * u[:, 0]
        face_point = torch.where(parallel, midpoint, face_point)

        # Closest witnesses on each finite edge and the capsule centerline.
        delta = local - self.starts
        perpendicular = cross(u, self.lines)
        det = dot(perpendicular, perpendicular)
        t = -dot(cross(delta, self.lines), perpendicular) / det.clamp_min(1e-30)
        t = t.clamp(-half, half)
        edge_sq = dot(self.lines, self.lines).clamp_min(1e-30)
        s = (dot(delta + t * u, self.lines) / edge_sq).clamp(0, 1)
        t = dot(s * self.lines - delta, u).clamp(-half, half)
        s = (dot(delta + t * u, self.lines) / edge_sq).clamp(0, 1)
        anchors = local + t * u
        distances = delta + t * u - s * self.lines
        closest = dot(distances, distances).argmin(1)
        diff = select(distances, closest)[:, 0]

        # Silhouette normals are perpendicular to both the edge and the axis.
        signs = dot(self.adjacent, u[:, :, None]).squeeze(-1)
        silhouette = (signs[..., :1] * signs[..., 1:] <= 0) & (det > eps**2 * edge_sq)
        outward = unit(perpendicular, torch.zeros_like(perpendicular))
        outward = outward * signed_unit(dot(outward, self.starts - self.centroid))
        side_gap = -mask_gap(-dot(delta, outward), silhouette)
        side_depth, side = side_gap.max(1)
        edge_wins = side_depth > face_depth + eps * self.radius
        support = torch.maximum(face_depth, side_depth)
        normal = torch.where(edge_wins, select(outward, side)[:, 0], face_normal)
        anchor = torch.where(edge_wins, select(anchors, side)[:, 0], face_point)
        edge_region = (support > 0) & (edge_wins | ~(preferred.any(1) | parallel))
        normal = torch.where(edge_region, unit(diff, normal), normal)
        anchor = torch.where(edge_region, select(anchors, closest)[:, 0], anchor)
        normal = -matvec(rotation, normal)
        gap = torch.where(edge_region, length(diff), support) - radius
        point = center + matvec(rotation, anchor) + normal * (radius + 0.5 * gap)
        return Manifold(gap, point[:, None], normal[:, None])
