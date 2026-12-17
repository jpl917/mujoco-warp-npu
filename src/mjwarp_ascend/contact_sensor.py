# Adapted from MuJoCo Warp sensor.py, Copyright 2025 The Newton Developers.
# SPDX-License-Identifier: Apache-2.0
"""MuJoCo contact sensor matching, slot reduction and wrench conventions."""

from __future__ import annotations

from enum import IntEnum

import mujoco
import numpy as np
import torch
from torch import Tensor

from .collision import tangents
from .contact import ContactBatch
from .math3d import cross, matvec
from .sensor_frames import Frames, Key, Observations


class _Reduction(IntEnum):
    NONE = 0
    MIN_DISTANCE = 1
    MAX_FORCE = 2
    NET_FORCE = 3


def _filter(m: mujoco.MjModel, key: Key) -> frozenset[int]:
    """Resolve a geometry, body or subtree to a fixed set of geom IDs."""
    kind, index = key
    if kind in {"UNKNOWN", "SITE"}:
        return frozenset(range(m.ngeom))
    if kind == "GEOM":
        return frozenset([index])
    if kind not in {"BODY", "XBODY"}:
        raise NotImplementedError(f"Unsupported contact filter {kind}")
    bodies = {index}
    if kind == "XBODY":
        for b in range(index + 1, m.nbody):
            if m.body_parentid[b] in bodies:
                bodies.add(b)
    return frozenset(i for i, b in enumerate(m.geom_bodyid) if b in bodies)


def _project(vector: Tensor, n: Tensor, u: Tensor, sign: int) -> Tensor:
    # When swapping objects both normal and first tangent reverse. Their
    # cross product stays fixed, so only the third local component changes.
    v = cross(n, u)
    return torch.stack(
        ((vector * n).sum(-1), (vector * u).sum(-1), sign * (vector * v).sum(-1)), -1
    )


class ContactSensor:
    """Read fixed-size solver contact slots without compacting them on the CPU."""

    def __init__(self, m: mujoco.MjModel, f: Frames, i: int, obj: Key, ref: Key):
        spec, reduce = map(int, m.sensor_intprm[i, :2])
        self._mode = _Reduction(reduce)
        sizes = (1, 3, 3, 1, 3, 3, 3)
        self._fields = tuple(k for k in range(len(sizes)) if spec & (1 << k))
        self._size = sum(sizes[k] for k in self._fields)
        self._dim = int(m.sensor_dim[i])
        if not self._size or spec >> len(sizes) or self._dim % self._size:
            raise NotImplementedError(f"Unsupported contact data layout {spec}")
        self._slots = self._dim // self._size
        self._a, self._b = _filter(m, obj), _filter(m, ref)
        self._site = obj if obj[0] == "SITE" else None
        if self._site:
            f.attach(m, obj)
            self._site_shape = mujoco.mjtGeom(int(m.site_type[obj[1]])).name.removeprefix("mjGEOM_")
            self._site_size = f.tensor(m.site_size[obj[1]])
            if self._site_shape not in {"BOX", "CAPSULE", "CYLINDER", "SPHERE", "ELLIPSOID"}:
                raise NotImplementedError(f"Unrecognized contact site shape {self._site_shape}")
        if self._mode == _Reduction.NET_FORCE:
            self._axes = f.tensor(np.eye(3))

    def _match(self, pair: ContactBatch, s: Observations) -> Tensor:
        if self._site is None:
            return pair.active
        site = s.motion(self._site)
        delta = pair.point - site.pos[:, None]
        local = matvec(site.rot.transpose(1, 2)[:, None], delta)
        size, shape = self._site_size, self._site_shape
        if shape == "BOX":
            inside = (local.abs() <= size).all(-1)
        elif shape == "ELLIPSOID":
            inside = (local / size).square().sum(-1) <= 1
        else:
            radial = local[..., :2].square().sum(-1)
            z = local[..., 2].abs()
            if shape == "CYLINDER":
                inside = (radial <= size[0].square()) & (z <= size[1])
            else:
                if shape == "CAPSULE":
                    z = (z - size[1]).clamp_min(0)
                inside = radial + z.square() <= size[0].square()
        return pair.active & inside

    def _pack(self, *values: Tensor) -> Tensor:
        return torch.cat([values[k] for k in self._fields], -1)

    def _net(
        self, valid: Tensor, count: Tensor, force: Tensor, torque: Tensor, point: Tensor
    ) -> Tensor:
        force = torch.where(valid[..., None], force, 0.0)
        torque = torch.where(valid[..., None], torque, 0.0)
        weight = force.square().sum(-1, keepdim=True).sqrt()
        center = (weight * point).sum(1) / weight.sum(1).clamp_min(1e-15)
        moment = (torque + cross(point - center[:, None], force)).sum(1)
        normal, tangent = self._axes[:2].unbind(0)
        out = self._pack(
            count,
            force.sum(1),
            moment,
            torch.zeros_like(count),
            center,
            normal.expand_as(center),
            tangent.expand_as(center),
        )
        # MuJoCo reports the world basis even when no contact matched.
        return out

    def __call__(self, s: Observations) -> Tensor:
        masks, forces, torques, positions, gaps, normals, axes = [], [], [], [], [], [], []
        for pair in s.contacts:
            i, j = pair.geoms
            if i in self._a and j in self._b:
                sign = 1
            elif j in self._a and i in self._b:
                sign = -1
            else:
                continue
            masks.append(self._match(pair, s))
            positions.append(pair.point)
            if self._mode == _Reduction.NET_FORCE:
                forces.append(sign * pair.force)
                torques.append(sign * pair.torque)
                continue
            n = pair.normal
            u = pair.tangent if hasattr(pair, "tangent") else tangents(n)[0]
            normals.append(sign * n)
            axes.append(sign * u)
            forces.append(_project(pair.force, n, u, sign))
            torques.append(_project(pair.torque, n, u, sign))
            gaps.append(pair.gap)
        if not masks:
            if self._mode != _Reduction.NET_FORCE:
                return s.d.qpos.new_zeros((s.d.nworld, self._dim))
            zeros = s.d.qpos.new_zeros((s.d.nworld, 1, 3))
            masks.append(zeros[..., 0] > 0)
            forces.append(zeros)
            torques.append(zeros)
            positions.append(zeros)
        mask = torch.cat(masks, 1)
        count = mask.to(s.d.qpos.dtype).sum(1, keepdim=True)
        force, torque, point = torch.cat(forces, 1), torch.cat(torques, 1), torch.cat(positions, 1)
        if self._mode == _Reduction.NET_FORCE:
            out = self._net(mask, count, force, torque, point)
            if self._slots == 1:
                return out
            return torch.cat((out, out.new_zeros((s.d.nworld, self._dim - self._size))), 1)
        gap = torch.cat(gaps, 1)
        values = self._pack(
            count.expand_as(gap)[..., None],
            force,
            torque,
            gap[..., None],
            point,
            torch.cat(normals, 1),
            torch.cat(axes, 1),
        )
        # Repeated masked minima preserve first-slot ordering on ties. The
        # number of iterations is static and bounded by the MJCF num field.
        order = torch.arange(gap.shape[1], device=gap.device, dtype=gap.dtype)
        if self._mode == _Reduction.MAX_FORCE:
            score = -force.square().sum(-1)
        elif self._mode == _Reduction.MIN_DISTANCE:
            score = gap
        else:
            score = order
        selected = []
        for _ in range(min(self._slots, gap.shape[1])):
            rank = torch.where(mask, score, torch.inf)
            first = (rank == rank.amin(1, keepdim=True)) & mask
            index = torch.where(first, order, torch.inf).amin(1, keepdim=True)
            take = mask & (order == index)
            selected.append(torch.where(take[..., None], values, 0.0).sum(1))
            mask = mask & ~take
        if self._slots > len(selected):
            selected.append(
                values.new_zeros((s.d.nworld, (self._slots - len(selected)) * self._size))
            )
        return torch.cat(selected, 1)
