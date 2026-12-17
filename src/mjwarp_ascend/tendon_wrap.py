# Adapted from MuJoCo Warp util_misc.py, Copyright 2025 The Newton Developers.
# SPDX-License-Identifier: Apache-2.0
"""Circular tangent paths in a sphere plane or a cylinder cross section."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import mujoco
import numpy as np
import torch
from torch import Tensor

from .math3d import cross, matmul3, matvec, quat_matrix

if TYPE_CHECKING:
    from .dynamics import Kinematics


def _dot(a: Tensor, b: Tensor) -> Tensor:
    return (a * b).sum(-1, keepdim=True)


def _norm(a: Tensor) -> Tensor:
    return _dot(a, a).sqrt()


def _unit(a: Tensor) -> Tensor:
    return a / _norm(a).clamp_min(1e-15)


def _perp(a: Tensor) -> Tensor:
    return torch.cat((-a[..., 1:], a[..., :1]), -1)


def _det(a: Tensor, b: Tensor) -> Tensor:
    return a[..., :1] * b[..., 1:] - a[..., 1:] * b[..., :1]


def _intersects(a: Tensor, x: Tensor, b: Tensor, y: Tensor) -> Tensor:
    """Check whether the segments leading to two circular tangent points cross."""
    u, v = x - a, y - b
    divisor = _det(u, v)
    valid = divisor.abs() >= 1e-15
    safe = torch.where(valid, divisor, 1.0)
    s, t = _det(b - a, v) / safe, _det(b - a, u) / safe
    return valid & (s >= 0) & (s <= 1) & (t >= 0) & (t <= 1)


def _closest(a: Tensor, b: Tensor) -> Tensor:
    delta = b - a
    fraction = (-_dot(a, delta) / _dot(delta, delta).clamp_min(1e-15)).clamp(0, 1)
    return a + fraction * delta


def _outside(
    a: Tensor, b: Tensor, r: float, side: Tensor | None
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Select a non-crossing trajectory from both oriented tangent solutions."""
    aa, bb = _dot(a, a), _dot(b, b)
    closest = _closest(a, b)
    obstruction = _dot(closest, closest) <= r * r
    if side is not None:
        obstruction = obstruction | (_dot(side, closest) < 0)
    valid = obstruction & (aa >= r * r) & (bb >= r * r) & (_dot(b - a, b - a) >= 1e-15)
    xa = a * (r * r) / aa.clamp_min(1e-15)
    xb = b * (r * r) / bb.clamp_min(1e-15)
    da = _perp(a) * (r * (aa - r * r).clamp_min(0).sqrt() / aa.clamp_min(1e-15))
    db = _perp(b) * (r * (bb - r * r).clamp_min(0).sqrt() / bb.clamp_min(1e-15))

    def quality(x: Tensor, y: Tensor) -> tuple[Tensor, Tensor]:
        reject = _intersects(a, x, b, y)
        score = -_dot(x - y, x - y) if side is None else _dot(_unit(x + y), side)
        return torch.where(reject, -10000.0, score), reject

    first, reject0 = quality(xa - da, xb + db)
    second, reject1 = quality(xa + da, xb - db)
    clockwise = first > second
    x = torch.where(clockwise, xa - da, xa + da)
    y = torch.where(clockwise, xb + db, xb - db)
    valid = valid & ~torch.where(clockwise, reject0, reject1)
    sine = _det(x, y)
    angle = torch.atan2(sine.abs(), _dot(x, y))
    long_way = torch.where(clockwise, sine > 0, sine < 0)
    return valid, r * torch.where(long_way, 2 * math.pi - angle, angle), x, y


def _inside(a: Tensor, b: Tensor, r: float) -> tuple[Tensor, Tensor]:
    """Solve the inside sidesite path with fixed-count safeguarded Newton steps."""
    la, lb = _norm(a), _norm(b)
    valid = (la > r) & (lb > r) & (_norm(_closest(a, b)) > r)
    cosine = (_dot(a, b) / (la * lb).clamp_min(1e-15)).clamp(-1, 1)
    angle = cosine.acos()
    aa, bb = (r / la.clamp_min(1e-15)).clamp_max(1), (r / lb.clamp_min(1e-15)).clamp_max(1)
    z = torch.full_like(la, 1 - 1e-7)
    fallback = cosine.abs() >= 1 - 1e-15
    for _ in range(20):
        f = (aa * z).asin() + (bb * z).asin() - 2 * z.asin() + angle
        df = aa / (1 - (aa * z).square()).clamp_min(1e-30).sqrt()
        df = df + bb / (1 - (bb * z).square()).clamp_min(1e-30).sqrt()
        df = df - 2 / (1 - z.square()).clamp_min(1e-30).sqrt()
        update = f.abs() > 1e-6
        fallback = fallback | (update & ((f > 0) | (df >= -1e-15)))
        z = torch.where(update, (z - f / df.clamp_max(-1e-15)).clamp(0, 1), z)
    first = _det(a, b) > 0
    vec = _unit(torch.where(first, a, b))
    theta = z.asin() - (torch.where(first, aa, bb) * z).asin()
    point = theta.cos() * vec + theta.sin() * _perp(vec)
    return valid, r * torch.where(fallback, _unit(a + b), point)


def _sphere_plane(a: Tensor, b: Tensor) -> Tensor:
    """The radial plane contains both endpoints and the sphere center."""
    x = _unit(a)
    normal = cross(a, b)
    # Parallel endpoint vectors use MuJoCo's deterministic fallback plane.
    vx, vy, vz = x.abs().unbind(-1)
    choose_y = (vy > vx) & (vy > vz)
    choose_z = (vz > vx) & (vz > vy)
    other = torch.stack((choose_y | choose_z, ~choose_y, ~choose_z), -1).to(x.dtype)
    normal = torch.where(_norm(normal) < 1e-15, cross(x, other), normal)
    return torch.stack((x, _unit(cross(_unit(normal), x))), -2)


class Obstacle:
    """One moving, circular wrapping surface with an optional side site."""

    def __init__(self, m: mujoco.MjModel, i: int, device: torch.device, dtype: torch.dtype):
        def tensor(x: np.ndarray) -> Tensor:
            return torch.tensor(x, device=device, dtype=dtype)

        geom = int(m.wrap_objid[i])
        self.body = int(m.geom_bodyid[geom])
        self._offset = tensor(m.geom_pos[geom])
        self._rot = quat_matrix(tensor(m.geom_quat[geom]))
        self._radius = float(m.geom_size[geom, 0])
        self._sphere = m.wrap_type[i] == mujoco.mjtWrap.mjWRAP_SPHERE
        self._basis = tensor(np.eye(3)[:2])
        side = int(round(m.wrap_prm[i]))
        self._side = int(m.site_bodyid[side]) if side >= 0 else -1
        self._can_inside = False
        if side >= 0:
            self._side_local = tensor(m.site_pos[side])
            distance = np.linalg.norm(m.site_pos[side] - m.geom_pos[geom])
            self._can_inside = self._side != self.body or distance < self._radius

    def wrap(self, k: Kinematics, a: Tensor, b: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        base = k.xmat[:, self.body]
        center = k.xpos[:, self.body] + matvec(base, self._offset)
        rot = matmul3(base, self._rot)
        inv = rot.transpose(-1, -2)
        p, q = matvec(inv, a - center), matvec(inv, b - center)
        plane = _sphere_plane(p, q) if self._sphere else self._basis
        u, v = matvec(plane, p), matvec(plane, q)
        r = self._radius
        side = None
        if self._side >= 0:
            w = k.xpos[:, self._side] + matvec(k.xmat[:, self._side], self._side_local)
            side = r * _unit(matvec(plane, matvec(inv, w - center)))
        active, arc, x, y = _outside(u, v, r, side)
        if self._can_inside:
            interior = _norm(w - center) < r
            valid, point = _inside(u, v, r)
            active = torch.where(interior, valid, active)
            x, y = torch.where(interior, point, x), torch.where(interior, point, y)
            arc = torch.where(interior, 0.0, arc)
        if self._sphere:
            x, y = matvec(plane.transpose(-1, -2), x), matvec(plane.transpose(-1, -2), y)
        else:
            # Unroll the cylinder, then interpolate height by path length.
            start = _norm(x - u)
            slope = (q[:, 2:] - p[:, 2:]) / (start + arc + _norm(y - v)).clamp_min(1e-15)
            x = torch.cat((x, p[:, 2:] + slope * start), -1)
            y = torch.cat((y, p[:, 2:] + slope * (start + arc)), -1)
            arc = arc * (1 + slope.square()).sqrt()
        return active, arc, center + matvec(rot, x), center + matvec(rot, y)
