"""Batched configuration arithmetic and fixed-horizon control trajectories."""

from __future__ import annotations

import math
from numbers import Real
from typing import NamedTuple

import mujoco
import torch
from torch import Tensor

from .forward import step
from .math3d import cross
from .model import Data, Model, check_layout


class Rollout(NamedTuple):
    """Time-major trajectories, each with shape (steps, worlds, channels)."""

    qpos: Tensor
    qvel: Tensor
    sensordata: Tensor


def _validate(m: Model, value: Tensor, name: str, width: int, rank: int = 2) -> None:
    if not isinstance(value, Tensor):
        raise TypeError(f"{name} must be a device tensor")
    if value.ndim != rank or value.shape[-1] != width or value.shape[-2] < 1:
        raise ValueError(f"{name} must have rank {rank}, at least one world and {width} channels")
    if value.device != m.device or value.dtype != m.dtype:
        raise ValueError(f"{name} must have dtype {m.dtype} and device {m.device}")


def _interval(dt: float) -> float:
    if isinstance(dt, bool) or not isinstance(dt, Real) or not math.isfinite(dt):
        raise ValueError("dt must be a finite real scalar")
    return float(dt)


def integrate_pos(m: Model, qpos: Tensor, qvel: Tensor, dt: float) -> Tensor:
    """Return new configurations after integrating a constant generalized velocity."""
    _validate(m, qpos, "qpos", m.nq)
    _validate(m, qvel, "qvel", m.nv)
    if qpos.shape[0] != qvel.shape[0]:
        raise ValueError("qpos and qvel world counts must match")
    return m.dynamics.integrate(qpos, qvel, _interval(dt))


def _rotation_vector(start: Tensor, end: Tensor) -> Tensor:
    """Principal log of conjugate(start) * end, in the moving body frame."""
    a, b = start[:, 1:], end[:, 1:]
    real = (start * end).sum(-1, keepdim=True)
    imag = start[:, :1] * b - end[:, :1] * a - cross(a, b)
    # Flip the whole quaternion before taking atan2. This avoids subtracting
    # nearly equal angles close to 2π when antipodal encodings are used.
    imag = torch.where(real < 0, -imag, imag)
    length = imag.square().sum(-1, keepdim=True).sqrt()
    angle = 2 * torch.atan2(length, real.abs())
    return imag * (angle / length.clamp_min(1e-30))


def differentiate_pos(m: Model, qpos1: Tensor, qpos2: Tensor, dt: float) -> Tensor:
    """Return the shortest generalized velocity taking qpos1 to qpos2 in dt.

    Quaternion signs are interchangeable except at an exact half-turn,
    where the relative quaternion's axis determines the sign as in MuJoCo.
    Scalar joint coordinates are differenced without angle wrapping.
    """
    _validate(m, qpos1, "qpos1", m.nq)
    _validate(m, qpos2, "qpos2", m.nq)
    if qpos1.shape != qpos2.shape:
        raise ValueError("configuration world counts must match")
    dt = _interval(dt)
    if dt == 0:
        raise ValueError("dt cannot be zero for position differentiation")
    if m.nq == m.nv:
        return (qpos2 - qpos1) / dt
    parts = []
    cursor = 0
    for joint in m.dynamics._joints:
        if joint.kind not in (mujoco.mjtJoint.mjJNT_FREE, mujoco.mjtJoint.mjJNT_BALL):
            continue
        q = joint.q + (3 if joint.kind == mujoco.mjtJoint.mjJNT_FREE else 0)
        if q > cursor:
            parts.append(qpos2[:, cursor:q] - qpos1[:, cursor:q])
        parts.append(_rotation_vector(qpos1[:, q : q + 4], qpos2[:, q : q + 4]))
        cursor = q + 4
    if cursor < m.nq:
        parts.append(qpos2[:, cursor:] - qpos1[:, cursor:])
    return torch.cat(parts, -1) / dt


@torch.no_grad()
def rollout(m: Model, d: Data, controls: Tensor) -> Rollout:
    """Apply controls [T,B,nu], advancing d in place and recording T transitions.

    Row t contains qpos and qvel after the transition and the observations
    produced by that step (before integration). Activations persist in d.act.
    The initial state is not returned. T=0 leaves d unchanged.
    """
    check_layout(m, d)
    _validate(m, controls, "controls", m.nu, rank=3)
    steps, worlds, _ = controls.shape
    if worlds != d.nworld:
        raise ValueError("controls and data world counts must match")
    # Allocate the complete output once. Each time-major view is contiguous,
    # does not alias d, and remains valid after later simulation calls.
    widths = (m.nq, m.nv, m.nsensordata)
    sizes = tuple(steps * worlds * width for width in widths)
    storage = d.qpos.new_empty(sum(sizes))
    result = Rollout(
        *(
            block.reshape(steps, worlds, width)
            for block, width in zip(storage.split(sizes), widths, strict=True)
        )
    )
    for t in range(steps):
        if m.nu:
            d.ctrl.copy_(controls[t])
        step(m, d)
        result.qpos[t].copy_(d.qpos)
        result.qvel[t].copy_(d.qvel)
        if m.nsensordata:
            result.sensordata[t].copy_(d.sensordata)
    return result
