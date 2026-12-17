# Adapted from MuJoCo Warp support.py, Copyright 2025 The Newton Developers.
# SPDX-License-Identifier: Apache-2.0
"""Point Jacobians and generalized force and inertia products."""

from __future__ import annotations

import torch
from torch import Tensor

from .dynamics import Kinematics
from .math3d import cross, matvec
from .model import Data, Model, check_layout


def _compute(m: Model, d: Data) -> Kinematics:
    return m.dynamics.compute(d.qpos, d.qvel, d.mocap_pos, d.mocap_quat)


def _validate(m: Model, x: Tensor, shape: tuple[int, ...], name: str) -> None:
    if x.shape != shape or x.dtype != m.dtype or x.device != m.device:
        raise ValueError(f"{name} must have shape {shape}, dtype {m.dtype} and device {m.device}")


def _select(x: Tensor, body: int | Tensor) -> Tensor:
    """Select one body per world while preserving the spatial dimensions."""
    if isinstance(body, int):
        return x[:, body]
    indices = body.long().reshape((-1, 1) + (1,) * (x.ndim - 2))
    return x.gather(1, indices.expand((-1, 1, *x.shape[2:]))).squeeze(1)


@torch.no_grad()
def jac(
    m: Model, d: Data, jacp: Tensor | None, jacr: Tensor | None, point: Tensor, body: int | Tensor
) -> None:
    """Write optional translational and rotational Jacobians at world points.

    Points have shape (worlds, 3); each output has shape (worlds, 3, nv).
    Body is either a common host integer or one integer device ID per world.
    """
    check_layout(m, d)
    _validate(m, point, (d.nworld, 3), "point")
    if isinstance(body, int):
        if not 0 <= body < m.nbody:
            raise IndexError("body ID outside model")
    elif (
        not isinstance(body, Tensor)
        or body.shape != (d.nworld,)
        or body.device != m.device
        or body.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("body must be an integer or a device vector of body IDs")
    for target, name in ((jacp, "jacp"), (jacr, "jacr")):
        if target is not None:
            _validate(m, target, (d.nworld, 3, m.nv), name)
    if jacp is None and jacr is None:
        return
    kin = _compute(m, d)
    angular = _select(kin.jacr, body)
    if jacp is not None:
        offset = point - _select(kin.xpos, body)
        shift = cross(angular.transpose(1, 2), offset[:, None]).transpose(1, 2)
        jacp.copy_(_select(kin.jacp, body) + shift)
    if jacr is not None:
        jacr.copy_(angular)


@torch.no_grad()
def apply_ft(m: Model, d: Data, ft: Tensor, qfrc: Tensor, flg_add: bool) -> None:
    """Project world forces and torques applied at the bodies' centers of mass."""
    check_layout(m, d)
    _validate(m, ft, (d.nworld, m.nbody, 6), "ft")
    _validate(m, qfrc, (d.nworld, m.nv), "qfrc")
    kin = _compute(m, d)
    force, torque = ft.split(3, -1)
    offset = matvec(kin.xmat, m.body_ipos)
    moment = torque + cross(offset, force)
    projected = matvec(kin.jacp.transpose(-1, -2), force)
    projected = projected + matvec(kin.jacr.transpose(-1, -2), moment)
    total = projected.sum(1)
    if flg_add:
        qfrc.add_(total)
    else:
        qfrc.copy_(total)


def xfrc_accumulate(m: Model, d: Data, qfrc: Tensor) -> None:
    """Add d.xfrc_applied to an existing generalized force buffer."""
    apply_ft(m, d, d.xfrc_applied, qfrc, True)


@torch.no_grad()
def mul_m(
    m: Model, d: Data, res: Tensor, vec: Tensor, skip: Tensor | None = None, M: Tensor | None = None
) -> None:
    """Multiply a batch of dense inertia matrices by generalized vectors."""
    check_layout(m, d)
    _validate(m, res, (d.nworld, m.nv), "res")
    _validate(m, vec, (d.nworld, m.nv), "vec")
    if skip is not None and (
        skip.shape != (d.nworld,) or skip.dtype != torch.bool or skip.device != m.device
    ):
        raise ValueError("skip must be a boolean device vector of length nworld")
    if M is None:
        M = _compute(m, d).mass
    else:
        _validate(m, M, (d.nworld, m.nv, m.nv), "M")
    value = matvec(M, vec)
    res.copy_(value if skip is None else torch.where(skip[:, None], res, value))
