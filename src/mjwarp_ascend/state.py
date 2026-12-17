# Adapted from MuJoCo Warp support.py, Copyright 2025 The Newton Developers.
# SPDX-License-Identifier: Apache-2.0
"""Pack or restore selected state fields in MuJoCo's mjtState bit order."""

from __future__ import annotations

import operator
from enum import IntFlag

import mujoco
import torch
from torch import Tensor

from .model import Data, Model, check_layout


class State(IntFlag):
    """State signatures accepted interchangeably with mujoco.mjtState."""

    TIME = int(mujoco.mjtState.mjSTATE_TIME)
    QPOS = int(mujoco.mjtState.mjSTATE_QPOS)
    QVEL = int(mujoco.mjtState.mjSTATE_QVEL)
    ACT = int(mujoco.mjtState.mjSTATE_ACT)
    WARMSTART = int(mujoco.mjtState.mjSTATE_WARMSTART)
    CTRL = int(mujoco.mjtState.mjSTATE_CTRL)
    QFRC_APPLIED = int(mujoco.mjtState.mjSTATE_QFRC_APPLIED)
    XFRC_APPLIED = int(mujoco.mjtState.mjSTATE_XFRC_APPLIED)
    EQ_ACTIVE = int(mujoco.mjtState.mjSTATE_EQ_ACTIVE)
    MOCAP_POS = int(mujoco.mjtState.mjSTATE_MOCAP_POS)
    MOCAP_QUAT = int(mujoco.mjtState.mjSTATE_MOCAP_QUAT)
    USERDATA = int(mujoco.mjtState.mjSTATE_USERDATA)
    PLUGIN = int(mujoco.mjtState.mjSTATE_PLUGIN)
    PHYSICS = int(mujoco.mjtState.mjSTATE_PHYSICS)
    FULLPHYSICS = int(mujoco.mjtState.mjSTATE_FULLPHYSICS)
    USER = int(mujoco.mjtState.mjSTATE_USER)
    INTEGRATION = int(mujoco.mjtState.mjSTATE_INTEGRATION)


def _layout(m: Model, sig: int) -> list[tuple[str, int]]:
    if isinstance(sig, bool | Tensor):
        raise TypeError("signature must be a host integer bitmask")
    mask = operator.index(sig)
    if mask < 0 or mask & ~int(State.INTEGRATION):
        raise ValueError(f"invalid state signature {mask}")
    # Models are compiled without plugin state or history buffers. Their
    # signature bits consume zero columns even in a full integration snapshot.
    widths = {
        State.TIME: ("time", 1),
        State.QPOS: ("qpos", m.nq),
        State.QVEL: ("qvel", m.nv),
        State.ACT: ("act", m.na),
        State.WARMSTART: ("qacc_warmstart", m.nv),
        State.CTRL: ("ctrl", m.nu),
        State.QFRC_APPLIED: ("qfrc_applied", m.nv),
        State.XFRC_APPLIED: ("xfrc_applied", 6 * m.nbody),
        State.EQ_ACTIVE: ("eq_active", m.neq),
        State.MOCAP_POS: ("mocap_pos", 3 * m.nmocap),
        State.MOCAP_QUAT: ("mocap_quat", 4 * m.nmocap),
        State.USERDATA: ("userdata", m.nuserdata),
    }
    return [widths[flag] for flag in sorted(widths) if flag & mask and widths[flag][1]]


def state_size(m: Model, sig: int = State.INTEGRATION) -> int:
    """Return the number of scalar entries in one world's packed state."""
    return sum(width for _, width in _layout(m, sig))


def _buffers(
    m: Model, d: Data, state: Tensor | None, sig: int, active: Tensor | None
) -> tuple[Tensor, list[Tensor]]:
    check_layout(m, d)
    if active is not None and (
        active.shape != (d.nworld,) or active.dtype != torch.bool or active.device != m.device
    ):
        raise ValueError("active must be a boolean device vector of length nworld")
    layout = _layout(m, sig)
    shape = (d.nworld, sum(width for _, width in layout))
    if state is None:
        state = d.qpos.new_zeros(shape)
    if state.shape != shape or state.dtype != m.dtype or state.device != m.device:
        raise ValueError(
            f"expected state with shape {shape}, dtype {m.dtype} and device {m.device}"
        )
    fields = []
    for name, width in layout:
        field = getattr(d, name)
        dtype = torch.bool if name == "eq_active" else m.dtype
        if (
            field.device != m.device
            or field.dtype != dtype
            or field.shape[0] != d.nworld
            or field.numel() != d.nworld * width
        ):
            raise ValueError(f"invalid state field {name}")
        fields.append(field)
    return state, fields


@torch.no_grad()
def get_state(
    m: Model,
    d: Data,
    state: Tensor | None = None,
    sig: int = State.INTEGRATION,
    active: Tensor | None = None,
) -> Tensor:
    """Pack into an existing output or return a new zero-initialized buffer.

    Inactive rows are preserved in an existing buffer. All casts and copies
    remain on the device, including the boolean equality switch conversion.
    """
    state, fields = _buffers(m, d, state, sig, active)
    if fields:
        packed = torch.cat([f.reshape(d.nworld, -1).to(m.dtype) for f in fields], -1)
        state.copy_(packed if active is None else torch.where(active[:, None], packed, state))
    return state


@torch.no_grad()
def set_state(
    m: Model, d: Data, state: Tensor, sig: int = State.INTEGRATION, active: Tensor | None = None
) -> None:
    """Restore selected rows and fields. Call forward to recompute derived values."""
    if state is None:
        raise TypeError("state must be a packed device tensor")
    state, fields = _buffers(m, d, state, sig, active)
    start = 0
    for dst in fields:
        end = start + dst.numel() // d.nworld
        value = state[:, start:end].reshape_as(dst).to(dst.dtype)
        if active is not None:
            mask = active.reshape((d.nworld,) + (1,) * (dst.ndim - 1))
            value = torch.where(mask, value, dst)
        dst.copy_(value)
        start = end
