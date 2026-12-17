"""Explicit host/device transfer boundaries for MuJoCo state."""

from __future__ import annotations

import mujoco
import torch

from .model import Data, Model, make_data

_INPUTS = (
    "userdata",
    "qacc_warmstart",
    "qpos",
    "qvel",
    "ctrl",
    "act",
    "mocap_pos",
    "mocap_quat",
    "eq_active",
    "qfrc_applied",
    "xfrc_applied",
)
_OUTPUTS = (
    "qacc",
    "qfrc_inverse",
    "act_dot",
    "energy",
    "sensordata",
    "qacc_smooth",
    "qfrc_bias",
    "qfrc_actuator",
    "qfrc_passive",
    "qfrc_constraint",
    "qfrc_smooth",
    "actuator_length",
    "actuator_velocity",
    "ten_length",
    "ten_velocity",
    "xipos",
    "site_xpos",
    "site_xmat",
    "geom_xpos",
    "geom_xmat",
    "actuator_force",
    "xpos",
    "xmat",
)


@torch.no_grad()
def put_data(
    mjm: Model | mujoco.MjModel,
    mjd: mujoco.MjData,
    nworld: int = 1,
    *,
    device: str | torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> Data:
    """Broadcast host inputs and time into new worlds. Use forward to refresh outputs."""
    data = make_data(mjm, nworld, device=device, dtype=dtype)
    for field in _INPUTS:
        dst, src = getattr(data, field), getattr(mjd, field)
        if dst.shape[1:] != src.shape:
            raise ValueError(f"host shape mismatch for {field}")
        if dst.numel():
            dst.copy_(torch.as_tensor(src, device=dst.device, dtype=dst.dtype))
    data.time.fill_(mjd.time)
    return data


def get_data_into(result: mujoco.MjData, mjm: mujoco.MjModel, d: Data, world_id: int = 0) -> None:
    """Copy one world's supported fields to a host MjData, synchronizing the device.

    This does not transfer solver internals, contacts, per-world material
    overrides or caches. Refresh those separately on the host if required.
    """
    if not 0 <= world_id < d.nworld:
        raise IndexError("world_id outside batch")
    if result.model is not mjm:
        raise ValueError("result must have been allocated from mjm")
    for field in _INPUTS + _OUTPUTS:
        shape = getattr(d, field).shape[1:]
        dst = getattr(result, field)
        if field.endswith("xmat"):
            shape = (shape[0], 9)
        if shape != dst.shape:
            raise ValueError(f"host shape mismatch for {field}")
    result.time = d.time[world_id].item()
    for field in _INPUTS + _OUTPUTS:
        dst = getattr(result, field)
        dst[:] = getattr(d, field)[world_id].detach().cpu().numpy().reshape(dst.shape)
