"""Batched joint forces following MJWarp's passive and forward actuation stages.

All joint addressing, limit masks and transmission coefficients are compiled on
the host once. Evaluation uses only device tensors with a leading world axis.
"""

from __future__ import annotations

import mujoco
import numpy as np
import torch
from torch import Tensor


def _disabled(model: mujoco.MjModel, flag: str) -> bool:
    """Handle versions with separate SPRING and DAMPER flags or a single PASSIVE flag."""
    bit = getattr(mujoco.mjtDisableBit, f"mjDSBL_{flag}", 0)
    return bool(model.opt.disableflags & int(bit))


def _validate(model: mujoco.MjModel) -> None:
    if model.ntendon or model.nflex:
        raise NotImplementedError("Tendon and flex forces are unsupported")
    if model.opt.density or model.opt.viscosity:
        raise NotImplementedError("Fluid forces are unsupported")
    if np.any(model.body_gravcomp):
        raise NotImplementedError("Body gravity compensation is unsupported")

    scalar = np.isin(model.jnt_type, [mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE])
    if np.any(model.jnt_stiffness[~scalar]):
        raise NotImplementedError("Ball and free joint springs are unsupported")
    if np.any(model.actuator_plugin >= 0):
        raise NotImplementedError("Actuator plugins are unsupported")
    if np.any(model.actuator_dyntype != mujoco.mjtDyn.mjDYN_NONE):
        raise NotImplementedError("Stateful actuators are unsupported")
    if np.any(getattr(model, "actuator_delay", 0)):
        raise NotImplementedError("Actuator delay is unsupported")

    trn = mujoco.mjtTrn
    if not np.all(np.isin(model.actuator_trntype, [trn.mjTRN_JOINT, trn.mjTRN_JOINTINPARENT])):
        raise NotImplementedError("Only joint transmissions are supported")
    if not np.all(scalar[model.actuator_trnid[:, 0]]):
        raise NotImplementedError("Actuators must target hinge or slide joints")
    gain = mujoco.mjtGain
    bias = mujoco.mjtBias
    if not np.all(np.isin(model.actuator_gaintype, [gain.mjGAIN_FIXED, gain.mjGAIN_AFFINE])):
        raise NotImplementedError("Only fixed and affine actuator gains are supported")
    if not np.all(np.isin(model.actuator_biastype, [bias.mjBIAS_NONE, bias.mjBIAS_AFFINE])):
        raise NotImplementedError("Only zero and affine actuator biases are supported")


class _Bounds:
    """Compile mixed limited/unlimited coordinates into broadcastable intervals."""

    def __init__(
        self,
        limited: np.ndarray,
        ranges: np.ndarray,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        self._active = bool(np.any(limited))
        if self._active:
            lower = np.where(limited, ranges[:, 0], -np.inf)
            upper = np.where(limited, ranges[:, 1], np.inf)
            self._lower = torch.tensor(lower, device=device, dtype=dtype)
            self._upper = torch.tensor(upper, device=device, dtype=dtype)

    def apply(self, value: Tensor) -> Tensor:
        if not self._active:
            return value
        return torch.minimum(torch.maximum(value, self._lower), self._upper)


class _Actuators:
    """Stateless joint motors, servos and general affine actuators."""

    def __init__(self, m: mujoco.MjModel, device: torch.device, dtype: torch.dtype) -> None:
        joints = m.actuator_trnid[:, 0]
        dofs = m.jnt_dofadr[joints]
        self._qpos = torch.tensor(m.jnt_qposadr[joints], device=device, dtype=torch.long)
        self._qvel = torch.tensor(dofs, device=device, dtype=torch.long)
        self._gear = torch.tensor(m.actuator_gear[:, 0], device=device, dtype=dtype)

        # Multiple drives can target a single DOF. A dense reduction avoids
        # non-deterministic scatter-add and low-precision matrix products.
        moment = np.zeros((m.nu, m.nv))
        moment[np.arange(m.nu), dofs] = m.actuator_gear[:, 0]
        self._moment = torch.tensor(moment, device=device, dtype=dtype)

        gain = m.actuator_gainprm[:, :3].copy()
        bias = m.actuator_biasprm[:, :3].copy()
        gain[m.actuator_gaintype == mujoco.mjtGain.mjGAIN_FIXED, 1:] = 0
        bias[m.actuator_biastype == mujoco.mjtBias.mjBIAS_NONE] = 0
        for i, group in enumerate(m.actuator_group):
            if 0 <= group < 31 and m.opt.disableactuator & (1 << int(group)):
                gain[i] = bias[i] = 0

        self._gain = torch.tensor(gain.T.copy(), device=device, dtype=dtype).unbind()
        self._bias = torch.tensor(bias.T.copy(), device=device, dtype=dtype).unbind()
        self._use_gain_terms = bool(np.any(gain[:, 1:]))
        self._use_bias = bool(np.any(bias))
        ctrl_limited = m.actuator_ctrllimited.astype(bool)
        if _disabled(m, "CLAMPCTRL"):
            ctrl_limited.fill(False)
        self._ctrl = _Bounds(ctrl_limited, m.actuator_ctrlrange, device, dtype)
        self._force = _Bounds(m.actuator_forcelimited, m.actuator_forcerange, device, dtype)
        self._joint = _Bounds(
            m.jnt_actfrclimited[m.dof_jntid], m.jnt_actfrcrange[m.dof_jntid], device, dtype
        )

    def compute(self, qpos: Tensor, qvel: Tensor, ctrl: Tensor) -> tuple[Tensor, Tensor]:
        """Clamp controls, evaluate in transmission space, then clamp joint totals."""
        control = self._ctrl.apply(ctrl)
        gain, kp, kv = self._gain
        if not self._use_gain_terms and not self._use_bias:
            force = gain * control
        else:
            length = self._gear * qpos.index_select(1, self._qpos)
            velocity = self._gear * qvel.index_select(1, self._qvel)
            if self._use_gain_terms:
                gain = gain + kp * length + kv * velocity
            force = gain * control
            if self._use_bias:
                offset, bp, bv = self._bias
                force = force + (offset + bp * length + bv * velocity)
        force = self._force.apply(force)
        total = (force.unsqueeze(-1) * self._moment).sum(dim=1)
        return self._joint.apply(total), force


class Forces:
    """Compile the passive and actuator parameters of one model for many worlds.

    The public damping vector is the physical joint damping used by the Euler
    integrator. Actuator velocity feedback does not contribute to that vector.
    """

    def __init__(self, m: mujoco.MjModel, device: torch.device, dtype: torch.dtype) -> None:
        _validate(m)
        damping = m.dof_damping.copy()
        stiffness = m.jnt_stiffness[m.dof_jntid]
        if _disabled(m, "PASSIVE") or _disabled(m, "DAMPER"):
            damping.fill(0)
        if _disabled(m, "PASSIVE") or _disabled(m, "SPRING"):
            stiffness.fill(0)
        self.damping = torch.tensor(damping, device=device, dtype=dtype)
        self._spring = bool(np.any(stiffness))
        if self._spring:
            # Quaternion DOFs have zero stiffness. Their placeholder position
            # indices keep the calculation dense even when nq differs from nv.
            indices = m.jnt_qposadr[m.dof_jntid]
            self._indices = torch.tensor(indices, device=device, dtype=torch.long)
            self._reference = torch.tensor(m.qpos_spring[indices], device=device, dtype=dtype)
            self._stiffness = torch.tensor(stiffness, device=device, dtype=dtype)
        self._actuators = (
            _Actuators(m, device, dtype) if m.nu and not _disabled(m, "ACTUATION") else None
        )

    def compute(self, qpos: Tensor, qvel: Tensor, ctrl: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Return passive [B,nv], transmitted [B,nv] and local [B,nu] forces."""
        passive = -self.damping * qvel
        if self._spring:
            displacement = qpos.index_select(1, self._indices) - self._reference
            passive = passive - self._stiffness * displacement
        if self._actuators is None:
            return passive, torch.zeros_like(qvel), torch.zeros_like(ctrl)
        transmitted, local = self._actuators.compute(qpos, qvel, ctrl)
        return passive, transmitted, local
