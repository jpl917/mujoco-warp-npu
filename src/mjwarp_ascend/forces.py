# Adapted from MuJoCo Warp passive.py and forward.py, Copyright 2025 The Newton Developers.
# SPDX-License-Identifier: Apache-2.0
"""Batched passive, actuator and tendon forces with analytic velocity derivatives."""

from __future__ import annotations

import mujoco
import numpy as np
import torch
from torch import Tensor

from .activation import Activation, Bounds, MuscleCurve
from .dynamics import Kinematics
from .fluid import InertiaBoxFluid
from .math3d import cross, matvec
from .transmission import Transmission, tendon_moment


def _disabled(model: mujoco.MjModel, flag: str) -> bool:
    """Handle versions with separate SPRING and DAMPER flags or a single PASSIVE flag."""
    bit = getattr(mujoco.mjtDisableBit, f"mjDSBL_{flag}", 0)
    return bool(model.opt.disableflags & int(bit))


def _validate(model: mujoco.MjModel) -> None:
    if model.nflex:
        raise NotImplementedError("Flex forces are unsupported")
    if np.any(model.actuator_plugin >= 0):
        raise NotImplementedError("Actuator plugins are unsupported")
    if np.any(getattr(model, "actuator_delay", 0)):
        raise NotImplementedError("Actuator delay is unsupported")
    if (
        np.any(model.actuator_dyntype == mujoco.mjtDyn.mjDYN_USER)
        or np.any(model.actuator_gaintype == mujoco.mjtGain.mjGAIN_USER)
        or np.any(model.actuator_biastype == mujoco.mjtBias.mjBIAS_USER)
    ):
        raise NotImplementedError("User actuator callbacks are unsupported")


class _Actuators:
    """Compile stateless and dynamic transmissions, drive curves and force caps."""

    def __init__(
        self, m: mujoco.MjModel, tr: Transmission, device: torch.device, dtype: torch.dtype
    ):
        def tensor(x: np.ndarray) -> Tensor:
            return torch.tensor(x, device=device, dtype=dtype)

        self.tr = tr
        gain = m.actuator_gainprm[:, :3].copy()
        bias = m.actuator_biasprm[:, :3].copy()
        gain[m.actuator_gaintype == mujoco.mjtGain.mjGAIN_FIXED, 1:] = 0
        # Muscle bias parameters include peak force in slot 2. Only affine
        # actuators interpret this slot as a velocity coefficient.
        bias[m.actuator_biastype != mujoco.mjtBias.mjBIAS_AFFINE] = 0
        disabled = np.array(
            [
                0 <= group < 31 and bool(m.opt.disableactuator & (1 << int(group)))
                for group in m.actuator_group
            ],
            dtype=bool,
        )
        gain[disabled] = bias[disabled] = 0
        self.activation = Activation(m, disabled, device, dtype) if m.na else None
        self._gain = tensor(gain.T.copy()).unbind()
        self._bias = tensor(bias.T.copy()).unbind()
        mg = (m.actuator_gaintype == mujoco.mjtGain.mjGAIN_MUSCLE) & ~disabled
        mb = (m.actuator_biastype == mujoco.mjtBias.mjBIAS_MUSCLE) & ~disabled
        self._muscle_gain = (
            MuscleCurve(m, m.actuator_gainprm, mg, device, dtype) if np.any(mg) else None
        )
        self._muscle_bias = (
            MuscleCurve(m, m.actuator_biasprm, mb, device, dtype) if np.any(mb) else None
        )
        self._servo = bool(np.any(gain[:, 1:]) or np.any(bias) or np.any(mg) or np.any(mb))
        ctrl_limited = m.actuator_ctrllimited.astype(bool)
        if _disabled(m, "CLAMPCTRL"):
            ctrl_limited.fill(False)
        self._ctrl = Bounds(ctrl_limited, m.actuator_ctrlrange, device, dtype)
        self._force = Bounds(m.actuator_forcelimited, m.actuator_forcerange, device, dtype)
        self._tendon = Bounds(m.tendon_actfrclimited, m.tendon_actfrcrange, device, dtype)
        if self._tendon.active:
            self._groups = tensor(tr.tendon_drives)
        self.joint = Bounds(
            m.jnt_actfrclimited[m.dof_jntid], m.jnt_actfrcrange[m.dof_jntid], device, dtype
        )

    def evaluate(
        self,
        qpos: Tensor,
        qvel: Tensor,
        ctrl: Tensor,
        act: Tensor,
        kin: Kinematics | None,
        *,
        derivative: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return local force or its velocity slope, moment matrix and activation rate."""
        drive = self._ctrl.apply(ctrl)
        rate = act
        if self.activation is not None:
            drive, rate = self.activation.evaluate(drive, act)
        length, moment = self.tr.actuators(qpos, kin, need_length=self._servo)
        gain, kp, kv = self._gain
        bias, bp, bv = self._bias
        if self._servo:
            velocity = matvec(moment, qvel)
            gain = gain + kp * length + kv * velocity
            bias = bias + bp * length + bv * velocity
            if self._muscle_gain:
                curve = self._muscle_gain
                value, slope = curve.gain(length, velocity)
                gain = torch.where(curve.selected, value, gain)
                kv = torch.where(curve.selected, slope, kv)
            if self._muscle_bias:
                curve = self._muscle_bias
                bias = torch.where(curve.selected, curve.bias(length), bias)
        force = gain * drive + bias

        # Tendon caps scale all contributing actuator forces proportionally.
        # MuJoCo applies them before individual actuator force limits.
        if self._tendon.active:
            total = matvec(self._groups, force)
            excess = self._tendon.apply(total) - total
            scale = torch.where(total != 0, excess / torch.where(total != 0, total, 1.0), 0.0)
            force = force * (1 + matvec(self._groups.T, scale))
        force = self._force.apply(force)
        if derivative:
            u = self.activation.derivative_input(ctrl, drive) if self.activation else ctrl
            slope = kv * u + bv
            if self._force.active:
                inside = (force > self._force.lower) & (force < self._force.upper)
                slope = torch.where(inside, slope, 0.0)
            return slope, moment, rate
        return force, moment, rate


class Forces:
    """Compile passive, transmission and activation parameters for many worlds.

    The Euler integrator uses only physical joint damping in its implicit
    correction. Implicit integrators additionally use velocity_derivative().
    """

    def __init__(self, m: mujoco.MjModel, device: torch.device, dtype: torch.dtype) -> None:
        _validate(m)
        self.tr = Transmission(m, device, dtype)

        def tensor(value: np.ndarray) -> Tensor:
            return torch.tensor(value, device=device, dtype=dtype)

        damp = not (_disabled(m, "PASSIVE") or _disabled(m, "DAMPER"))
        spring = not (_disabled(m, "PASSIVE") or _disabled(m, "SPRING"))
        damping = m.dof_damping * damp
        stiffness = m.jnt_stiffness[m.dof_jntid] * spring
        self.damping = tensor(damping)
        self._spring = bool(np.any(stiffness))
        if self._spring:
            self._stiffness = tensor(stiffness)
        derivative = -np.diag(damping)
        if self.tr.has_tendons:
            self._lower, self._upper = tensor(m.tendon_lengthspring.T.copy()).unbind()
            self._kt = tensor(m.tendon_stiffness * spring)
            self._bt = tensor(m.tendon_damping * damp)
            if not self.tr.has_spatial:
                jac = tendon_moment(m)
                derivative -= jac.T @ ((m.tendon_damping * damp)[:, None] * jac)
        self._passive_derivative = tensor(derivative)
        self._fluid = (
            InertiaBoxFluid(m, device, dtype)
            if (m.opt.density > 0 or m.opt.viscosity > 0) and (spring or damp)
            else None
        )
        self._gravcomp = bool(
            np.any(m.body_gravcomp) and not _disabled(m, "GRAVITY") and (spring or damp)
        )
        if self._gravcomp:
            self._offset = tensor(m.body_ipos)
            self._lift = tensor(-(m.body_mass * m.body_gravcomp)[:, None] * m.opt.gravity)
            self._act_gravity = tensor(m.jnt_actgravcomp[m.dof_jntid])
        self._actuators = (
            _Actuators(m, self.tr, device, dtype)
            if m.nu and not _disabled(m, "ACTUATION")
            else None
        )
        self._na = m.na

    def _extension(self, length: Tensor) -> Tensor:
        return length - torch.minimum(torch.maximum(length, self._lower), self._upper)

    def potential(self, qpos: Tensor, kin: Kinematics | None = None) -> Tensor:
        """Elastic energy including tendon slack intervals, one value per world."""
        energy = qpos.new_zeros((qpos.shape[0],))
        if self._spring:
            energy = (self._stiffness * self.tr.coordinates(qpos, spring=True).square()).sum(-1)
        if self.tr.has_tendons:
            length, _ = self.tr.tendon_kinematics(qpos, kin)
            energy = energy + (self._kt * self._extension(length).square()).sum(-1)
        return 0.5 * energy

    def measure(
        self, qpos: Tensor, qvel: Tensor, kin: Kinematics | None = None
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return lengths and velocities for the actuators, followed by the tendons."""
        length, moment = self.tr.actuators(qpos, kin)
        ten_length, jac = self.tr.tendon_kinematics(qpos, kin)
        return (
            length,
            matvec(moment, qvel),
            ten_length,
            matvec(jac, qvel),
        )

    def evaluate(
        self, qpos: Tensor, qvel: Tensor, ctrl: Tensor, act: Tensor, kin: Kinematics | None
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return passive, joint actuation, local actuator force and activation rate."""
        passive = -self.damping * qvel
        if self._fluid is not None:
            passive = passive + self._fluid.evaluate(kin, qvel)
        if self._spring:
            passive = passive - self._stiffness * self.tr.coordinates(qpos, spring=True)
        if self.tr.has_tendons:
            length, jac = self.tr.tendon_kinematics(qpos, kin)
            force = -self._kt * self._extension(length) - self._bt * matvec(jac, qvel)
            passive = passive + matvec(jac.transpose(-1, -2), force)
        extra = None
        if self._gravcomp:
            if kin is None:
                raise ValueError("Gravity compensation requires kinematics in evaluate()")
            offset = matvec(kin.xmat, self._offset)
            lift = matvec(kin.jacp.transpose(-1, -2), self._lift)
            torque = matvec(kin.jacr.transpose(-1, -2), cross(offset, self._lift))
            gravity = (lift + torque).sum(dim=1)
            extra = gravity * self._act_gravity
            passive = passive + gravity - extra
        if self._actuators is None:
            return passive, torch.zeros_like(qvel), torch.zeros_like(ctrl), torch.zeros_like(act)
        local, moment, rate = self._actuators.evaluate(qpos, qvel, ctrl, act, kin)
        transmitted = matvec(moment.transpose(-1, -2), local)
        if extra is not None:
            transmitted = transmitted + extra
        return passive, self._actuators.joint.apply(transmitted), local, rate

    def advance(self, act: Tensor, act_dot: Tensor, dt: float) -> Tensor:
        """Advance and clamp actuator states without modifying the input."""
        if self._actuators is None or self._actuators.activation is None:
            return act
        return self._actuators.activation.advance(act, act_dot, dt)

    def velocity_derivative(
        self, qpos: Tensor, qvel: Tensor, ctrl: Tensor, act: Tensor, kin: Kinematics | None = None
    ) -> Tensor:
        """Return d(passive + actuation)/d(qvel) following MuJoCo's implicit solve."""
        result = self._passive_derivative.expand(qpos.shape[0], -1, -1)
        if self.tr.has_spatial:
            _, jac = self.tr.tendon_kinematics(qpos, kin)
            result = result - torch.bmm(jac.transpose(1, 2), self._bt[:, None] * jac)
        if self._fluid is not None:
            result = result + self._fluid.evaluate(kin, qvel, derivative=True)
        if self._actuators is not None:
            slope, moment, _ = self._actuators.evaluate(qpos, qvel, ctrl, act, kin, derivative=True)
            jac = moment.expand(qpos.shape[0], -1, -1)
            result = result + torch.bmm(jac.transpose(1, 2), slope.unsqueeze(-1) * jac)
        return result

    def compute(self, qpos: Tensor, qvel: Tensor, ctrl: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Compatibility entry point for stateless models without gravity compensation."""
        if self._na:
            raise ValueError("Stateful models require act in evaluate()")
        return self.evaluate(qpos, qvel, ctrl, ctrl[:, :0], None)[:3]
