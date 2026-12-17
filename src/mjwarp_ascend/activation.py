# Adapted from MuJoCo Warp forward.py and util_misc.py, Copyright 2025 The Newton Developers.
# SPDX-License-Identifier: Apache-2.0
"""Actuator activation dynamics and normalized muscle force curves."""

from __future__ import annotations

import mujoco
import numpy as np
import torch
from torch import Tensor


class Bounds:
    """Compile mixed limited/unlimited coordinates into broadcastable intervals."""

    def __init__(
        self, limited: np.ndarray, ranges: np.ndarray, device: torch.device, dtype: torch.dtype
    ) -> None:
        self.active = bool(np.any(limited))
        if self.active:
            lower = np.where(limited, ranges[:, 0], -np.inf)
            upper = np.where(limited, ranges[:, 1], np.inf)
            self.lower = torch.tensor(lower, device=device, dtype=dtype)
            self.upper = torch.tensor(upper, device=device, dtype=dtype)

    def apply(self, value: Tensor) -> Tensor:
        if not self.active:
            return value
        return torch.minimum(torch.maximum(value, self.lower), self.upper)


class Activation:
    """One scalar state per dynamic actuator, indexed by actuator_actadr."""

    def __init__(
        self, m: mujoco.MjModel, disabled: np.ndarray, device: torch.device, dtype: torch.dtype
    ):
        def tensor(x: np.ndarray, kind: torch.dtype = dtype) -> Tensor:
            return torch.tensor(x, device=device, dtype=kind)

        index = np.flatnonzero(m.actuator_actadr >= 0)
        if len(index) != m.na:
            raise NotImplementedError("Only scalar activation states are supported")
        index = index[np.argsort(m.actuator_actadr[index])]
        self._dt = m.opt.timestep
        self._drive = tensor(index, torch.long)
        self._state = tensor(m.actuator_actadr.clip(min=0), torch.long)
        self._dynamic = tensor(m.actuator_actadr >= 0, torch.bool)
        self._early = tensor(m.actuator_actearly[index], torch.bool)
        self._has_early = bool(np.any(m.actuator_actearly))
        self._disabled = tensor(disabled[index], torch.bool)
        self._bounds = Bounds(
            m.actuator_actlimited[index], m.actuator_actrange[index], device, dtype
        )
        dyn = m.actuator_dyntype[index]
        prm = m.actuator_dynprm[index]
        self._integrator = tensor(dyn == mujoco.mjtDyn.mjDYN_INTEGRATOR, torch.bool)
        self._muscle = tensor(dyn == mujoco.mjtDyn.mjDYN_MUSCLE, torch.bool)
        self._has_muscle = bool(np.any(dyn == mujoco.mjtDyn.mjDYN_MUSCLE))
        self._tau = tensor(np.maximum(1e-15, prm[:, 0]))
        self._deactivate = tensor(prm[:, 1])
        self._smooth = tensor(prm[:, 2])
        self._exact = tensor(dyn == mujoco.mjtDyn.mjDYN_FILTEREXACT, torch.bool)
        self._has_exact = bool(np.any(dyn == mujoco.mjtDyn.mjDYN_FILTEREXACT))

    def advance(self, act: Tensor, rate: Tensor, dt: float) -> Tensor:
        """Integrate with a zero-order hold for filterexact and clip after updating."""
        delta = dt * rate
        if self._has_exact:
            scale = -self._tau * torch.expm1(-dt / self._tau)
            delta = torch.where(self._exact, scale * rate, delta)
        return self._bounds.apply(torch.where(self._disabled, act, act + delta))

    def _muscle_rate(self, control: Tensor, act: Tensor) -> Tensor:
        excitation = control.clamp(0, 1) - act
        factor = 0.5 + 1.5 * act.clamp(0, 1)
        rise, fall = self._tau * factor, self._deactivate / factor
        t = (excitation / self._smooth.clamp_min(1e-15) + 0.5).clamp(0, 1)
        # Quintic smoothstep with zero slope and curvature at both endpoints.
        blend = t * t * t * (10 + t * (6 * t - 15))
        tau = torch.where(
            self._smooth < 1e-15,
            torch.where(excitation > 0, rise, fall),
            fall + (rise - fall) * blend,
        )
        return excitation / tau.clamp_min(1e-15)

    def evaluate(self, ctrl: Tensor, act: Tensor) -> tuple[Tensor, Tensor]:
        """Return actuator inputs after actearly and the unintegrated state derivative."""
        control = ctrl.index_select(1, self._drive)
        rate = torch.where(self._integrator, control, (control - act) / self._tau)
        if self._has_muscle:
            rate = torch.where(self._muscle, self._muscle_rate(control, act), rate)
        if self._has_early:
            act = torch.where(self._early, self.advance(act, rate, self._dt), act)
        return torch.where(self._dynamic, act.index_select(1, self._state), ctrl), rate

    def derivative_input(self, ctrl: Tensor, drive: Tensor) -> Tensor:
        """MuJoCo uses the original control for stateless gain derivatives."""
        return torch.where(self._dynamic, drive, ctrl)


class MuscleCurve:
    """MuJoCo force-length-velocity curves and the analytic velocity derivative."""

    def __init__(
        self,
        m: mujoco.MjModel,
        prm: np.ndarray,
        selected: np.ndarray,
        device: torch.device,
        dtype: torch.dtype,
    ):
        def tensor(x: np.ndarray) -> Tensor:
            return torch.tensor(x, device=device, dtype=dtype)

        # Benign parameters avoid singularities in non-muscle lanes.
        params = prm[:, :9].copy()
        params[~selected] = [0, 1, 0, 1, 0, 2, 1, 1, 1.2]
        lo, hi, force, scale, lmin, lmax, vmax, fpmax, fvmax = params.T
        start, end = m.actuator_lengthrange.T
        l0 = (end - start) / np.maximum(hi - lo, 1e-15)
        self.selected = torch.tensor(selected, device=device, dtype=torch.bool)
        self._offset = tensor(lo)
        self._start = tensor(start)
        self._l0 = tensor(np.maximum(l0, 1e-15))
        self._v0 = tensor(np.maximum(l0 * vmax, 1e-15))
        self._lower = tensor(np.maximum(1 - lmin, 1e-15))
        self._upper = tensor(np.maximum(lmax - 1, 1e-15))
        self._saturation = tensor(fvmax - 1)
        self._passive = tensor(fpmax)
        self._force = tensor(
            -np.where(force < 0, scale / np.maximum(m.actuator_acc0, 1e-15), force)
        )

    def _stretch(self, length: Tensor) -> Tensor:
        return self._offset + (length - self._start) / self._l0 - 1

    def gain(self, length: Tensor, velocity: Tensor) -> tuple[Tensor, Tensor]:
        stretch = self._stretch(length)
        distance = (stretch.abs() / torch.where(stretch < 0, self._lower, self._upper)).clamp_max(1)
        fl = torch.where(distance <= 0.5, 1 - 2 * distance.square(), 2 * (1 - distance).square())
        v = velocity / self._v0
        rise = (1 + v).clamp_min(0)
        fall = (self._saturation - v).clamp_min(0)
        tail = fall / self._saturation.clamp_min(1e-15)
        fv = torch.where(v <= 0, rise.square(), 1 + self._saturation - fall * tail)
        slope = 2 * torch.where(v <= 0, rise, tail)
        return self._force * fl * fv, self._force * fl * slope / self._v0

    def bias(self, length: Tensor) -> Tensor:
        height = self._stretch(length).clamp_min(0) * 2 / self._upper
        curve = torch.where(height <= 1, 0.5 * height.square(), height - 0.5)
        return self._force * self._passive * curve
