# Adapted from MuJoCo Warp passive.py, Copyright 2025 The Newton Developers.
# SPDX-License-Identifier: Apache-2.0
"""Inertia-box fluid resistance with a uniform world-space wind field."""

from __future__ import annotations

import mujoco
import numpy as np
import torch
from torch import Tensor

from .dynamics import Kinematics
from .math3d import cross, matmul3, matvec, quat_matrix


class InertiaBoxFluid:
    """Box dimensions are inferred from each body's principal inertia.

    Local spatial velocities use angular components first. Drag is separable
    along principal axes and contains a viscous term and a quadratic term.
    """

    def __init__(self, m: mujoco.MjModel, device: torch.device, dtype: torch.dtype) -> None:
        if np.any(m.geom_fluid[:, 0] > 0):
            raise NotImplementedError("Ellipsoid fluid interaction is unsupported")

        def tensor(value: np.ndarray) -> Tensor:
            return torch.tensor(value, device=device, dtype=dtype)

        mass = m.body_mass[:, None]
        inertia = m.body_inertia
        valid = mass >= 1e-15
        # The side along x is sqrt(6 * (Iyy + Izz - Ixx) / mass).
        other1 = np.roll(inertia, 1, axis=1)
        other2 = np.roll(inertia, 2, axis=1)
        side = np.sqrt(6 * np.maximum(other1 + other2 - inertia, 1e-15) / np.where(valid, mass, 1))
        side[~valid[:, 0]] = 0
        side[0] = 0
        diameter = side.mean(axis=1, keepdims=True)
        transverse1, transverse2 = np.roll(side, 1, axis=1), np.roll(side, 2, axis=1)
        angular = side * (transverse1**4 + transverse2**4) / 64
        linear = 0.5 * transverse1 * transverse2
        self._drag = tensor(max(0, m.opt.density) * np.concatenate((angular, linear), axis=1))
        viscous = np.repeat(np.concatenate((diameter**3, 3 * diameter), axis=1), 3, axis=1)
        self._viscous = tensor(np.pi * max(0, m.opt.viscosity) * viscous)
        self._wind = tensor(m.opt.wind)
        self._offset = tensor(m.body_ipos)
        self._principal = quat_matrix(tensor(m.body_iquat))

    def evaluate(self, kin: Kinematics | None, qvel: Tensor, *, derivative: bool = False) -> Tensor:
        """Return generalized drag or its analytic velocity derivative."""
        if kin is None:
            raise ValueError("Fluid forces require body kinematics")
        local = matmul3(kin.xmat, self._principal).transpose(-1, -2)
        offset = matvec(kin.xmat, self._offset)
        # Shift body-origin Jacobians to the center of mass before rotation.
        shift = cross(kin.jacr.transpose(-1, -2), offset.unsqueeze(-2)).transpose(-1, -2)
        linear = matmul3(local, kin.jacp + shift)
        angular = matmul3(local, kin.jacr)
        jac = torch.cat((angular, linear), dim=-2)
        omega = matvec(angular, qvel[:, None])
        velocity = matvec(linear, qvel[:, None]) - matvec(local, self._wind)
        speed = torch.cat((omega, velocity), dim=-1)
        quadratic = self._drag * speed.abs()
        if derivative:
            # d(v * |v|)/dv = 2 |v|, including at zero relative velocity.
            slope = -(self._viscous + 2 * quadratic)
            matrix = jac.flatten(1, 2)
            return torch.bmm(matrix.transpose(1, 2), (slope.unsqueeze(-1) * jac).flatten(1, 2))
        wrench = -(self._viscous + quadratic) * speed
        return matvec(jac.transpose(-1, -2), wrench).sum(1)
