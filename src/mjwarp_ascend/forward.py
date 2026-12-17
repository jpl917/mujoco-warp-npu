# Adapted from MuJoCo Warp forward.py, Copyright 2025 The Newton Developers.
# SPDX-License-Identifier: Apache-2.0
"""Forward dynamics and semi-implicit Euler integration on the selected device."""

from __future__ import annotations

import torch
from torch import Tensor

from .dynamics import Kinematics
from .linear import solve_spd
from .math3d import cross, matvec
from .model import Data, Model, check_layout


def _applied(m: Model, d: Data, k: Kinematics) -> Tensor:
    """Project MuJoCo's world-space forces and torques at each body COM."""
    force, torque = d.xfrc_applied.split(3, dim=-1)
    offset = matvec(k.xmat, m.body_ipos)
    moment = torque + cross(offset, force)
    projected = matvec(k.jacp.transpose(-2, -1), force)
    projected = projected + matvec(k.jacr.transpose(-2, -1), moment)
    return d.qfrc_applied + projected.sum(dim=1)


def _forward(m: Model, d: Data) -> Kinematics:
    k = m.dynamics.compute(d.qpos, d.qvel)
    passive, actuator, local = m.forces.compute(d.qpos, d.qvel, d.ctrl)
    smooth_force = passive + actuator + _applied(m, d, k) - k.bias
    smooth_acc = solve_spd(k.mass, smooth_force)
    if m.constraints.active:
        acc = m.constraints.solve(k, d.qpos, d.qvel, smooth_acc, d.geom_friction)
        d.qfrc_constraint.copy_(matvec(k.mass, acc - smooth_acc))
    else:
        acc = smooth_acc
        d.qfrc_constraint.zero_()

    d.qacc.copy_(acc)
    d.qacc_smooth.copy_(smooth_acc)
    d.qfrc_passive.copy_(passive)
    d.qfrc_actuator.copy_(actuator)
    if m.nu:
        d.actuator_force.copy_(local)
    d.qfrc_bias.copy_(k.bias)
    d.xpos.copy_(k.xpos)
    d.xmat.copy_(k.xmat)
    return k


@torch.no_grad()
def forward(m: Model, d: Data) -> None:
    """Update poses, forces and accelerations without advancing simulation time."""
    check_layout(m, d)
    _forward(m, d)


@torch.no_grad()
def step(m: Model, d: Data, *, nstep: int = 1) -> None:
    """Advance every world in place, preserving addresses for policy integration."""
    if type(nstep) is not int or nstep < 1:
        raise ValueError("nstep must be a positive integer")
    check_layout(m, d)
    for _ in range(nstep):
        k = _forward(m, d)
        # MJWarp Euler keeps d.qacc at the forward solution. The damped
        # acceleration is used exclusively to advance velocity and position.
        acc = d.qacc
        if m.damping_matrix is not None:
            acc = solve_spd(k.mass + m.damping_matrix, matvec(k.mass, acc))
        velocity = d.qvel + m.timestep * acc
        position = m.dynamics.integrate(d.qpos, velocity, m.timestep)
        d.qvel.copy_(velocity)
        d.qpos.copy_(position)
        d.time.add_(m.timestep)
