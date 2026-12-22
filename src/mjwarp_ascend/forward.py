# Adapted from MuJoCo Warp forward.py, Copyright 2025 The Newton Developers.
# SPDX-License-Identifier: Apache-2.0
"""Forward and inverse rigid-body dynamics and time integration on the selected device."""

from __future__ import annotations

from dataclasses import replace

import mujoco
import torch
from torch import Tensor

from .contact import ContactBatch
from .dynamics import Kinematics
from .linear import solve_implicit, solve_spd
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


def _forward(m: Model, d: Data, *, observe: bool = True, inverse: bool = False) -> Kinematics:
    k = m.dynamics.compute(d.qpos, d.qvel, d.mocap_pos, d.mocap_quat)
    if m.forces.tr.adhesion:
        rows = {body: m.constraints.adhesion(k, body) for _, body in m.forces.tr.adhesion}
        k = replace(k, adhesion=rows)
    if m.nu:
        length, moment = m.forces.tr.actuators(d.qpos, k)
        k = replace(k, drives=(length, moment))
        d.actuator_length.copy_(length)
        d.actuator_moment.copy_(moment)
        d.actuator_velocity.copy_(matvec(moment, d.qvel))
    if m.ntendon:
        d.ten_length.copy_(k.ten_length)
        d.ten_J.copy_(k.ten_J)
        d.ten_velocity.copy_(matvec(k.ten_J, d.qvel))
    passive, actuator, local, rate = m.forces.evaluate(d.qpos, d.qvel, d.ctrl, d.act, k)
    smooth_force = passive + actuator + _applied(m, d, k) - k.bias
    smooth_acc = solve_spd(k.mass, smooth_force, fused=m.fused_solve)
    if inverse:
        constraint = m.constraints.force(k, d.qpos, d.qvel, d.qacc, d.geom_friction, d.eq_active)
        d.qfrc_constraint.copy_(constraint)
        d.qfrc_inverse.copy_(matvec(k.mass, d.qacc) + k.bias - passive - constraint)
    elif m.constraints.active:
        acc = m.constraints.solve(
            k, d.qpos, d.qvel, smooth_acc, d.geom_friction, d.eq_active, fused_solve=m.fused_solve
        )
        d.qfrc_constraint.copy_(matvec(k.mass, acc - smooth_acc))
        d.qacc.copy_(acc)
    else:
        d.qacc.copy_(smooth_acc)
        d.qfrc_constraint.zero_()

    d.qacc_smooth.copy_(smooth_acc)
    d.qfrc_smooth.copy_(smooth_force)
    d.qM.copy_(k.mass)
    if not inverse:
        d.qacc_warmstart.copy_(d.qacc)
    d.qfrc_passive.copy_(passive)
    d.qfrc_actuator.copy_(actuator)
    if m.nu:
        d.actuator_force.copy_(local)
    if m.na:
        d.act_dot.copy_(rate)
    d.qfrc_bias.copy_(k.bias)
    d.xpos.copy_(k.xpos)
    d.xmat.copy_(k.xmat)
    d.xipos.copy_(k.xpos + matvec(k.xmat, m.body_ipos))
    for name, pos, rot in m.dynamics.placements(k):
        getattr(d, name + "_xpos").copy_(pos)
        getattr(d, name + "_xmat").copy_(rot)
    if observe and m.energy_enabled:
        potential = m.dynamics.potential(k) + m.forces.potential(d.qpos, k)
        kinetic = 0.5 * (d.qvel * matvec(k.mass, d.qvel)).sum(-1)
        d.energy.copy_(torch.stack((potential, kinetic), 1))
    if observe and m.sensors is not None:
        observations = (
            m.constraints.observe(k, d.qvel, d.geom_friction, d.qacc)
            if m.sensors.needs_contacts
            else ()
        )
        d.sensordata.copy_(m.sensors.compute(k, d, observations))
    return k


@torch.no_grad()
def forward(m: Model, d: Data) -> None:
    """Update poses, forces and accelerations without advancing simulation time."""
    check_layout(m, d)
    _forward(m, d)


@torch.no_grad()
def inverse(m: Model, d: Data) -> None:
    """Recover generalized applied + actuator force for a given continuous qacc."""
    check_layout(m, d)
    _forward(m, d, inverse=True)


def _rk4(m: Model, d: Data) -> tuple[Tensor, Tensor, Tensor]:
    """Four explicit stages on the configuration manifold, as in mj_RungeKutta."""
    dt = m.timestep
    q, v, a = d.qpos.clone(), d.qvel.clone(), d.act.clone()
    vel, acc, rate = v, d.qacc.clone(), d.act_dot.clone()
    sum_v, sum_acc, sum_rate = vel, acc, rate
    for fraction, weight in ((0.5, 2.0), (0.5, 2.0), (1.0, 1.0)):
        delta = dt * fraction
        d.qpos.copy_(m.dynamics.integrate(q, vel, delta))
        vel = v + delta * acc
        d.qvel.copy_(vel)
        if m.na:
            d.act.copy_(a + delta * rate)
        _forward(m, d, observe=False)
        acc, rate = d.qacc, d.act_dot
        sum_v = sum_v + weight * vel
        sum_acc = sum_acc + weight * acc
        if m.na:
            sum_rate = sum_rate + weight * rate
    # As in MuJoCo, stage four supplies derived dynamics, stage one sensors.
    position = m.dynamics.integrate(q, sum_v / 6, dt)
    activation = m.forces.advance(a, sum_rate / 6, dt) if m.na else a
    return position, v + (dt / 6) * sum_acc, activation


def _advance(
    m: Model, d: Data, k: Kinematics, *, split: bool = False
) -> tuple[Tensor, Tensor, Tensor]:
    """Velocity-first integration; qacc always stores the continuous solution."""
    dt = m.timestep
    acc = d.qacc
    integ = mujoco.mjtIntegrator
    if m.integrator == integ.mjINT_RK4 and not split:
        return _rk4(m, d)
    if m.integrator in (integ.mjINT_IMPLICIT, integ.mjINT_IMPLICITFAST):
        derivative = m.forces.velocity_derivative(d.qpos, d.qvel, d.ctrl, d.act, k)
        if m.integrator == integ.mjINT_IMPLICIT:
            derivative = derivative - m.dynamics.bias_derivative(d.qpos, d.qvel)
        acc = solve_implicit(k.mass - dt * derivative, matvec(k.mass, acc), fused=m.fused_solve)
    elif m.damping_matrix is not None:
        acc = solve_spd(k.mass + m.damping_matrix, matvec(k.mass, acc), fused=m.fused_solve)
    velocity = d.qvel + dt * acc
    return (
        m.dynamics.integrate(d.qpos, velocity, dt),
        velocity,
        m.forces.advance(d.act, d.act_dot, dt),
    )


@torch.no_grad()
def step(m: Model, d: Data, *, nstep: int = 1) -> None:
    """Advance every world in place, preserving addresses for policy integration."""
    if type(nstep) is not int or nstep < 1:
        raise ValueError("nstep must be a positive integer")
    check_layout(m, d)
    for _ in range(nstep):
        _advance_state(m, d, split=False)


def _advance_state(m: Model, d: Data, *, split: bool) -> None:
    position, velocity, activation = _advance(m, d, _forward(m, d), split=split)
    d.qvel.copy_(velocity)
    d.qpos.copy_(position)
    if m.na:
        d.act.copy_(activation)
    d.time.add_(m.timestep)


@torch.no_grad()
def step1(m: Model, d: Data) -> None:
    """Refresh current observations for a controller; no time increment.

    The dense backend computes a full forward pass, so acceleration-based
    sensors are also available using the controls supplied so far.
    """
    forward(m, d)


@torch.no_grad()
def step2(m: Model, d: Data) -> None:
    """Apply updated controls and advance; split RK4 uses Euler per MuJoCo."""
    check_layout(m, d)
    _advance_state(m, d, split=True)


@torch.no_grad()
def contacts(m: Model, d: Data) -> tuple[ContactBatch, ...]:
    """Refresh the current state and return per-pair, fixed-slot world wrenches."""
    check_layout(m, d)
    k = _forward(m, d)
    return m.constraints.observe(k, d.qvel, d.geom_friction, d.qacc)
