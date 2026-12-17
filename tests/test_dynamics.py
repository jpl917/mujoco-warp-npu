"""Numerical parity checks against independent MuJoCo inverse dynamics."""

from __future__ import annotations

import os
import unittest

import mujoco
import numpy as np
import torch

from mjwarp_ascend.dynamics import Dynamics
from mjwarp_ascend.model import resolve_device

_DEVICE = os.environ.get("MJW_TEST_DEVICE", "cpu")

_TREE = """
<mujoco>
  <compiler angle="radian"/>
  <option gravity="0.3 -1 -9"/>
  <default>
    <joint armature="0.03"/>
    <geom type="box" size=".1 .2 .25" mass="1.5" contype="0" conaffinity="0"/>
  </default>
  <worldbody>
    <body pos="1 2 3" euler=".1 .2 .3">
      <freejoint/>
      <geom pos="-.07 .02 0" euler=".3 0 .2"/>
      <body pos=".4 .3 .5" euler=".1 -.4 .8">
        <joint type="hinge" ref=".12" axis="1 2 3" pos=".05 0 -.1"/>
        <joint type="slide" ref="-.2" axis="0 -1 1"/>
        <joint type="hinge" ref=".2" axis="1 0 0" pos=".1 .05 -.1"/>
        <geom pos=".1 -.2 0" euler=".3 .4 0"/>
        <body pos="-.2 0 .4">
          <geom pos="0 -.2 .1"/>
        </body>
      </body>
      <body pos=".3 .2 .4" euler=".1 .6 .7">
        <joint type="ball" pos="0 .2 -.1"/>
        <geom pos=".1 0 -.1"/>
      </body>
    </body>
    <body pos="2 1 1">
      <joint type="slide" axis="1 0 0"/>
      <geom/>
    </body>
  </worldbody>
</mujoco>
"""


def _mass_matrix(m: mujoco.MjModel, d: mujoco.MjData) -> np.ndarray:
    """Apply M to the basis vectors across versions of the packed matrix API."""
    matrix = np.empty((m.nv, m.nv))
    for row, direction in zip(matrix, np.eye(m.nv), strict=True):
        mujoco.mj_mulM(m, d, row, direction)
    return matrix


class DynamicsTest(unittest.TestCase):
    def test_branched_tree(self) -> None:
        model = mujoco.MjModel.from_xml_string(_TREE)
        data = mujoco.MjData(model)
        dtype = torch.float64 if _DEVICE == "cpu" else torch.float32
        dynamics = Dynamics(model, resolve_device(_DEVICE, dtype), dtype)
        rng = np.random.default_rng(427)
        positions = np.tile(model.qpos0, (5, 1))
        velocities = rng.normal(size=(5, model.nv))
        velocities[0] = 0.0
        for position in positions[1:]:
            mujoco.mj_integratePos(model, position, rng.normal(size=model.nv), 0.4)
        qpos = torch.tensor(positions, device=_DEVICE, dtype=dtype)
        qvel = torch.tensor(velocities, device=_DEVICE, dtype=dtype)
        kin = dynamics.compute(qpos, qvel)
        updated = dynamics.integrate(qpos, qvel, model.opt.timestep)
        tol = 1e-10 if dtype == torch.float64 else 2e-5
        for i, (position, velocity) in enumerate(zip(positions, velocities, strict=True)):
            data.qpos[:] = position
            data.qvel[:] = velocity
            mujoco.mj_forward(model, data)
            jp = np.zeros((model.nbody, 3, model.nv))
            jr = np.zeros_like(jp)
            for body in range(model.nbody):
                mujoco.mj_jacBody(model, data, jp[body], jr[body], body)
            next_q = position.copy()
            mujoco.mj_integratePos(model, next_q, velocity, model.opt.timestep)
            for name, actual, expected in (
                ("xpos", kin.xpos, data.xpos),
                ("xmat", kin.xmat, data.xmat.reshape(-1, 3, 3)),
                ("jacp", kin.jacp, jp),
                ("jacr", kin.jacr, jr),
                ("mass", kin.mass, _mass_matrix(model, data)),
                ("bias", kin.bias, data.qfrc_bias),
                ("integration", updated, next_q),
            ):
                with self.subTest(world=i, field=name):
                    self.assertEqual(actual.device.type, torch.device(_DEVICE).type)
                    np.testing.assert_allclose(
                        actual[i].cpu().numpy(), expected, rtol=tol, atol=tol
                    )

    def test_disabled_gravity(self) -> None:
        model = mujoco.MjModel.from_xml_string(_TREE)
        model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_GRAVITY)
        dynamics = Dynamics(model, resolve_device(_DEVICE, torch.float32), torch.float32)
        qpos = torch.tensor(model.qpos0, device=_DEVICE, dtype=torch.float32).unsqueeze(0)
        kin = dynamics.compute(qpos, qpos.new_zeros((1, model.nv)))
        torch.testing.assert_close(kin.bias, torch.zeros_like(kin.bias))
