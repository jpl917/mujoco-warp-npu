"""Differential checks for activation, transmission and generalized forces."""

from __future__ import annotations

import os
import unittest

import mujoco
import numpy as np
import torch

from mjwarp_ascend.dynamics import Dynamics
from mjwarp_ascend.forces import Forces
from mjwarp_ascend.model import resolve_device

_ARM = """
<worldbody>
  <body gravcomp=".45">
    <joint name="a" type="hinge" axis="0 1 0" damping=".5" stiffness="4" springref="-.2"/>
    <geom size=".12" pos=".5 0 0" mass="1"/>
    <body pos="1 0 0" gravcomp=".3">
      <joint name="b" type="slide" axis="0 0 1" damping=".15" actuatorgravcomp="true"/>
      <geom size=".1" pos=".15 0 0" mass="1"/>
    </body>
  </body>
</worldbody>
"""
_TENDON = """
<tendon>
  <fixed name="coupled" stiffness="3" damping=".6" springlength="-.1 .15">
    <joint joint="a" coef=".4"/>
    <joint joint="b" coef="-1.5"/>
  </fixed>
</tendon>
"""


class DriveTest(unittest.TestCase):
    def _compare(self, body: str, *, derivative: bool = True) -> None:
        xml = (
            '<mujoco><compiler angle="radian"/><option><flag energy="enable"/></option>'
            + body
            + "</mujoco>"
        )
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        rng = np.random.default_rng(327)
        worlds = 7
        pos = np.tile(m.qpos0, (worlds, 1))
        for row in pos:
            mujoco.mj_integratePos(m, row, rng.normal(size=m.nv), 0.4)
        vel = rng.normal(size=(worlds, m.nv))
        ctrl = rng.uniform(-0.3, 1.1, (worlds, m.nu))
        act = rng.uniform(0, 1, (worlds, m.na))
        expected = []
        for w in range(worlds):
            d.qpos[:], d.qvel[:], d.ctrl[:], d.act[:] = pos[w], vel[w], ctrl[w], act[w]
            mujoco.mj_forward(m, d)
            fields = (
                d.qfrc_passive,
                d.qfrc_actuator,
                d.actuator_force,
                d.act_dot,
                d.actuator_length,
                d.actuator_velocity,
                d.ten_length,
                d.ten_velocity,
            )
            outputs = [field.copy() for field in fields]
            gravity = -(m.body_mass[:, None] * d.xipos * m.opt.gravity).sum()
            outputs.append(d.energy[0] - gravity)
            if derivative:
                jac = np.zeros((m.nv, m.nv))
                for j, perturb in enumerate(1e-5 * np.eye(m.nv)):
                    d.qvel[:] = vel[w] + perturb
                    mujoco.mj_forward(m, d)
                    plus = d.qfrc_passive + d.qfrc_actuator
                    d.qvel[:] = vel[w] - perturb
                    mujoco.mj_forward(m, d)
                    jac[:, j] = (plus - (d.qfrc_passive + d.qfrc_actuator)) / 2e-5
                outputs.append(jac)
                d.qvel[:] = vel[w]
            mujoco.mj_step(m, d)
            outputs.append(d.act.copy())
            expected.append(outputs)

        target = os.environ.get("MJW_TEST_DEVICE", "cpu")
        dtype = torch.float64 if target == "cpu" else torch.float32
        device = resolve_device(target, dtype)
        inputs = tuple(torch.tensor(t, dtype=dtype, device=device) for t in (pos, vel, ctrl, act))
        kin = Dynamics(m, device, dtype).compute(*inputs[:2])
        force = Forces(m, device, dtype)
        result = list(force.evaluate(*inputs, kin))
        result.extend(force.measure(*inputs[:2], kin))
        result.append(force.potential(inputs[0]))
        if derivative:
            result.append(force.velocity_derivative(*inputs, kin))
        result.append(force.advance(inputs[3], result[3], m.opt.timestep))
        tol = 2e-8 if target == "cpu" else 3e-5
        for i, (actual, reference) in enumerate(
            zip(result, zip(*expected, strict=True), strict=True)
        ):
            np.testing.assert_allclose(
                actual.cpu().numpy(), np.stack(reference), atol=tol, rtol=tol, err_msg=f"output {i}"
            )

    def test_stateful_drives(self) -> None:
        self._compare(
            _ARM
            + """
        <actuator>
          <general joint="a" dyntype="integrator" actrange="0 .7" actearly="true"/>
          <velocity joint="b" kv="2"/>
          <general joint="a" dyntype="filter" dynprm=".08" gaintype="affine" gainprm="1 2 .7"/>
          <general joint="b" dyntype="filterexact" dynprm=".002" actearly="true"
                   ctrlrange="0 1" actrange="0 .8" gaintype="affine" gainprm=".4 -.5 -.1"/>
        </actuator>"""
        )

    def test_tendon(self) -> None:
        self._compare(
            _ARM
            + _TENDON
            + """
        <actuator>
          <position tendon="coupled" kp="3" kv=".7" gear="1.2"/>
          <motor tendon="coupled" gear="-.5"/>
        </actuator>"""
        )

    def test_tendon_actuator_cap(self) -> None:
        tendon = _TENDON.replace('name="coupled"', 'name="coupled" actuatorfrcrange="-.4 .3"')
        self._compare(
            _ARM
            + tendon
            + """
        <actuator>
          <motor tendon="coupled" gear=".5"/>
          <motor tendon="coupled" gear="-2"/>
        </actuator>"""
        )

    def test_muscle(self) -> None:
        self._compare(
            _ARM
            + _TENDON
            + """
        <actuator>
          <muscle tendon="coupled" lengthrange="-1 1" force="20" tausmooth=".05"/>
          <motor joint="b"/>
        </actuator>"""
        )

    def test_site_and_crank_transmissions(self) -> None:
        self._compare("""
        <worldbody>
          <site name="base" pos=".1 0 .2" euler="0 .4 .1"/>
          <body>
            <joint type="hinge" axis="0 1 0"/>
            <geom size=".15"/>
            <site name="pivot" pos=".1 .1 -.1"/>
            <body pos=".5 0 0">
              <joint type="hinge" axis="1 0 0"/>
              <geom size=".12"/>
              <site name="tip" pos=".1 .2 .3" euler=".1 -.2 .1"/>
            </body>
          </body>
        </worldbody>
        <actuator>
          <motor site="tip" gear="1 .2 .3 -.4 .5 .6"/>
          <position site="tip" refsite="pivot" gear=".3 .2 .5 .6 .1 -.2" kp=".5" kv=".8"/>
          <position site="tip" refsite="base" gear="0 0 0 .2 -.3 .1" kp=".8" kv=".4"/>
          <position cranksite="tip" slidersite="base" cranklength="2.0" gear=".7" kp="2" kv=".1"/>
          <motor cranksite="tip" slidersite="pivot" cranklength=".01"/>
        </actuator>""")

    def test_fluid_drag(self) -> None:
        self._compare("""
        <option density="1.22" viscosity=".03" wind=".6 -.2 .1"/>
        <worldbody>
          <body>
            <freejoint/>
            <geom type="box" size=".1 .2 .35" pos=".1 .2 -.1" euler=".3 .4 .1" mass="2"/>
            <body pos="1 0 0">
              <joint axis="0 1 0"/>
              <geom type="box" size=".11 .16 .19" mass="1"/>
            </body>
          </body>
        </worldbody>""")

    def test_unsupported_fluid_shape(self) -> None:
        m = mujoco.MjModel.from_xml_string("""
        <mujoco>
          <option density="1.2"/>
          <worldbody>
            <body>
              <freejoint/>
              <geom type="sphere" size=".1" fluidshape="ellipsoid"/>
            </body>
          </worldbody>
        </mujoco>""")
        with self.assertRaisesRegex(NotImplementedError, "Ellipsoid"):
            Forces(m, torch.device("cpu"), torch.float64)

    def test_quaternion_joints(self) -> None:
        self._compare("""
        <worldbody>
          <body quat=".7 .3 -.2 .1">
            <joint type="free" name="root" stiffness="2" damping=".1"/>
            <geom size=".2"/>
            <body pos="0 0 1">
              <joint name="ball" type="ball" stiffness="3.2"/>
              <geom size=".1"/>
            </body>
          </body>
        </worldbody>
        <actuator>
          <velocity jointinparent="root" gear=".2 .3 0 1 2 3" kv=".7"/>
          <position jointinparent="ball" gear=".2 .4 -.7" kp="4" kv=".2"/>
          <motor joint="ball" gear="1 .3 -.5"/>
        </actuator>""")
