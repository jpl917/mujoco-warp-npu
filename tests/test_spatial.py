"""Differential checks of spatial paths, pulleys and wrapping contacts."""

from __future__ import annotations

import os
import unittest

import mujoco
import numpy as np
import torch

from mjwarp_ascend.dynamics import Dynamics
from mjwarp_ascend.forces import Forces
from mjwarp_ascend.model import resolve_device

_MODEL = """
<mujoco>
  <option gravity="0 0 0"><flag energy="enable"/></option>
  <worldbody>
    <site name="base" pos="-1 0 .1"/>
    <site name="anchor" pos="1 .5 0"/>
    <body>
      <joint name="moving" type="slide" axis="0 1 0"/>
      <geom name="guide" type="{shape}" size=".27 .6" mass="1" pos="0 0 .01"/>
      <site name="inside" pos="0 0 .01"/>
      <site name="outside" pos="0 .5 .01"/>
      <site name="lever" pos="0 .6 .4"/>
    </body>
    <body pos="1 0 -.24">
      <joint name="handle" type="hinge" axis=".2 1 .1"/>
      <geom type="sphere" size=".1" mass="1"/>
      <site name="end" pos=".12 0 .15"/>
    </body>
  </worldbody>
  <tendon>
    <fixed name="fixed" stiffness=".15" damping=".6" springlength=".1">
      <joint joint="handle" coef="1.5"/>
    </fixed>
    <spatial name="rope" stiffness="2" damping=".3" springlength=".15 .45">
      {segments}
    </spatial>
  </tendon>
  <actuator>
    <position tendon="rope" kp=".65" kv=".21" gear="-1.2"/>
    <motor tendon="fixed" gear=".9"/>
  </actuator>
</mujoco>
"""


class SpatialTest(unittest.TestCase):
    def _compare(self, segments: str, shape: str = "sphere", *, inside: bool = False) -> None:
        m = mujoco.MjModel.from_xml_string(_MODEL.format(segments=segments, shape=shape))
        d = mujoco.MjData(m)
        pos = np.array(
            [[-0.42, 0.4], [-0.18, 0.2], [0.04, 0.11], [0.14, -0.1], [0.34, 0.2], [0.52, -0.45]]
        )
        rng = np.random.default_rng(28)
        vel = rng.normal(size=pos.shape)
        ctrl = rng.normal(size=pos.shape)
        expected = []
        for i, row in enumerate(pos):
            d.qpos[:], d.ctrl[:] = row, ctrl[i]
            jac = np.empty((m.ntendon, m.nv))
            for j, basis in enumerate(np.eye(m.nv)):
                d.qvel[:] = basis
                mujoco.mj_forward(m, d)
                jac[:, j] = d.ten_velocity
            d.qvel[:] = vel[i]
            mujoco.mj_forward(m, d)
            damping = m.tendon_damping.copy()
            damping[1] += 0.21 * 1.2**2
            outputs = (
                d.ten_length,
                jac,
                d.ten_velocity,
                d.actuator_length,
                d.actuator_velocity,
                d.qfrc_passive,
                d.qfrc_actuator,
                d.actuator_force,
                d.energy[0],
                -jac.T @ (damping[:, None] * jac),
            )
            expected.append(tuple(np.array(a) for a in outputs))

        target = os.environ.get("MJW_TEST_DEVICE", "cpu")
        dtype = torch.float64 if target == "cpu" else torch.float32
        device = resolve_device(target, dtype)
        force = Forces(m, device, dtype)
        q, v, c = (torch.tensor(x, device=device, dtype=dtype) for x in (pos, vel, ctrl))
        kin = Dynamics(m, device, dtype, transmission=force.tr).compute(q, v)
        length, jac = force.tr.tendon_kinematics(q, kin)
        actuator, speed, _, rate = force.measure(q, v, kin)
        passive, drive, local, _ = force.evaluate(q, v, c, c[:, :0], kin)
        results = [
            length,
            jac,
            rate,
            actuator,
            speed,
            passive,
            drive,
            local,
            force.potential(q, kin),
            force.velocity_derivative(q, v, c, c[:, :0], kin),
        ]
        tol = 5e-5 if target != "cpu" or inside else 1e-9
        for i, (actual, ref) in enumerate(zip(results, zip(*expected, strict=True), strict=True)):
            np.testing.assert_allclose(
                actual.cpu().numpy(), np.stack(ref), atol=tol, rtol=tol, err_msg=f"output {i}"
            )

    def test_site_chain_and_pulley(self) -> None:
        self._compare("""
          <site site="base"/><site site="end"/><site site="lever"/>
          <pulley divisor="2"/><site site="lever"/><site site="anchor"/>
          <pulley divisor="3"/><site site="base"/><site site="lever"/>
        """)

    def test_wrapping(self) -> None:
        for shape in ("sphere", "cylinder"):
            for side in ("", "outside", "inside"):
                with self.subTest(shape=shape, side=side):
                    attr = f'sidesite="{side}"' if side else ""
                    self._compare(
                        '<pulley divisor="2"/><site site="base"/>'
                        f'<geom geom="guide" {attr}/><site site="end"/>',
                        shape,
                        inside=side == "inside",
                    )
