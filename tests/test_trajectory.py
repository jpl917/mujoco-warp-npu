"""Differential tests for manifold arithmetic and time-major recording."""

from __future__ import annotations

import os
import unittest

import mujoco
import numpy as np
import torch

from mjwarp_ascend import make_data, put_model
from mjwarp_ascend.trajectory import differentiate_pos, integrate_pos, rollout

_DEVICE = os.getenv("MJW_TEST_DEVICE", "cpu")
_JOINTS = """
<mujoco>
  <default><geom mass="1" size=".2" contype="0" conaffinity="0"/></default>
  <worldbody>
    <body>
      <freejoint/><geom/>
      <body pos=".5 0 0"><joint type="ball"/><geom/></body>
      <body pos="1 0 0"><joint type="hinge"/><joint type="slide"/><geom/></body>
    </body>
  </worldbody>
</mujoco>
"""


class TrajectoryTest(unittest.TestCase):
    def test_quaternion_difference(self) -> None:
        m = mujoco.MjModel.from_xml_string(_JOINTS)
        model = put_model(m, device=_DEVICE)
        d = make_data(model, nworld=6)
        rng = np.random.default_rng(54)
        q = np.tile(m.qpos0, (6, 1))
        # Rotations longer than pi must return the shorter, opposite rotation.
        for start in q[1:]:
            mujoco.mj_integratePos(m, start, rng.normal(size=m.nv), 0.4)
        v = rng.normal(size=(6, m.nv)) * 10
        v[0] = 0
        end = q.copy()
        dt = 0.4
        for row, velocity in zip(end, v, strict=True):
            mujoco.mj_integratePos(m, row, velocity, dt)
        q1 = d.qpos.new_tensor(q)
        integrated = integrate_pos(model, q1, d.qvel.new_tensor(v), dt)
        np.testing.assert_allclose(integrated.cpu(), end, atol=3e-6, rtol=3e-6)
        end[::2, 3:7] *= -1
        end[::2, 7:11] *= -1
        expected = np.empty_like(v)
        for i, row in enumerate(expected):
            mujoco.mj_differentiatePos(m, row, dt, q[i], end[i])
        actual = differentiate_pos(model, q1, q1.new_tensor(end), dt)
        np.testing.assert_allclose(actual.cpu(), expected, atol=8e-6, rtol=8e-6)

    def test_rollout_matches_step(self) -> None:
        m = mujoco.MjModel.from_xml_string("""
        <mujoco>
          <option timestep=".005"/>
          <worldbody><body>
            <joint type="slide" name="j" axis="1 0 0" damping=".25"/>
            <geom size=".1" mass=".5"/>
          </body></worldbody>
          <actuator><general name="motor" joint="j" dyntype="filterexact" dynprm=".035"/></actuator>
          <sensor><clock/><jointpos joint="j"/><jointvel joint="j"/>
            <actuatorfrc actuator="motor"/></sensor>
        </mujoco>""")
        model = put_model(m, device=_DEVICE)
        d = make_data(model, nworld=3)
        d.act.fill_(0.17)
        d.qvel.fill_(0.3)
        controls = np.random.default_rng(318).normal(size=(8, 3, 1))
        history = rollout(model, d, d.ctrl.new_tensor(controls))
        outputs = [t.cpu().numpy() for t in history]
        for world in range(3):
            ref = mujoco.MjData(m)
            ref.act[0] = 0.17
            ref.qvel[0] = 0.3
            for t, row in enumerate(controls[:, world]):
                ref.ctrl[:] = row
                mujoco.mj_step(m, ref)
                for field, data in zip(history._fields, outputs, strict=True):
                    np.testing.assert_allclose(data[t, world], getattr(ref, field), atol=2e-6)
            np.testing.assert_allclose(d.act[world].cpu(), ref.act, atol=2e-6)
        torch.testing.assert_close(d.qpos, history.qpos[-1])
        torch.testing.assert_close(d.qvel, history.qvel[-1])
        torch.testing.assert_close(d.sensordata, history.sensordata[-1])
        snapshot = history.qpos.clone()
        d.qpos.fill_(42.0)
        torch.testing.assert_close(history.qpos, snapshot)

    def test_empty_and_invalid_inputs(self) -> None:
        m = put_model(mujoco.MjModel.from_xml_string(_JOINTS), device=_DEVICE)
        d = make_data(m, nworld=2)
        for controls in (d.ctrl, d.ctrl.new_empty((3, 1, 0)), d.ctrl.new_empty((3, 2, 1))):
            with self.assertRaises(ValueError):
                rollout(m, d, controls)
        with self.assertRaises(ValueError):
            differentiate_pos(m, d.qpos, d.qpos, 0)
        with self.assertRaises(ValueError):
            integrate_pos(m, d.qpos, d.qvel, float("nan"))
        with self.assertRaises(ValueError):
            integrate_pos(m, d.qpos, d.qvel[:1], 0.1)
        empty = rollout(m, d, d.ctrl.new_empty((0, 2, 0)))
        self.assertEqual(empty.qpos.shape, (0, 2, m.nq))
        torch.testing.assert_close(d.time, torch.zeros_like(d.time))
        passive = rollout(m, d, d.ctrl.new_empty((2, 2, 0)))
        self.assertEqual(passive.sensordata.shape, (2, 2, 0))
        self.assertTrue(passive.qpos.is_contiguous())
        torch.testing.assert_close(d.time, torch.full_like(d.time, 2 * m.timestep))
