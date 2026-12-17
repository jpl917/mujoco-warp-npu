"""A contact impulse must propagate through a dynamically coupled arm."""

import os
import unittest

import mujoco
import numpy as np
import torch

import mjwarp_ascend as sim


class ChainTest(unittest.TestCase):
    def test_sliding_tip(self) -> None:
        host = mujoco.MjModel.from_xml_string("""
          <mujoco>
            <option timestep=".001" tolerance="1e-11"/>
            <worldbody>
              <geom type="plane" size="0 0 .1"/>
              <body pos="0 0 .3498">
                <joint axis="0 1 0" name="motor" armature=".01" damping=".05"/>
                <geom type="capsule" size=".03" fromto="0 0 0 .2 0 -.15"
                      mass=".4" contype="0" conaffinity="0"/>
                <body pos=".2 0 -.15">
                  <joint axis="0 1 0" armature=".02"/>
                  <geom type="sphere" pos=".1 0 -.15" size=".05" mass=".2"/>
                </body>
              </body>
            </worldbody>
            <actuator><motor joint="motor"/></actuator>
          </mujoco>""")
        model = sim.put_model(host, device=os.getenv("MJW_TEST_DEVICE", "cpu"))
        data = sim.make_data(model, nworld=3)
        data.ctrl[:, 0].copy_(data.qpos.new_tensor([0.1, 0.2, 0.3]))
        sim.step(model, data, nstep=48)
        self.assertTrue(torch.all(data.qfrc_constraint.abs().sum(dim=1) > 0).item())
        for i, ctrl in enumerate(data.ctrl.cpu().numpy()):
            ref = mujoco.MjData(host)
            ref.ctrl[:] = ctrl
            mujoco.mj_step(host, ref, nstep=48)
            self.assertEqual(ref.ncon, 1)
            np.testing.assert_allclose(data.qpos[i].cpu(), ref.qpos, atol=2e-5)
            np.testing.assert_allclose(data.qvel[i].cpu(), ref.qvel, atol=1e-4)
