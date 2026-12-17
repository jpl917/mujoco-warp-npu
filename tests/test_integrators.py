"""Reference trajectories for all integrators, including velocity coupling."""

import os
import unittest
from pathlib import Path

import mujoco
import numpy as np
import torch

import mjwarp_ascend as mjw

DEVICE = os.getenv("MJW_TEST_DEVICE", "cpu")


class IntegratorTest(unittest.TestCase):
    def test_all_integrators(self):
        host = mujoco.MjModel.from_xml_path(str(Path(__file__).parents[1] / "examples/arm.xml"))
        host.opt.enableflags = int(mujoco.mjtEnableBit.mjENBL_ENERGY)
        for integrator in ("EULER", "RK4", "IMPLICIT", "IMPLICITFAST"):
            with self.subTest(integrator=integrator):
                host.opt.integrator = getattr(mujoco.mjtIntegrator, f"mjINT_{integrator}")
                model = mjw.put_model(host, device=DEVICE)
                data = mjw.make_data(model, nworld=2)
                data.qpos.copy_(data.qpos.new_tensor([[0.31, -0.51], [-0.2, 0.6]]))
                data.qvel.copy_(data.qvel.new_tensor([[-0.7, 0.6], [1.0, -0.8]]))
                data.ctrl.fill_(0.17)
                expected = []
                for pos, vel in zip(data.qpos.cpu().numpy(), data.qvel.cpu().numpy(), strict=True):
                    ref = mujoco.MjData(host)
                    ref.qpos[:], ref.qvel[:], ref.ctrl[:] = pos, vel, 0.17
                    mujoco.mj_step(host, ref, nstep=12)
                    mujoco.mj_forward(host, ref)
                    expected.append(np.concatenate((ref.qpos, ref.qvel, ref.energy)))
                mjw.step(model, data, nstep=12)
                mjw.forward(model, data)
                actual = torch.cat((data.qpos, data.qvel, data.energy), -1).cpu()
                np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)

    def test_activation_rollout(self):
        xml = """<mujoco>
          <worldbody><body><joint type="slide" name="q"/><geom size=".1" mass="1"/></body></worldbody>
          <actuator><general joint="q" dyntype="filterexact" dynprm=".03" gainprm="20"/></actuator>
        </mujoco>"""
        host = mujoco.MjModel.from_xml_string(xml)
        for integ in (0, 1, 2, 3):
            host.opt.integrator = integ
            m = mjw.put_model(host, device=DEVICE)
            ref = mujoco.MjData(host)
            ref.act[0] = 0.4
            ref.ctrl[0] = 0.82
            d = mjw.put_data(m, ref)
            mjw.step(m, d, nstep=8)
            mujoco.mj_step(host, ref, nstep=8)
            for key in ("qpos", "qvel", "act"):
                np.testing.assert_allclose(getattr(d, key)[0].cpu(), getattr(ref, key), atol=2e-6)

    def test_keys_and_mocap(self):
        host = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
          <body mocap="true" pos="0 0 3"><geom size=".1" contype="0" conaffinity="0"/></body>
          <body><joint type="slide"/><geom size=".1"/></body>
          </worldbody><keyframe><key qpos=".8" time=".1" mpos="1 2 3"/>
          <key qpos=".5" time=".2" mpos="2 1 2"/></keyframe></mujoco>""")
        m = mjw.put_model(host, device=DEVICE)
        d = mjw.make_data(m, 3)
        mjw.reset_data_keyframe(m, d, torch.tensor([1, 0, -1], device=m.device))
        mjw.forward(m, d)
        np.testing.assert_allclose(d.qpos.cpu(), [[0.5], [0.8], [0]])
        np.testing.assert_allclose(d.time.cpu(), [0.2, 0.1, 0])
        np.testing.assert_allclose(d.xpos[:, 1].cpu(), [[2, 1, 2], [1, 2, 3], [0, 0, 3]])
        with self.assertRaises(IndexError):
            mjw.reset_data_keyframe(m, d, 2)
