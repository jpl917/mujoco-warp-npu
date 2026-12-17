"""An upstream articulated human model, unmodified except for line endings."""

import os
import unittest
from pathlib import Path

import mujoco
import numpy as np
import torch

import mjwarp_ascend as sim


class HumanoidTest(unittest.TestCase):
    def test_rollout(self):
        device = os.environ.get("MJW_TEST_DEVICE", "cpu")
        host = mujoco.MjModel.from_xml_path(
            str(Path(__file__).with_name("assets") / "humanoid.xml")
        )
        m = sim.put_model(host, device=device)
        d = sim.make_data(m, 3)
        keys = [-1, 0, 1]
        sim.reset_data_keyframe(m, d, torch.tensor(keys, device=m.device))
        d.ctrl[1].fill_(0.04)
        sim.step(m, d, nstep=16)
        for i, key in enumerate(keys):
            ref = mujoco.MjData(host)
            if key >= 0:
                mujoco.mj_resetDataKeyframe(host, ref, key)
            ref.ctrl[:] = d.ctrl[i].cpu().numpy()
            mujoco.mj_step(host, ref, nstep=16)
            self.assertGreater(ref.ncon, 0)
            np.testing.assert_allclose(d.qpos[i].cpu(), ref.qpos, atol=5e-6, rtol=1e-5)
            np.testing.assert_allclose(d.qvel[i].cpu(), ref.qvel, atol=8e-5, rtol=1e-5)
