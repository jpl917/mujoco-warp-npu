"""Host transfers and world independence."""

import os
import unittest

import mujoco
import numpy as np

import mjwarp_ascend as sim


class TransferTest(unittest.TestCase):
    def test_round_trip(self) -> None:
        host = mujoco.MjModel.from_xml_string(
            '<mujoco><worldbody><body><freejoint/><geom size=".1"/></body></worldbody></mujoco>'
        )
        seed = mujoco.MjData(host)
        seed.qpos[1] = 0.25
        seed.time = 0.5
        model = sim.put_model(host, device=os.getenv("MJW_TEST_DEVICE", "cpu"))
        d = sim.put_data(model, seed, nworld=3)
        d.qpos[2, 1] = 1.0
        d.qvel[2, 0] = 0.5
        sim.forward(model, d)
        out = mujoco.MjData(host)
        sim.get_data_into(out, host, d, 2)
        self.assertEqual(out.time, 0.5)
        self.assertEqual(out.qpos[1], 1)
        self.assertEqual(out.qvel[0], 0.5)
        self.assertEqual(out.xpos[1, 1], 1)
        np.testing.assert_allclose(out.xmat[1].reshape(3, 3), np.eye(3))
        sim.get_data_into(out, host, d)
        self.assertEqual(out.qpos[1], 0.25)
        with self.assertRaises(IndexError):
            sim.get_data_into(out, host, d, -1)
