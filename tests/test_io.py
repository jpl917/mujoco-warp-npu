"""Host transfers and world independence."""

import os
import unittest

import mujoco
import numpy as np

import mjwarp_ascend as sim


class TransferTest(unittest.TestCase):
    def test_dense_and_mounted_outputs(self):
        host = mujoco.MjModel.from_xml_string("""<mujoco><worldbody>
        <site name="a" pos="-.4 0 .4"/>
        <body pos="0 .1 .2"><joint name="q" axis="1 1 0"/>
        <geom type="box" pos=".2 .1 .1" size=".1 .2 .3" euler="10 20 30"/>
        <site name="b" pos=".1 .1 .3" euler="-20 0 10"/></body></worldbody>
        <tendon><spatial name="s"><site site="a"/><site site="b"/></spatial></tendon>
        <actuator><motor tendon="s" gear="2"/></actuator></mujoco>""")
        m = sim.put_model(host, device=os.getenv("MJW_TEST_DEVICE", "cpu"))
        ref = mujoco.MjData(host)
        ref.qpos[:], ref.qvel[:], ref.ctrl[:] = 0.25, 0.4, 0.7
        mujoco.mj_forward(host, ref)
        d = sim.put_data(m, ref, nworld=2)
        sim.forward(m, d)
        out = mujoco.MjData(host)
        sim.get_data_into(out, host, d, 1)
        for name in (
            "site_xpos",
            "site_xmat",
            "geom_xpos",
            "geom_xmat",
            "xipos",
            "ten_length",
            "ten_velocity",
            "actuator_length",
            "actuator_velocity",
            "qfrc_smooth",
        ):
            np.testing.assert_allclose(getattr(out, name), getattr(ref, name), atol=3e-6, rtol=2e-5)
        for name in ("ten_J", "actuator_moment", "qM"):
            np.testing.assert_allclose(
                getattr(d, name)[1].cpu().flatten(), getattr(ref, name).flatten(), atol=5e-6
            )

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
