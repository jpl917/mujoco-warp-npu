"""Compare measured reactions, touch and world contact wrenches."""

import os
import unittest

import mujoco
import numpy as np

import mjwarp_ascend as sim

DEVICE = os.environ.get("MJW_TEST_DEVICE", "cpu")


class ContactOutputTest(unittest.TestCase):
    def test_contact_forces(self):
        for cone in ("pyramidal", "elliptic"):
            for dim in (1, 3, 4, 6):
                with self.subTest(cone=cone, dim=dim):
                    host = mujoco.MjModel.from_xml_string(f"""<mujoco>
                    <option cone="{cone}" tolerance="1e-13"/>
                    <default><geom condim="{dim}" friction=".75 .01 .003"/></default>
                    <worldbody>
                      <geom type="plane" size="0 0 .1"/>
                      <body pos="0 0 .0997">
                        <freejoint/>
                        <geom type="sphere" size=".1" mass="1"/>
                        <site name="contact" pos="0 0 -.1" size=".05"/>
                        <site name="origin" pos=".01 .02 0" euler="30 45 0"/>
                      </body>
                    </worldbody>
                    <sensor><touch site="contact"/><force site="origin"/><torque site="origin"/></sensor>
                    </mujoco>""")
                    m = sim.put_model(host, device=DEVICE, iterations=16)
                    d = sim.make_data(m, 3)
                    d.qvel[1].copy_(d.qvel.new_tensor([0.2, 0.09, -0.12, 0.2, 0.5, -0.5]))
                    d.qpos[2, 2] = 0.3
                    (pair,) = sim.contacts(m, d)
                    self.assertEqual(pair.active[:, 0].tolist(), [True, True, False])
                    for i in range(3):
                        ref = mujoco.MjData(host)
                        ref.qpos[:], ref.qvel[:] = d.qpos[i].cpu(), d.qvel[i].cpu()
                        mujoco.mj_forward(host, ref)
                        wrench = np.zeros(6)
                        if ref.ncon:
                            mujoco.mj_contactForce(host, ref, 0, wrench)
                            wrench[:] = (
                                wrench.reshape(2, 3) @ ref.contact[0].frame.reshape(3, 3)
                            ).flatten()
                        np.testing.assert_allclose(pair.force[i, 0].cpu(), wrench[:3], atol=2e-4)
                        np.testing.assert_allclose(pair.torque[i, 0].cpu(), wrench[3:], atol=2e-4)
                        np.testing.assert_allclose(d.sensordata[i].cpu(), ref.sensordata, atol=2e-4)

    def test_split(self):
        for method in ("implicitfast", "RK4"):
            host = mujoco.MjModel.from_xml_string(f"""<mujoco><option integrator="{method}"/>
              <worldbody><body><joint type="slide" name="j" damping=".5"/><geom size=".1"/></body></worldbody>
              <actuator><position joint="j" kp="45" kv="5"/></actuator></mujoco>""")
            m = sim.put_model(host, device=DEVICE)
            d = sim.make_data(m)
            ref = mujoco.MjData(host)
            for u in (0.3, 0.1, -0.8):
                mujoco.mj_step1(host, ref)
                sim.step1(m, d)
                ref.ctrl[:] = u
                d.ctrl.fill_(u)
                mujoco.mj_step2(host, ref)
                sim.step2(m, d)
                np.testing.assert_allclose(d.qvel[0].cpu(), ref.qvel, atol=1e-6)
