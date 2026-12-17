"""Compare packed sensor channels with MuJoCo, in declaration order."""

from __future__ import annotations

import os
import unittest

import mujoco
import numpy as np

import mjwarp_ascend as mjw

_DEVICE = os.environ.get("MJW_TEST_DEVICE", "cpu")
_SCENE = """
<mujoco>
  <compiler angle="radian"/>
  <option magnetic=".3 .2 .1"/>
  <default><geom contype="0" conaffinity="0" mass="1"/></default>
  <worldbody>
    <camera name="cam" pos="0 0 4" resolution="320 240"/>
    <geom name="floor" type="plane" size="0 0 .1"/>
    <body name="base" pos="0 0 1">
      <joint name="motor" type="hinge" axis="1 2 3" range="-1 1"/>
      <geom name="ball" type="sphere" size=".2" pos="0 .2 .1"/>
      <site name="origin" pos="0 0 -.15" quat="0 1 0 0"/>
      <body name="arm" pos=".3 .4 .6">
        <joint name="wrist" type="ball"/>
        <geom name="link" type="box" size=".15 .1 .2" pos=".1 0 .12"/>
        <site name="imu" pos=".1 .2 .3" euler="-.2 .5 .4"/>
      </body>
    </body>
  </worldbody>
  <tendon><fixed name="spool"><joint joint="motor" coef=".6"/></fixed></tendon>
  <actuator><motor name="u" joint="motor" gear="2"/></actuator>
  <sensor>{channels}</sensor>
</mujoco>"""


class SensorTest(unittest.TestCase):
    def test_contact_slots(self) -> None:
        fields = "found force torque dist pos normal tangent"
        sensors = [
            f'<contact name="ordered" data="{fields}" num="3"/>',
            f'<contact name="reverse" geom1="one" geom2="floor" data="{fields}"/>',
            f'<contact name="closest" body1="world" reduce="mindist" data="{fields}"/>',
            f'<contact name="strongest" subtree2="world" reduce="maxforce" data="{fields}"/>',
            f'<contact name="force" geom1="floor" reduce="netforce" num="2" data="{fields}"/>',
            '<contact name="site" site="zone" data="found force dist"/>',
            '<contact name="none" geom1="one" geom2="two" data="found pos"/>',
        ]
        m = mujoco.MjModel.from_xml_string(f"""
            <mujoco>
              <option tolerance="1e-13"/>
              <default><geom condim="6" friction=".75 .01 .003"/></default>
              <worldbody>
                <geom type="plane" size="0 0 .1" name="floor"/>
                <site name="zone" type="box" size=".2 .1 .05"/>
                <body pos="0 0 .0998"><freejoint/><geom name="one" size=".1" mass="2"/></body>
                <body pos=".6 0 .0995"><freejoint/><geom name="two" size=".1" mass="1"/></body>
              </worldbody><sensor>{"".join(sensors)}</sensor>
            </mujoco>""")
        model = mjw.put_model(m, device=_DEVICE, iterations=16)
        d = mjw.make_data(model, nworld=3)
        d.qvel[0, :6].copy_(d.qvel.new_tensor([0.15, 0.05, -0.18, 0.11, 0.51, 0.21]))
        d.qpos[1, 2] = 0.3
        d.qpos[2, 2] = 0.3
        d.qpos[2, 9] = 0.3
        mjw.forward(model, d)
        actual = d.sensordata.cpu().numpy()
        for b in range(3):
            ref = mujoco.MjData(m)
            ref.qpos[:], ref.qvel[:] = d.qpos[b].cpu(), d.qvel[b].cpu()
            mujoco.mj_forward(m, ref)
            for i, channel in enumerate(sensors):
                with self.subTest(world=b, channel=channel):
                    start = m.sensor_adr[i]
                    sl = slice(start, start + m.sensor_dim[i])
                    np.testing.assert_allclose(
                        actual[b, sl], ref.sensordata[sl], rtol=1e-4, atol=4e-4
                    )

    def _compare(self, channels: str, *, limits: bool = False) -> None:
        m = mujoco.MjModel.from_xml_string(_SCENE.format(channels=channels))
        ref = mujoco.MjData(m)
        model = mjw.put_model(m, device=_DEVICE)
        d = mjw.make_data(model, nworld=3)
        rng = np.random.default_rng(513)
        expected = []
        for b in range(d.nworld):
            ref.qpos[:] = m.qpos0
            mujoco.mj_integratePos(m, ref.qpos, rng.normal(size=m.nv), 0.4)
            ref.qpos[0] = ([0.2, 1.01, -1.01] if limits else [0.2, 0.6, -0.4])[b]
            ref.qvel[:] = rng.normal(size=m.nv)
            ref.ctrl[0] = 0.23
            ref.time = 0.25 * b
            ref.xfrc_applied[2] = rng.normal(size=6)
            for name in ("qpos", "qvel", "ctrl", "xfrc_applied"):
                dst = getattr(d, name)[b]
                dst.copy_(dst.new_tensor(getattr(ref, name)))
            d.time[b] = ref.time
            mujoco.mj_forward(m, ref)
            expected.append(ref.sensordata.copy())
        mjw.forward(model, d)
        self.assertEqual(d.sensordata.device, model.device)
        actual = d.sensordata.cpu().numpy()
        for i in range(m.nsensor):
            start, length = m.sensor_adr[i], m.sensor_dim[i]
            part = slice(start, start + length)
            with self.subTest(sensor=mujoco.mjtSensor(int(m.sensor_type[i])).name):
                np.testing.assert_allclose(
                    actual[:, part], np.array(expected)[:, part], rtol=1e-4, atol=1e-4
                )

    def test_motion_and_force(self) -> None:
        self._compare("""
            <clock/><jointpos joint="motor" cutoff=".3"/><jointvel joint="motor"/>
            <ballquat joint="wrist"/><ballangvel joint="wrist"/>
            <actuatorpos actuator="u"/><actuatorvel actuator="u"/>
            <actuatorfrc actuator="u"/><jointactuatorfrc joint="motor"/>
            <accelerometer site="imu"/><velocimeter site="imu"/><gyro site="imu"/>
            <magnetometer site="imu"/><force site="origin"/><torque site="origin"/>
            <subtreecom body="base"/><subtreelinvel body="base"/><subtreeangmom body="base"/>
        """)

    def test_relative_frames(self) -> None:
        self._compare("""
            <framepos objtype="site" objname="imu" reftype="body" refname="base"/>
            <framequat objtype="geom" objname="link" reftype="site" refname="origin"/>
            <framexaxis objtype="xbody" objname="arm"/>
            <frameyaxis objtype="camera" objname="cam"/>
            <framezaxis objtype="site" objname="imu"/>
            <framelinvel objtype="body" objname="arm" reftype="site" refname="origin"/>
            <frameangvel objtype="site" objname="imu" reftype="site" refname="origin"/>
            <framelinacc objtype="site" objname="imu"/>
            <frameangacc objtype="site" objname="imu"/>
        """)

    def test_geometry(self) -> None:
        self._compare("""
            <camprojection site="imu" camera="cam"/>
            <rangefinder site="origin"/>
            <distance geom1="ball" geom2="floor" cutoff="3"/>
            <normal geom1="floor" geom2="ball" cutoff="3"/>
            <fromto geom1="ball" geom2="floor" cutoff="3"/>
            <distance body1="base" geom2="floor" cutoff=".1"/>
            <insidesite site="imu" objtype="site" objname="imu"/>
            <insidesite site="origin" objtype="site" objname="imu"/>
        """)

    def test_energy_limits_and_tendons(self) -> None:
        self._compare(
            """
            <e_kinetic/><e_potential/>
            <jointlimitpos joint="motor"/><jointlimitvel joint="motor"/>
            <tendonpos tendon="spool"/><tendonvel tendon="spool"/>
            """,
            limits=True,
        )

    def test_no_silent_placeholder(self) -> None:
        m = mujoco.MjModel.from_xml_string(
            _SCENE.format(channels='<user dim="1" needstage="pos"/>')
        )
        with self.assertRaisesRegex(NotImplementedError, "USER"):
            mjw.put_model(m, device=_DEVICE)
