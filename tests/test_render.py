"""Cross-check pixel geometry against MuJoCo's CPU ray queries."""

from __future__ import annotations

import os
import unittest

import mujoco
import numpy as np
import torch

from mjwarp_ascend import forward, make_data, put_model
from mjwarp_ascend.render import Camera

_DEVICE = os.environ.get("MJW_TEST_DEVICE", "cpu")
_SCENE = """
<mujoco>
  <default>
    <geom contype="0" conaffinity="0"/>
  </default>
  <worldbody>
    <geom type="plane" size="0 0 .1"/>
    <geom type="box" pos="-.95 0 .5" size=".35 .45 .28" euler="5 10 15"/>
    <geom type="capsule" pos=".87 0 .5" size=".24 .4" euler="40 0 -8"/>
    <body pos="0 0 .6">
      <joint type="slide" axis="0 1 0"/>
      <geom type="sphere" size=".31" rgba="1 0 0 1"/>
    </body>
    <body pos="0 0 3">
      <joint type="slide" axis="1 0 0"/>
      <geom type="sphere" size=".1" rgba="0 0 0 0"/>
      <camera name="eye" fovy="60"/>
      <camera name="sky" quat="0 1 0 0"/>
    </body>
  </worldbody>
</mujoco>
"""


class RenderTest(unittest.TestCase):
    def test_multiview_modes(self) -> None:
        xml = """
        <mujoco>
          <default><geom contype="0" conaffinity="0"/></default>
          <worldbody>
            <geom type="plane" size="0 0 .1"/>
            <camera name="aim" mode="targetbody" target="base" pos="1.5 .2 3"/>
            <camera name="center" mode="targetbodycom" target="base" pos="-1.5 .5 3"/>
            <camera name="ortho" pos="0 0 4" fovy="3"/>
            <camera name="lens" pos="0 0 3" resolution="8 6" sensorsize="8 6"
                    focal="7 6" principal="0.2 -.1"/>
            <body name="base" pos=".2 .1 1">
              <camera name="follow" mode="track" pos="0 0 2"/>
              <camera name="mass" mode="trackcom" pos="0 0 2"/>
              <freejoint/>
              <geom type="sphere" size=".3" pos=".2 0 .1" mass="1"/>
              <body pos="-.4 .2 .2">
                <joint type="slide" axis="1 0 0"/>
                <geom type="sphere" size=".25" mass=".7"/>
              </body>
            </body>
          </worldbody>
        </mujoco>
        """
        m = mujoco.MjModel.from_xml_string(xml)
        if hasattr(m, "cam_projection"):
            m.cam_projection[2] = 1
        else:
            m.cam_orthographic[2] = 1
        model = put_model(m, device=_DEVICE)
        d = make_data(model, nworld=2)
        d.qpos[1] = d.qpos.new_tensor([0.1, -0.2, 0.8, 0.8, 0, 0.6, 0, 0.2])
        forward(model, d)
        names = ["aim", "center", "ortho", "lens", "follow", "mass"]
        image = Camera(m, names, 8, 6, device=_DEVICE).render(d)
        self.assertEqual(image.rgb.shape, (2, 6, 6, 8, 3))
        expected = np.empty((2, 6, 6, 8))
        ref = mujoco.MjData(m)
        for b, state in enumerate(d.qpos.cpu().numpy()):
            ref.qpos[:] = state
            mujoco.mj_forward(m, ref)
            for cid in range(m.ncam):
                axes = ref.cam_xmat[cid].reshape(3, 3)
                for row in range(6):
                    for col in range(8):
                        x, y = col - 3.5, 2.5 - row
                        origin = ref.cam_xpos[cid].copy()
                        if cid == 2:
                            origin += axes @ np.array([0.5 * x, 0.5 * y, 0.0])
                            x, y = 0.0, 0.0
                        elif cid == 3:
                            x, y = (x + 0.2) / 7, (y + 0.1) / 6
                        else:
                            scale = 2 * np.tan(np.deg2rad(m.cam_fovy[cid] / 2)) / 6
                            x, y = x * scale, y * scale
                        ray = axes @ np.array([x, y, -1])
                        distance = mujoco.mj_ray(
                            m, ref, origin, ray, None, True, -1, np.empty(1, np.int32)
                        )
                        expected[b, cid, row, col] = max(0, distance)
        np.testing.assert_allclose(image.depth.cpu().numpy(), expected, rtol=5e-5, atol=5e-5)

    def test_mesh_cylinder_ellipsoid(self) -> None:
        xml = """
        <mujoco>
          <asset>
            <mesh name="pyramid"
                  vertex="-.35 -.35 0 .35 -.35 0 .35 .35 0 -.35 .35 0 0 0 .7"/>
          </asset>
          <default><geom contype="0" conaffinity="0"/></default>
          <worldbody>
            <camera name="eye" pos="0 0 3" fovy="55"/>
            <geom type="cylinder" size=".4 .3" euler="40 20 5" pos="-1 0 .5"/>
            <geom type="ellipsoid" size=".28 .42 .5" pos="1 0 .5"/>
            <body pos="0 0 .5">
              <joint type="hinge"/>
              <geom type="mesh" mesh="pyramid"/>
            </body>
          </worldbody>
        </mujoco>
        """
        m = mujoco.MjModel.from_xml_string(xml)
        model = put_model(m, device=_DEVICE)
        d = make_data(model, nworld=2)
        d.qpos[1, 0] = 0.62
        forward(model, d)
        image = Camera(m, "eye", 22, 14, device=_DEVICE).render(d)
        ref = mujoco.MjData(m)
        pixel_size = 2.0 * np.tan(np.deg2rad(27.5)) / 14
        distances = np.empty((2, 14, 22))
        ids = np.full_like(distances, -1, dtype=np.int32)
        for b, state in enumerate(d.qpos.cpu().numpy()):
            ref.qpos[:] = state
            mujoco.mj_forward(m, ref)
            for row in range(14):
                for col in range(22):
                    ray = np.array([(col - 10.5) * pixel_size, (6.5 - row) * pixel_size, -1])
                    dist = mujoco.mj_ray(
                        m, ref, ref.cam_xpos[0], ray, None, True, -1, ids[b, row, col : col + 1]
                    )
                    distances[b, row, col] = max(0, dist)
        self.assertEqual(set(np.unique(ids)), {-1, 0, 1, 2})
        np.testing.assert_array_equal(image.geom_id.cpu().numpy(), ids)
        np.testing.assert_allclose(image.depth.cpu().numpy(), distances, rtol=5e-5, atol=5e-5)

    def test_moving_camera_and_geoms(self) -> None:
        m = mujoco.MjModel.from_xml_string(_SCENE)
        model = put_model(m, device=_DEVICE)
        d = make_data(model, nworld=2)
        d.qpos[1] = d.qpos.new_tensor([0.82, 0.3])
        forward(model, d)
        width, height = 17, 13
        camera = Camera(m, "eye", width, height, device=_DEVICE)
        image = camera.render(d)
        self.assertEqual(image.rgb.shape, (2, height, width, 3))
        self.assertEqual(image.rgb.dtype, torch.uint8)
        self.assertEqual(image.depth.device, model.device)
        self.assertEqual(image.rgb[0, height // 2, width // 2].tolist(), [255, 0, 0])

        ref = mujoco.MjData(m)
        pixel_size = 2.0 * np.tan(np.pi / 6.0) / height
        distances = np.empty((2, height, width))
        ids = np.empty((2, height, width), dtype=np.int32)
        for b, state in enumerate(d.qpos.cpu().numpy()):
            ref.qpos[:] = state
            mujoco.mj_forward(m, ref)
            for row in range(height):
                for col in range(width):
                    ray = np.array(
                        [(col - width // 2) * pixel_size, (height // 2 - row) * pixel_size, -1]
                    )
                    distances[b, row, col] = mujoco.mj_ray(
                        m, ref, ref.cam_xpos[0], ray, None, True, 2, ids[b, row, col : col + 1]
                    )
        self.assertEqual(set(np.unique(ids)), {0, 1, 2, 3})
        np.testing.assert_array_equal(image.geom_id.cpu().numpy(), ids)
        np.testing.assert_allclose(image.depth.cpu().numpy(), distances, rtol=5e-5, atol=5e-5)
        sky = Camera(m, "sky", 1, 1, device=_DEVICE).render(d)
        self.assertEqual(sky.geom_id.flatten().tolist(), [-1, -1])
        self.assertEqual(sky.depth.flatten().tolist(), [0.0, 0.0])
        self.assertEqual(sky.rgb.sum().item(), 0)

    def test_unknown_camera(self) -> None:
        m = mujoco.MjModel.from_xml_string(_SCENE)
        with self.assertRaisesRegex(ValueError, "unknown camera"):
            Camera(m, "missing", 8, 8, device=_DEVICE)
