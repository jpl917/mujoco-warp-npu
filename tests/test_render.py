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
