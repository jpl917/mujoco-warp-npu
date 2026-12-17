"""Compare world-space ray batches against individual MuJoCo ray queries."""

from __future__ import annotations

import os
import unittest

import mujoco
import numpy as np
import torch

from mjwarp_ascend import forward, make_data, put_model
from mjwarp_ascend.raycast import RayCaster

_DEVICE = os.getenv("MJW_TEST_DEVICE", "cpu")
_SCENE = """
<mujoco>
  <asset>
    <mesh name="pyramid" vertex="-.4 -.4 0 .4 -.4 0 .4 .4 0 -.4 .4 0 0 0 .6"/>
  </asset>
  <default><geom contype="0" conaffinity="0"/></default>
  <worldbody>
    <geom type="plane" size="0 0 .1"/>
    <geom type="box" pos="-1 0 .75" size=".3 .3 .15" group="2" euler="0 30 0"/>
    <geom type="mesh" mesh="pyramid" pos="1 0 .5" group="3"/>
    <geom pos="0 0 1.5" size=".4" rgba="1 1 1 0"/>
    <body pos="0 0 .75">
      <joint type="slide" axis="1 0 0"/>
      <geom size=".25" group="1"/>
    </body>
  </worldbody>
</mujoco>
"""


class RayTest(unittest.TestCase):
    def setUp(self) -> None:
        self.host = mujoco.MjModel.from_xml_string(_SCENE)
        self.m = put_model(self.host, device=_DEVICE)
        self.d = make_data(self.m, nworld=2)
        self.d.qpos[1, 0] = 0.5
        forward(self.m, self.d)

    def test_ray_filters(self) -> None:
        d = self.d
        origins = np.array([[0.0, 0, 3], [-1.0, 0.0, 3], [1.15, 0.03, 3], [0.5, 0, 3], [0.6, 0, 2]])
        directions = np.array([[0.0, 0, -2], [0, 0, -1], [0, 0, -1], [0, 0, -1], [0, 0, 1]])
        p, v = (d.qpos.new_tensor(x).expand(2, -1, -1) for x in (origins, directions))
        for static, groups, exclude in (
            (True, None, -1),
            (False, None, -1),
            (True, [0, 1, 0, 1, 0, 0], -1),
            (True, None, 1),
            (True, None, [[1, -1, 0, -1, -1], [-1, 0, -1, 1, -1]]),
        ):
            with self.subTest(static=static, groups=groups, exclude=exclude):
                caster = RayCaster(self.host, device=_DEVICE, geomgroup=groups, flg_static=static)
                ignored = (
                    exclude
                    if isinstance(exclude, int)
                    else torch.tensor(exclude, device=self.m.device)
                )
                hits = caster.cast(d, p, v, bodyexclude=ignored)
                expected = np.empty((2, 5))
                ids = np.full((2, 5), -1, dtype=np.int32)
                mask = None if groups is None else np.array(groups, dtype=np.uint8)
                ref = mujoco.MjData(self.host)
                for b in range(2):
                    ref.qpos[:] = d.qpos[b].cpu().numpy()
                    mujoco.mj_forward(self.host, ref)
                    for i in range(5):
                        skip = exclude if isinstance(exclude, int) else exclude[b][i]
                        expected[b, i] = mujoco.mj_ray(
                            self.host,
                            ref,
                            origins[i],
                            directions[i],
                            mask,
                            static,
                            skip,
                            ids[b, i : i + 1],
                        )
                np.testing.assert_array_equal(hits.geom_id.cpu(), ids)
                np.testing.assert_allclose(hits.distance.cpu(), expected, rtol=1e-5, atol=1e-5)
                normals = hits.normal.cpu().numpy()
                np.testing.assert_allclose(np.linalg.norm(normals, axis=-1), ids >= 0, atol=1e-5)
                if groups is None and static and exclude == -1:
                    np.testing.assert_allclose(normals[0, 1], [0.5, 0, np.sqrt(0.75)], atol=2e-5)
                    np.testing.assert_allclose(normals[0, 0], [0, 0, 1], atol=2e-5)

    def test_shape_validation_and_no_hits(self) -> None:
        caster = RayCaster(self.host, device=_DEVICE)
        rays = self.d.qpos.new_zeros((2, 3, 3))
        result = caster.cast(self.d, rays, rays)
        np.testing.assert_array_equal(result.distance.cpu(), -np.ones((2, 3)))
        np.testing.assert_array_equal(result.geom_id.cpu(), -np.ones((2, 3)))
        np.testing.assert_array_equal(result.normal.cpu(), np.zeros((2, 3, 3)))
        self.assertEqual(caster.cast(self.d, rays[:, :0], rays[:, :0]).distance.shape, (2, 0))
        with self.assertRaises(ValueError):
            caster.cast(self.d, rays, rays[0])
        with self.assertRaises(ValueError):
            caster.cast(self.d, rays, rays, bodyexclude=rays)
        with self.assertRaises(ValueError):
            RayCaster(self.host, device=_DEVICE, geomgroup=[1, 0, 1])
