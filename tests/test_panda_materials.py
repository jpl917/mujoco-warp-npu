"""Color reconstruction, palm clearance and camera visibility regressions."""

import os
import unittest

import mujoco
import numpy as np
import torch

from mjwarp_ascend.panda import PandaEnv
from mjwarp_ascend.panda.camera import LightField
from mjwarp_ascend.panda.materials import ObjectMaterials, sample
from mjwarp_ascend.panda.workcell import ROOT, paths

DEVICE = os.getenv("MJW_TEST_DEVICE", "cpu")


class MaterialTest(unittest.TestCase):
    def test_cube_coordinates(self):
        cube = torch.arange(6 * 4 * 4).view(6, 4, 4, 1).expand(6, 4, 4, 3).contiguous()
        points = torch.tensor([[1.0, -0.25, 0.75], [-1.0, -0.25, 0.75]])
        xyz = torch.cat([points.roll(i, -1) for i in range(3)])
        result = sample(cube, xyz)
        torch.testing.assert_close(result, cube[:, 3, 1])

    def test_cache(self):
        model = mujoco.MjModel.from_xml_path(str(ROOT / "panda.xml"))
        lib = ObjectMaterials(model, "cpu")
        self.assertEqual(tuple(lib.maps.shape), (3, 6, 256, 256, 3))
        self.assertGreater(lib.maps[2].float().std().item(), 0.15)

    def test_clearance(self):
        model = mujoco.MjModel.from_xml_path(str(ROOT / "panda.xml"))
        data = mujoco.MjData(model)
        for index, track in enumerate(paths()):
            data.qpos[:7] = track[114, :7]
            mujoco.mj_forward(model, data)
            hand = data.body("hand")
            lower = hand.xpos[2] + 0.066 * hand.xmat[8]
            top = (0.0522, 0.073, 0.102)[index // 3 % 3]
            self.assertGreater(lower - top, 0.004)
            wrist = data.camera("wrist")
            shift = (data.site("tcp").xpos - wrist.xpos) @ wrist.xmat.reshape(3, 3)
            self.assertLess(shift[2], 0)
            self.assertLess(np.linalg.norm(shift[:2]) / abs(shift[2]), 0.35)

    @unittest.skipUnless(
        DEVICE.startswith("npu") and os.getenv("MJW_SPATIALRT_TEST") == "1", "requires SpatialRT"
    )
    def test_appearance_does_not_change_geometry(self):
        with PandaEnv(2, DEVICE, graph=False) as env:
            a = LightField(env, ("wrist", "main"), 64).capture()
            b = LightField(env, ("wrist", "main"), 64, textured=True).capture()
            torch.testing.assert_close(a.depth, b.depth, rtol=1e-4, atol=1e-4)
            torch.testing.assert_close(a.eye, b.eye)
            self.assertFalse(torch.equal(a.rgb, b.rgb))
