"""Regression coverage for Panda geometry, action targets and camera transforms."""

import os
import unittest

import mujoco
import numpy as np
import torch

from mjwarp_ascend.environments import EnvConfig, VisualEnv
from mjwarp_ascend.panda import INSTRUCTIONS, PandaEnv
from mjwarp_ascend.panda.camera import LINKS, LightField, camera_angles, chunks, orientation
from mjwarp_ascend.panda.workcell import ROOT, paths

DEVICE = os.getenv("MJW_TEST_DEVICE", "cpu")


class PandaTest(unittest.TestCase):
    def test_geometry(self):
        names = []
        for group, (p, n, c, ids, f) in chunks():
            names.extend(group)
            self.assertLessEqual(len(f), 1024)
            self.assertTrue(f.min() >= 0 and f.max() < len(p))
            self.assertEqual(set(ids), set(range(len(group))))
            for a in (p, n, c):
                self.assertTrue(np.isfinite(a).all())
        self.assertEqual(tuple(names), LINKS)
        with np.load(ROOT / "lab.npz") as probe:
            self.assertGreater(probe["rgb"].std(), 10.0)
            self.assertTrue((probe["radial_cm"] > 0).all())

    def test_camera_poles(self):
        axes = torch.tensor(
            [
                np.diag(a).tolist()
                for a in ((1.0, -1.0, -1.0), (-1.0, 1.0, -1.0), (-1.0, -1.0, 1.0), (1.0, 1.0, 1.0))
            ]
        )
        torch.testing.assert_close(orientation(axes).abs(), torch.eye(4))
        angles = camera_angles(torch.zeros(4, 3), axes)
        self.assertTrue(torch.isfinite(angles).all())
        torch.testing.assert_close(angles[:, 3], torch.tensor([90.0, 90.0, -90.0, -90.0]))

    def test_all_expert_paths_in_reference_mujoco(self):
        model = mujoco.MjModel.from_xml_path(str(ROOT / "panda.xml"))
        self.assertEqual((model.nq, model.nv, model.nu), (30, 27, 9))
        self.assertEqual(len(set(INSTRUCTIONS)), 6)
        self.assertEqual(paths().shape, (18, 400, 8))
        for i, path in enumerate(paths()):
            d = mujoco.MjData(model)
            d.qpos[:7] = paths()[1, 0, :7]
            d.qpos[7:9] = 0.039
            obj = i // 3 % 3
            d.qpos[10::7] = np.roll([-0.155, 0, 0.155], obj - i % 3)
            objects = d.qpos[9:].reshape(3, 7)
            initial = objects.copy()
            for k, a in enumerate(path):
                d.ctrl[:8] = a
                d.ctrl[8] = a[7]
                mujoco.mj_step(model, d, 5)
                if k == 218:
                    self.assertGreater(objects[obj, 2], 0.125, i)
            if i < 9:
                self.assertGreater(objects[obj, 2], 0.125, i)
            else:
                self.assertAlmostEqual(objects[obj, 0], 0.625, delta=0.05)
                self.assertLess(objects[obj, 2], 0.07)
                self.assertGreater(d.qpos[7], 0.036)
            others = np.arange(3) != obj
            np.testing.assert_allclose(objects[others, :3], initial[others, :3], atol=0.012)


@unittest.skipUnless(
    DEVICE.startswith("npu") and os.getenv("MJW_SPATIALRT_TEST") == "1", "requires SpatialRT on NPU"
)
class ModeBTest(unittest.TestCase):
    def test_panda(self):
        with PandaEnv(3, DEVICE, graph=False) as env:
            with self.assertRaises(ValueError):
                env.reset([0, 1, 6])
            cam = LightField(env, ("main", "wrist", "free"), 64)
            with self.assertRaises(ValueError):
                cam.set_view([0] * 3, [0] * 3)
            before = env.data.qpos.clone()
            f = cam.capture()
            self.assertEqual(f.rgb.shape, (3, 3, 3, 64, 64))
            self.assertTrue((torch.isfinite(f.depth) & (f.depth > 0)).all())
            torch.testing.assert_close(before, env.data.qpos)
            env.data.qpos[:, 0] += 0.25
            cam.set_view((0.38, 0, 0.8), (0.38, 0, 0))
            g = cam.capture()
            torch.testing.assert_close(f.eye[:, 0], g.eye[:, 0])
            for v in [1, 2]:
                self.assertFalse(torch.equal(f.eye[:, v], g.eye[:, v]))
                self.assertFalse(torch.equal(f.rgb[:, v], g.rgb[:, v]))

    def test_legacy_grasp(self):
        env = VisualEnv(
            EnvConfig(
                task="grasp",
                device=DEVICE,
                worlds=2,
                backend="lightfield",
                views=("wrist", "free"),
                size=64,
                graph=False,
            )
        )
        self.assertEqual(env.observe().rgb.shape, (2, 6, 64, 64))
        self.assertTrue((env.render().depth > 0).all())
