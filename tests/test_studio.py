"""Rendering must not alter dynamics or leak visual-only IDs into policy observations."""

import os
import unittest
from dataclasses import replace

import torch

from mjwarp_ascend.environments import EnvConfig, VisualEnv

DEVICE = os.getenv("MJW_TEST_DEVICE", "cpu")


class StudioTest(unittest.TestCase):
    def test_aligned_visual_shells(self):
        for task in ("grasp", "navigation", "servo"):
            with self.subTest(task=task):
                cfg = EnvConfig(
                    device=DEVICE,
                    task=task,
                    worlds=2,
                    views=("main", "side"),
                    size=64,
                    randomize=False,
                )
                torch.manual_seed(17)
                plain = VisualEnv(cfg)
                torch.manual_seed(17)
                studio = VisualEnv(replace(cfg, studio=True))
                before = studio.data.qpos.clone()
                a, b = plain.render(), studio.render()
                self.assertTrue(torch.equal(before, studio.data.qpos))
                self.assertTrue(torch.equal(before, plain.data.qpos))
                self.assertTrue(torch.equal(a.eye, b.eye))
                self.assertEqual(studio.host.ngeom, plain.host.ngeom)
                self.assertEqual(a.rgb.shape, b.rgb.shape)
                self.assertGreater((a.rgb.float() - b.rgb.float()).abs().mean().item(), 12)
                self.assertTrue(torch.isfinite(b.depth).all())
                self.assertTrue(((b.geom_id >= -1) & (b.geom_id < studio.host.ngeom)).all())
                if task == "servo":
                    torch.testing.assert_close(a.depth, b.depth)
                    self.assertTrue(torch.equal(a.geom_id, b.geom_id))
                if task == "navigation":
                    self.assertTrue((b.depth[:, 0] > 0).all())
                action = studio.data.qpos.new_zeros(2, studio.actions)
                plain.advance(action)
                studio.advance(action)
                torch.testing.assert_close(plain.data.qpos, studio.data.qpos)

    def test_changes_follow_poses(self):
        env = VisualEnv(
            EnvConfig(
                device=DEVICE, worlds=2, size=48, task="grasp", views=("wrist", "main"), studio=True
            )
        )
        a = env.render()
        env.data.qpos[0, 0] += 0.06
        b = env.render()
        self.assertFalse(torch.equal(a.rgb[0], b.rgb[0]))
        self.assertTrue(torch.equal(a.rgb[1], b.rgb[1]))
        self.assertTrue(torch.isfinite(env.camera.points(b)).all())

    @unittest.skipUnless(DEVICE.startswith("npu"), "Ascend graph replay")
    def test_graph_inputs(self):
        for task in ("grasp", "navigation", "servo"):
            env = VisualEnv(
                EnvConfig(
                    task=task,
                    device=DEVICE,
                    worlds=4,
                    size=32,
                    backend="triton",
                    graph=True,
                    studio=True,
                )
            )
            old = env.render().rgb.clone()
            env.style.tint.mul_(0.45)
            frame = env.render()
            self.assertFalse(torch.equal(old, frame.rgb))
            expected = env.camera.capture(env.data, env.style)
            torch.testing.assert_close(frame.rgb, expected.rgb, atol=1, rtol=0)
            torch.testing.assert_close(frame.depth, expected.depth)

    @unittest.skipUnless(DEVICE.startswith("npu"), "Ascend graph replay")
    def test_partial_tile(self):
        from mjwarp_ascend.rendering.tiled_graph import TiledCameraGraph

        env = VisualEnv(
            EnvConfig(
                task="navigation", device=DEVICE, worlds=5, size=32, backend="triton", studio=True
            )
        )
        graph = TiledCameraGraph(env.model, env.data, env.camera, env.style, 2)
        for _ in range(2):
            env.reset()
            expected = env.render()
            actual = graph.replay()
            torch.testing.assert_close(actual.rgb, expected.rgb, atol=1, rtol=0)
            torch.testing.assert_close(actual.depth, expected.depth)
            self.assertTrue(torch.equal(actual.geom_id, expected.geom_id))
