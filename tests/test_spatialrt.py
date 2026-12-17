"""Guard depth conventions, calibration and the independent state of each world."""

import os
import unittest

import torch

from mjwarp_ascend.environments import EnvConfig, VisualEnv
from mjwarp_ascend.rendering.spatialrt import link_poses, plate
from mjwarp_ascend.rendering.spatialrt.mesh import workcell_mesh

DEVICE = os.getenv("MJW_TEST_DEVICE", "cpu")


class WorkcellTest(unittest.TestCase):
    def test_plate_and_mesh(self):
        for name in ("main", "side"):
            rgb, z = plate(name, 128)
            self.assertEqual(rgb.dtype, torch.uint8)
            self.assertTrue((z > 0).all())
            self.assertGreater(rgb.float().std().item(), 20.0)
        p, n, c, links, f = workcell_mesh()
        self.assertEqual(p.shape, n.shape)
        self.assertEqual(c.shape, (len(p), 4))
        self.assertEqual(set(links), set(range(4)))
        self.assertTrue(f.min() >= 0 and f.max() < len(p))
        self.assertLessEqual(len(f), 1024)

    def test_coordinates(self):
        positions = torch.tensor([[[1.0, 2.0, 3.0]] * 4])
        q = torch.zeros((1, 12))
        q[0, 8:] = torch.tensor([0.5, 0.5, 0.5, 0.5])
        t = link_poses(positions, q, torch.arange(4))
        torch.testing.assert_close(
            t[0, 3], torch.tensor([-100.0, 200.0, 300.0, 0.5, -0.5, -0.5, 0.5])
        )
        torch.testing.assert_close(t[0, 0, 3:], torch.tensor([0.0, 0.0, 0.0, 1.0]))

    @unittest.skipUnless(
        DEVICE.startswith("npu") and os.getenv("MJW_SPATIALRT_TEST") == "1",
        "requires native SpatialRT",
    )
    def test_rgbd_projection(self):
        env = VisualEnv(
            EnvConfig(
                task="grasp",
                device=DEVICE,
                backend="spatialrt",
                views=("main", "side"),
                worlds=3,
                size=128,
                randomize=False,
            )
        )
        data = env.data
        data.qpos[:, 5:7] = data.qpos.new_tensor([[-0.080, -0.060], [0.055, 0.01], [0.092, 0.087]])
        a = env.render()
        self.assertTrue(torch.isfinite(a.depth).all())
        self.assertTrue((a.depth > 0).all())
        self.assertTrue((a.geom_id == -1).all())
        # A ray through the centre of a sphere hits the near surface one radius earlier.
        rel = data.qpos[:, None, 5:8] - a.eye
        local = (rel[..., None] * a.axes).sum(-2)
        distance = rel.square().sum(-1).sqrt()
        expected = -local[..., 2] * (1 - 0.04 / distance)
        uv = local[..., :2] / (-local[..., 2:])
        step = env.camera._rays[:, 0, 1, 0] - env.camera._rays[:, 0, 0, 0]
        uv = uv / step[None, :, None]
        for b in range(3):
            for v in range(2):
                x = int(64 + uv[b, v, 0].item())
                y = int(64 - uv[b, v, 1].item())
                if (b, v) == (0, 1):
                    # The near pad crosses this sightline. Solve the front face x=0.102 m.
                    # This guards actual mutual occlusion, not just object positioning.
                    ray = env.camera._rays[v, y, x]
                    dx = (a.axes[b, v, 0] * ray).sum().item()
                    surface = (0.102 - 0.54) / dx
                    self.assertLess(abs(a.depth[b, v, y, x].item() - surface), 0.003)
                    self.assertLess(a.depth[b, v, y, x].item(), expected[b, v].item() - 0.10)
                    continue
                self.assertLess(abs(a.depth[b, v, y, x].item() - expected[b, v].item()), 0.007)
                self.assertGreater(a.rgb[b, v, 0, y, x].item(), a.rgb[b, v, 2, y, x].item() + 30)
        data.qpos[0, 5] += 0.09
        data.qpos[0, 6] += 0.06
        b = env.render()
        torch.testing.assert_close(a.depth[1:], b.depth[1:], atol=0.0006, rtol=0)
        self.assertTrue(((a.depth[0] - b.depth[0]).abs().flatten(1).amax(1) > 0.025).all())
