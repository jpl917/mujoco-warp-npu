"""Image parity, calibrated observations, edge cases and graph replay."""

import os
import unittest

import mujoco
import torch

import mjwarp_ascend as sim
from mjwarp_ascend.rendering.graph import CameraGraph
from mjwarp_ascend.rendering.observations import Imager
from mjwarp_ascend.rendering.poses import refresh_poses

DEVICE = os.getenv("MJW_TEST_DEVICE", "cpu")

SCENE = """<mujoco>
<worldbody>
<camera name="wide" pos="0 0 1.7" fovy="65"/>
<camera name="zoom" pos=".21 .16 2" fovy="44"/>
<geom type="plane" size="0 0 .1"/>
<body pos=".12 -.04 .35"><freejoint/>
<geom type="sphere" size=".17" rgba=".9 .2 .1 1"/>
<geom type="box" size=".15 .11 .13" pos="-.6 .1 0" euler="14 33 12"/>
</body>
</worldbody></mujoco>"""

MESH = """<mujoco><asset>
<texture name="tex" type="2d" builtin="checker" rgb1="1 0 0" rgb2="0 1 0" width="8" height="8"/>
<material name="mat" texture="tex"/>
<mesh name="pyramid" vertex="-.5 -.5 0  .5 -.5 0  .5 .5 0  -.5 .5 0  0 0 .62"
 face="0 2 1 0 3 2 0 1 4 1 2 4 2 3 4 3 0 4"
 texcoord="0 0 1 0 1 1 0 1 .5 .5"/>
</asset>
<worldbody><camera name="eye" pos="0 0 1.6"/>
<geom type="plane" size="0 0 .1" material="mat" contype="0"/>
<body pos="-.1 0 .1"><freejoint/><geom type="mesh" mesh="pyramid" material="mat"/></body>
</worldbody></mujoco>"""


def setup(xml):
    host = mujoco.MjModel.from_xml_string(xml)
    model = sim.put_model(host, device=DEVICE)
    data = sim.make_data(model, 3)
    data.qpos[:, 0].add_(data.qpos.new_tensor([0.015, -0.055, 0.13]))
    refresh_poses(model, data)
    return host, model, data


class VisionTest(unittest.TestCase):
    def test_calibration_and_tiling(self):
        h, m, d = setup(SCENE)
        camera = Imager(h, ["wide", "zoom"], 27, 21, device=DEVICE, tile_pixels=512)
        result = camera.capture(d)
        original = sim.Camera(h, ["wide", "zoom"], 27, 21, device=DEVICE).render(d)
        torch.testing.assert_close(result.rgb.permute(0, 1, 3, 4, 2), original.rgb)
        torch.testing.assert_close(result.depth, original.depth)
        torch.testing.assert_close(result.geom_id, original.geom_id)
        labels = result.labels(camera.instances)
        self.assertTrue(torch.equal(labels, (result.geom_id > 0).int()))
        points = camera.points(result)
        normal = camera.normals(result)
        ground = labels == 0
        self.assertLess(points[..., 2][ground].abs().max().item(), 2e-5)
        self.assertGreater(normal[0, 0, 2, 2, 2].item(), 0.999)
        self.assertEqual(tuple(result.rgbd().shape), (3, 8, 21, 27))
        old = d.xmat.clone()
        sim.forward(m, d)
        torch.testing.assert_close(old, d.xmat)

    def test_raster_texture(self):
        h, _, d = setup(MESH)
        reference = Imager(h, "eye", 37, 35, device=DEVICE).capture(d)
        out = Imager(h, "eye", 37, 35, device=DEVICE, backend="raster").capture(d)
        torch.testing.assert_close(out.depth, reference.depth, atol=3e-5, rtol=2e-5)
        torch.testing.assert_close(out.geom_id, reference.geom_id)
        self.assertEqual(out.rgb[:, :, 2].max().item(), 0)
        for i in (0, 1):
            self.assertGreater((out.rgb[:, :, i].bool() & (out.geom_id == 1)).sum().item(), 10)

    def test_depth_compositing(self):
        h, _, d = setup(SCENE)
        camera = Imager(h, "wide", 31, 31, device=DEVICE)
        frame = camera.capture(d)

        def layer(z):
            return sim.GaussianLayer(
                camera,
                d.qpos.new_tensor([[0, 0, z], [0, 0, z - 0.1]]),
                d.qpos.new_full((2, 3), 0.05),
                d.qpos.new_tensor([[1, 0, 0, 0], [1, 0, 0, 0]]),
                d.qpos.new_tensor([0.5, 1.0]),
                d.qpos.new_tensor([[1, 0, 0], [0, 1, 0]]),
            )

        torch.testing.assert_close(layer(-1.0).composite(frame), frame.rgb)
        front = layer(1.0).composite(frame)
        center = front[0, 0, :, 15, 15].float()
        torch.testing.assert_close(center, center.new_tensor([128, 127, 0]), atol=1, rtol=0)

    def test_validation(self):
        h, _, d = setup(SCENE)
        camera = Imager(h, "wide", 19, 19, device=DEVICE)
        with self.assertRaises(ValueError):
            camera.capture(d, camera.appearance(2))
        with self.assertRaises(ValueError):
            Imager(h, "wide", 8, 8, device=DEVICE, backend="missing")

    @unittest.skipUnless(DEVICE.startswith("npu"), "requires Ascend with triton-ascend")
    def test_fused_and_graph(self):
        h, m, d = setup(SCENE)
        cameras = ["wide", "zoom"]
        ref = Imager(h, cameras, 33, 27, device=DEVICE)
        fast = Imager(h, cameras, 33, 27, device=DEVICE, backend="triton")
        style = fast.appearance(3)
        graph = CameraGraph(m, d, fast, style)
        for x in (0.03, -0.11):
            d.qpos[:, 0].add_(x)
            style.tint.mul_(0.89)
            style.translation[:, 0, 1].fill_(x)
            frame = graph.replay()
            other = ref.capture(d, style)
            torch.testing.assert_close(frame.geom_id, other.geom_id)
            torch.testing.assert_close(frame.depth, other.depth, rtol=1.0e-4, atol=2.0e-5)
            self.assertLessEqual((frame.rgb.float() - other.rgb.float()).abs().max().item(), 1)
            torch.testing.assert_close(frame.depth, fast.capture(d, style).depth)
