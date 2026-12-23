"""Guard pose updates, output lifetime and native graph parity on Ascend."""

import os
import unittest
from unittest.mock import patch

import torch

from mjwarp_ascend.panda import PandaEnv
from mjwarp_ascend.panda.camera import LightField
from mjwarp_ascend.panda.live import LiveCamera

DEVICE = os.environ.get("MJW_TEST_DEVICE", "cpu")


@unittest.skipUnless(
    DEVICE.startswith("npu") and os.getenv("MJW_SPATIALRT_TEST") == "1", "needs SpatialRT and NPU"
)
class CameraGraphTests(unittest.TestCase):
    def test_guard(self):
        with PandaEnv(1, DEVICE, graph=False) as env:
            with self.assertRaisesRegex(ValueError, "512"):
                LightField(env, size=528)
            with (
                patch.dict(os.environ, TASK_QUEUE_ENABLE="1"),
                self.assertRaisesRegex(ValueError, "TASK_QUEUE_ENABLE"),
            ):
                LiveCamera(env)

    @unittest.skipUnless(
        os.getenv("TASK_QUEUE_ENABLE") == "0", "requires synchronous host dispatch"
    )
    def test_replay(self):
        for size, worlds, tex in [(128, 3, False), (256, 2, True), (384, 1, True), (512, 1, True)]:
            with self.subTest(size=size), PandaEnv(worlds, DEVICE, graph=False) as env:
                args = dict(views=("free", "wrist"), size=size, textured=tex)
                ref = LightField(env, **args)
                with LiveCamera(env, **args) as cam:
                    first = cam.capture()
                    eye = first.eye.clone()
                    color = first.rgb.clone()
                    env.data.qpos[:, 0] += 0.25
                    env.data.qpos[:, 23] += 0.05
                    for c in (cam, ref):
                        c.set_view((0.95, -0.67, 0.49), (0.51, -0.1, 0.14))
                    q = env.data.qpos.clone()
                    result = cam.capture()
                    expected = ref.capture()
                    self.assertEqual(first.rgb.data_ptr(), result.rgb.data_ptr())
                    for key in ("rgb", "depth", "eye", "axes"):
                        torch.testing.assert_close(
                            getattr(result, key), getattr(expected, key), rtol=0, atol=0
                        )
                    self.assertTrue(torch.equal(q, env.data.qpos))
                    for j in range(2):
                        self.assertFalse(torch.equal(result.eye[:, j], eye[:, j]))
                        self.assertFalse(torch.equal(result.rgb[:, j], color[:, j]))
                    with (
                        torch.npu.stream(torch.npu.Stream()),
                        self.assertRaisesRegex(RuntimeError, "stream"),
                    ):
                        cam.capture()
                    env.reset()
                    torch.testing.assert_close(cam.capture().depth, ref.capture().depth)
                cam.close()
                with self.assertRaisesRegex(RuntimeError, "closed"):
                    cam.capture()

    @unittest.skipUnless(
        os.getenv("TASK_QUEUE_ENABLE") == "0", "requires synchronous host dispatch"
    )
    def test_rgb_only(self):
        with PandaEnv(2, DEVICE, graph=False) as env:
            settings = dict(views=("free", "wrist"), textured=True)
            ref = LightField(env, **settings)
            with LiveCamera(env, **settings, rgb_only=True) as cam:
                for delta in (0.0, 0.25):
                    env.data.qpos[:, 0] += delta
                    expected = ref.capture().rgb
                    rgb = cam.capture()
                    self.assertEqual(rgb.device, env.device)
                    self.assertEqual(rgb.shape, (2, 2, 3, 384, 384))
                    self.assertEqual(rgb.dtype, torch.uint8)
                    torch.testing.assert_close(rgb, expected, rtol=0, atol=0)
                    torch.testing.assert_close(ref.capture(rgb_only=True), expected, rtol=0, atol=0)
