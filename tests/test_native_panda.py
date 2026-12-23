"""Validate the fixed-topology Panda backend against the tensor implementation."""

import os
import unittest

import numpy as np
import torch

from mjwarp_ascend.panda import PandaEnv
from mjwarp_ascend.panda.native import parameters

DEVICE = os.environ.get("MJW_TEST_DEVICE", "cpu")


class NativeLayoutTest(unittest.TestCase):
    def test_parameters(self):
        with PandaEnv(1, "cpu", graph=False) as env:
            cfg = parameters(env)
            self.assertEqual(cfg.shape, (512,))
            self.assertEqual(cfg.dtype, np.float32)
            self.assertTrue(np.isfinite(cfg).all())
            self.assertTrue((cfg[440:454] > 0).all())
            with self.assertRaisesRegex(ValueError, "layout"):
                env.model.constraints.pairs.reverse()
                parameters(env)

    def test_cpu_rejected(self):
        with self.assertRaisesRegex(ValueError, "NPU"):
            PandaEnv(1, "cpu", physics="ascendc")


@unittest.skipUnless(
    DEVICE.startswith("npu")
    and os.getenv("MJW_PANDA_TEST") == "1"
    and os.getenv("TASK_QUEUE_ENABLE") == "0",
    "requires the Panda Ascend C library",
)
class NativeControlTest(unittest.TestCase):
    def test_rollout(self):
        with PandaEnv(6, DEVICE, physics="ascendc") as env:
            for _ in range(400):
                ok, bad = env.advance(env.expert())
                self.assertFalse(bad.any().item())
            self.assertTrue(ok.all().item())
            torch.testing.assert_close(
                env.data.time, torch.full_like(env.data.time, 4), atol=1e-4, rtol=0
            )
            env.reset()
            self.assertFalse(env.data.time.any().item())
            action = env.expert()
            action[0, 1] = float("nan")
            _, bad = env.advance(action)
            self.assertEqual(bad.tolist(), [True, False, False, False, False, False])
            self.assertFalse(env.data.invalid().any().item())

    def test_dynamic_inputs(self):
        with PandaEnv(3, DEVICE, physics="ascendc") as fast, PandaEnv(3, DEVICE, graph=True) as ref:
            for env in (fast, ref):
                d = env.data
                d.qpos[:, 11::7] -= 0.0003
                d.qvel[:, 9::6] = 0.025
                d.geom_friction[1, :, 0] = 0.41
                d.qfrc_applied[1, 2] = 0.1
                d.xfrc_applied[2, 14, 0] = 0.25
                d.xfrc_applied[0, 5, 4] = 0.04
                env.advance(env.expert())
            for field, tol in (("qpos", 1e-5), ("qvel", 2e-4)):
                torch.testing.assert_close(
                    getattr(fast.data, field), getattr(ref.data, field), rtol=1e-4, atol=tol
                )
