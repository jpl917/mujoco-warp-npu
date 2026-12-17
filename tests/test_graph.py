"""Graph capture must preserve state and observe new device-side inputs."""

import os
import unittest
from pathlib import Path

import mujoco
import torch

import mjwarp_ascend as sim
from mjwarp_ascend.graph import StepGraph

DEVICE = os.getenv("MJW_TEST_DEVICE", "cpu")


class GraphTest(unittest.TestCase):
    @unittest.skipUnless(DEVICE.startswith("npu"), "requires an Ascend NPU")
    def test_replay(self) -> None:
        for scene in ("arm", "slide"):
            with self.subTest(scene=scene):
                path = Path(__file__).parents[1] / "examples" / f"{scene}.xml"
                m = sim.put_model(mujoco.MjModel.from_xml_path(str(path)), device=DEVICE)
                a, b = sim.make_data(m, 16), sim.make_data(m, 16)
                for state in (a, b):
                    state.qvel[:, 0].fill_(0.4)
                graph = StepGraph(m, a)
                torch.testing.assert_close(a.qpos, b.qpos)
                torch.testing.assert_close(a.time, b.time)
                for value in (0.25, -0.4, 0.1):
                    for state in (a, b):
                        if m.nu:
                            state.ctrl.fill_(value)
                        else:
                            state.geom_friction[:, :, 0].fill_(abs(value))
                    graph.replay()
                    sim.step(m, b)
                    torch.testing.assert_close(a.time, b.time)
                    torch.testing.assert_close(a.qpos, b.qpos)
                    torch.testing.assert_close(a.qvel, b.qvel)
                    torch.testing.assert_close(a.qacc, b.qacc)
