"""Training invariants, vectorized reset, real contact and observation isolation."""

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from mjwarp_ascend.environments import EnvConfig, VisualEnv
from mjwarp_ascend.training import PPO, PPOConfig
from mjwarp_ascend.training.cli import _parser
from mjwarp_ascend.training.demonstrations import grasp_teacher
from mjwarp_ascend.training.ppo import advantages
from mjwarp_ascend.training.rgbd_grasp import locate_ball

DEVICE = os.environ.get("MJW_TEST_DEVICE", "cpu")


def make(task="servo", **kwargs):
    return VisualEnv(EnvConfig(task=task, worlds=4, size=24, device=DEVICE, **kwargs))


class TrainingTest(unittest.TestCase):
    def test_image_size(self):
        self.assertEqual(EnvConfig().size, 384)
        self.assertEqual(_parser().parse_args([]).size, 384)
        self.assertEqual(_parser().parse_args(["--size", "64"]).size, 64)

    def test_bootstrap(self):
        reward = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        values = torch.ones_like(reward)
        future = torch.full_like(values, 4.0)
        term = torch.tensor([[True, False], [False, False]])
        timeout = torch.tensor([[False, True], [False, False]])
        actual = advantages(reward, values, future, term, timeout, 0.5, 0.9)
        torch.testing.assert_close(actual, torch.tensor([[0.0, 3.0], [4.0, 5.0]]))
        trace = advantages(reward, values, future, term & False, timeout & False, 0.5, 0.9)
        torch.testing.assert_close(trace[0], torch.tensor([3.8, 5.25]))

    def test_masks_and_observation_isolation(self):
        env = make(substeps=1, camera_stride=2, horizon=4)
        obs = env.observe()
        self.assertEqual(obs.rgb.shape, (4, 3, 24, 24))
        env.age[1] = 3
        action = torch.zeros_like(env.previous)
        action[2, 0] = float("nan")
        tint = env.style.tint.clone()
        result = env.advance(action)
        self.assertEqual(result.terminated.tolist(), [False, False, True, False])
        self.assertEqual(result.truncated.tolist(), [False, True, False, False])
        self.assertTrue(torch.isfinite(result.reward).all())
        self.assertEqual(env.age.tolist(), [1, 0, 0, 1])
        stale = env.observe()
        self.assertFalse(stale.rgb[1:3].bool().any())
        torch.testing.assert_close(stale.rgb[0], obs.rgb[0])
        torch.testing.assert_close(tint[3], env.style.tint[3])
        self.assertFalse(torch.equal(tint[1], env.style.tint[1]))
        self.assertEqual(stale.proprio.shape[1], 7)
        self.assertEqual(stale.privileged.shape[1], 7)
        env.data.mocap_pos[:, 0, 0].add_(0.1)
        torch.testing.assert_close(stale.proprio, env.observe().proprio)
        self.assertFalse(torch.equal(stale.privileged, env.observe().privileged))

    def test_policy_update_and_resume(self):
        torch.manual_seed(73)
        env = make(substeps=1, horizon=2, views=("main", "side"))
        config = PPOConfig(horizon=3, minibatch=6, epochs=1)
        ppo = PPO(env, config)
        before = ppo.model.actor.encoder[0].weight.detach().clone()
        with self.assertRaises(RuntimeError):
            ppo.update()
        ppo.collect()
        with self.assertRaises(RuntimeError):
            ppo.collect()
        stats = ppo.update()
        self.assertTrue(torch.isfinite(torch.stack(list(stats.values()))).all())
        self.assertEqual(ppo.buffer.rgb.dtype, torch.uint8)
        self.assertEqual(ppo.buffer.depth.dtype, torch.float16)
        self.assertFalse(torch.equal(before, ppo.model.actor.encoder[0].weight))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "resume.pt"
            ppo.save(path)
            restored = PPO(env, config)
            restored.initialize_actor(path)
            self.assertEqual(restored.updates, 0)
            torch.testing.assert_close(restored.model.actor.log_std, ppo.model.actor.log_std)
            restored.load(path)
            self.assertEqual(restored.updates, 1)
            for old, new in zip(ppo.model.parameters(), restored.model.parameters(), strict=True):
                torch.testing.assert_close(old, new)
            restored.collect()
            restored.update()
            self.assertEqual(restored.updates, 2)

    def test_navigation_camera(self):
        env = make("navigation", substeps=1)
        old = env.observe()
        act = env.previous.new_ones((4, 2))
        env.advance(act)
        new = env.observe()
        self.assertFalse(torch.equal(old.privileged, new.privileged))
        self.assertFalse(torch.equal(old.depth, new.depth))

    def test_grasp_perception(self):
        env = VisualEnv(
            EnvConfig(task="grasp", worlds=4, size=64, views=("main", "side"), device=DEVICE)
        )
        frame = env.render()
        frame.geom_id.fill_(-1)
        center, valid = locate_ball(env.camera, frame)
        self.assertTrue(valid.all())
        torch.testing.assert_close(center, env.data.qpos[:, 5:8], atol=0.001, rtol=0)
        frame.rgb.zero_()
        _, valid = locate_ball(env.camera, frame)
        self.assertFalse(valid.any())

    def test_grasp_contact(self):
        env = make("grasp", substeps=1)
        d = env.data
        d.qpos[:, 5:7].zero_()
        d.qpos[:, 2] = 0.058
        d.qpos[:, 3:5] = 0.041
        env.age.fill_(400)
        d.time.fill_(0.8)
        act = grasp_teacher(env)
        self.assertTrue((act[:, 3] == 1).all())
        result = env.advance(act)
        self.assertFalse(result.success.any())
        self.assertTrue((d.qfrc_constraint[:, 3:5].abs() > 0).all())
        self.assertTrue(torch.isfinite(result.reward).all())

    def test_input_checks(self):
        with self.assertRaises(ValueError):
            EnvConfig(camera_stride=0)
        with self.assertRaises(ValueError):
            PPOConfig(learning_rate=float("nan"))
        env = make()
        with self.assertRaises(ValueError):
            env.advance(env.previous[:, :1])
        with self.assertRaises(ValueError):
            PPO(env, PPOConfig(minibatch=3))
