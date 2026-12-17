"""End-to-end rollout, state semantics and validation tests."""

from __future__ import annotations

import os
import unittest
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
import torch

import mjwarp_ascend as sim
from mjwarp_ascend.linear import solve_spd
from mjwarp_ascend.model import resolve_device

DEVICE = os.getenv("MJW_TEST_DEVICE", "cpu")
SCENES = Path(__file__).resolve().parents[1] / "examples"


def load(name: str) -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_path(str(SCENES / f"{name}.xml"))


class StepTest(unittest.TestCase):
    def test_reference_rollout(self) -> None:
        for name, steps in (("arm", 64), ("slide", 12)):
            with self.subTest(scene=name):
                host = load(name)
                m = sim.put_model(host, device=DEVICE)
                d = sim.make_data(m, nworld=4)
                if m.nu:
                    d.ctrl.copy_(d.ctrl.new_tensor([[0.2, -0.1], [-0.7, 0.5], [1.5, 0], [0, 0]]))
                    d.qpos[:, 0].fill_(0.36)
                    d.qfrc_applied[:, 1].fill_(0.1)
                    d.xfrc_applied[:, 2, 0].fill_(0.4)
                    d.xfrc_applied[:, 2, 4].fill_(0.1)
                else:
                    d.qvel[:, 0].fill_(0.8)
                    d.geom_friction[:, :, 0].copy_(d.qpos.new_tensor([[0.25], [0.4], [0.7], [1.0]]))
                expected = []
                for world in range(d.nworld):
                    ref = mujoco.MjData(host)
                    host.geom_friction[:] = d.geom_friction[world].cpu().numpy()
                    for field in ("qpos", "qvel", "ctrl", "qfrc_applied", "xfrc_applied"):
                        getattr(ref, field)[:] = getattr(d, field)[world].cpu().numpy()
                    mujoco.mj_step(host, ref, nstep=steps)
                    expected.append(np.concatenate((ref.qpos, ref.qvel)))
                pointer = d.qpos.data_ptr()
                with (
                    patch("mujoco.mj_step", side_effect=AssertionError),
                    patch("mujoco.mj_forward", side_effect=AssertionError),
                ):
                    sim.step(m, d, nstep=steps)
                self.assertEqual(d.qpos.data_ptr(), pointer)
                self.assertEqual(d.qvel.device, m.device)
                self.assertFalse(d.invalid().any().item())
                actual = torch.cat((d.qpos, d.qvel), -1).cpu().numpy()
                np.testing.assert_allclose(actual, expected, atol=3e-5, rtol=2e-4)
                np.testing.assert_allclose(d.time.cpu(), steps * m.timestep, rtol=2e-6)

    def test_partial_reset_and_forward(self) -> None:
        host = load("arm")
        m = sim.put_model(host, device=DEVICE)
        d = sim.make_data(host, nworld=3, device=DEVICE)
        d.ctrl.fill_(1)
        d.geom_friction.fill_(2)
        sim.forward(m, d)
        self.assertTrue(torch.all(d.time == 0).item())
        sim.step(m, d)
        d.qpos[1, 0] = float("nan")
        mask = d.invalid()
        self.assertEqual(mask.tolist(), [False, True, False])
        old = d.qpos.clone()
        sim.reset_data(m, d, mask)
        self.assertFalse(d.invalid().any().item())
        torch.testing.assert_close(d.qpos[0], old[0])
        torch.testing.assert_close(d.geom_friction[1], m.geom_friction)
        torch.testing.assert_close(d.qpos[1], m.qpos0)
        self.assertEqual(d.ctrl[:, 0].tolist(), [1, 0, 1])
        sim.reset_data(m, d)
        self.assertTrue(torch.all(d.time == 0).item())

    def test_invalid_arguments_and_unsupported_models(self) -> None:
        host = load("arm")
        m = sim.put_model(host, device=DEVICE)
        d = sim.make_data(m)
        with self.assertRaises(ValueError):
            sim.reset_data(m, d, d.time)
        with self.assertRaises(ValueError):
            sim.step(m, d, nstep=0)
        with self.assertRaises(ValueError):
            sim.make_data(m, nworld=0)
        with self.assertRaises(ValueError):
            sim.step(m, sim.make_data(sim.put_model(load("slide"), device=DEVICE)))
        with self.assertRaises(ValueError):
            sim.put_model(host, device="cuda:0")
        host.opt.integrator = mujoco.mjtIntegrator.mjINT_RK4
        with self.assertRaisesRegex(NotImplementedError, "Euler"):
            sim.put_model(host, device=DEVICE)

    def test_spd_many_rhs(self) -> None:
        device = resolve_device(DEVICE, torch.float32)
        rng = np.random.default_rng(83)
        raw = rng.standard_normal((7, 6, 6))
        a = raw @ raw.transpose(0, 2, 1) + np.eye(6)
        b = rng.standard_normal((7, 6, 2))
        mat, rhs = (torch.tensor(x, dtype=torch.float32, device=device) for x in (a, b))
        actual = solve_spd(mat, rhs)
        np.testing.assert_allclose(actual.cpu(), np.linalg.solve(a, b), atol=3e-6)
        mat[0, 0, 0] = 0
        invalid = ~torch.isfinite(solve_spd(mat, rhs)).all(dim=2).all(dim=1)
        self.assertEqual(invalid.tolist(), [True] + [False] * 6)
