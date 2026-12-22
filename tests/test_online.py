"""Batched narrow phase, friction and fused elimination regression tests."""

import os
import unittest
from importlib.util import find_spec
from unittest.mock import patch

import torch

from mjwarp_ascend import forward, inverse
from mjwarp_ascend.linear import solve_implicit, solve_spd
from mjwarp_ascend.panda import PandaEnv

DEVICE = os.getenv("MJW_TEST_DEVICE", "cpu")


class ContactBatchTests(unittest.TestCase):
    def test_box_batch_matches_independent_pairs(self):
        with PandaEnv(3, DEVICE, graph=False, fused_solve=False) as env:
            m, d = env.model, env.data
            solver = m.constraints
            self.assertIsNotNone(solver.boxes)
            # Force active table contacts with different sliding friction and velocities.
            d.qpos[:, 11::7] -= 0.003
            d.qvel[:, 9::6] = torch.tensor([[0.01], [-0.17], [0.2]], device=DEVICE)
            d.geom_friction[:, :, 0] = torch.tensor([[0.35], [1.2], [1.9]], device=DEVICE)
            k = m.dynamics.compute(d.qpos, d.qvel, d.mocap_pos, d.mocap_quat)
            merged = solver.boxes.rows(k, d.qvel, d.geom_friction)
            reference = [pair.rows(k, d.qvel, d.geom_friction) for pair in solver.pairs]
            self.assertTrue((merged.weight > 0).any().item())
            for attr in ("jac", "reference", "weight", "mu2"):
                expect = torch.stack([getattr(c, attr) for c in reference], 1).flatten(0, 1)
                torch.testing.assert_close(getattr(merged, attr), expect, rtol=2e-5, atol=2e-6)
            forward(m, d)
            acceleration = d.qacc.clone()
            inverse(m, d)
            force = d.qfrc_inverse.clone()
            with patch.object(solver, "boxes", None):
                inverse(m, d)
                torch.testing.assert_close(d.qfrc_inverse, force, rtol=1e-4, atol=2e-4)
                forward(m, d)
                torch.testing.assert_close(d.qacc, acceleration, rtol=1e-4, atol=2e-4)

    def test_fused_rejects_cpu(self):
        with self.assertRaisesRegex(ValueError, "Ascend"):
            solve_spd(torch.eye(2)[None], torch.ones(1, 2), fused=True)

    @unittest.skipUnless(DEVICE.startswith("npu") and find_spec("triton"), "requires Triton-Ascend")
    def test_fused_elimination(self):
        rng = torch.Generator().manual_seed(34)
        for n in (1, 27, 32):
            a = torch.randn((4, n, n), generator=rng)
            b = torch.randn((4, n, 2), generator=rng).to(DEVICE)[:, :, 0]
            for fn, matrix in (
                (solve_spd, a @ a.mT + torch.eye(n)),
                (solve_implicit, a + torch.eye(n) * 10),
            ):
                with self.subTest(solver=fn.__name__, n=n):
                    matrix[0] = 0
                    matrix = matrix.to(DEVICE).mT
                    expected = fn(matrix, b)
                    result = fn(matrix, b, fused=True)
                    self.assertTrue(torch.isnan(result[0]).all().item())
                    torch.testing.assert_close(result[1:], expected[1:], rtol=5e-5, atol=2e-6)
        bad = torch.eye(2, device=DEVICE)[None]
        bad[0, 0, 0] = -1.0
        self.assertTrue(
            torch.isnan(solve_spd(bad, torch.ones(1, 2, device=DEVICE), fused=True)).all().item()
        )
