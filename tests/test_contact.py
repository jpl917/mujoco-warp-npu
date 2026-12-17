"""Compare device-side constraint accelerations with independent MuJoCo solves."""

from __future__ import annotations

import os
import unittest

import mujoco
import numpy as np
import torch

from mjwarp_ascend.contact import ContactSolver
from mjwarp_ascend.dynamics import Dynamics
from mjwarp_ascend.model import resolve_device

_TARGET = os.environ.get("MJW_TEST_DEVICE", "cpu")
_DTYPE = torch.float64 if _TARGET == "cpu" else torch.float32
_DEVICE = resolve_device(_TARGET, _DTYPE)


def _scene(first: str, second: str, dim: int = 3) -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_string(f"""
        <mujoco>
          <option tolerance="1e-13" impratio="1.5"/>
          <default><geom condim="{dim}" friction=".55 .01 .005"/></default>
          <worldbody>
            <geom {first}/>
            <body pos="0 0 .0996"><freejoint/><geom mass="2" {second}/></body>
          </worldbody>
        </mujoco>""")


class ContactTest(unittest.TestCase):
    def _compare(self, model: mujoco.MjModel, pos: np.ndarray, vel: np.ndarray) -> None:
        d = mujoco.MjData(model)
        expected, smooth, frictions = [], [], []
        for position, velocity, mu in zip(pos, vel, [0.55, 1.0, 0.3, 0.8], strict=True):
            d.qpos[:] = position
            d.qvel[:] = velocity
            model.geom_friction[:, 0] = mu
            mujoco.mj_forward(model, d)
            expected.append(d.qacc.copy())
            smooth.append(d.qacc_smooth.copy())
            frictions.append(model.geom_friction.copy())
        dyn = Dynamics(model, _DEVICE, _DTYPE)
        solver = ContactSolver(model, _DEVICE, _DTYPE, iterations=8)
        q, v = (torch.tensor(x, device=_DEVICE, dtype=_DTYPE) for x in (pos, vel))
        acceleration = solver.solve(
            dyn.compute(q, v),
            q,
            v,
            torch.tensor(np.array(smooth), device=_DEVICE, dtype=_DTYPE),
            torch.tensor(np.array(frictions), device=_DEVICE, dtype=_DTYPE),
        )
        self.assertEqual(acceleration.device, _DEVICE)
        # FP32 contact distances lose digits when subtracting two nearby positions.
        atol, rtol = (1e-6, 1e-6) if _DTYPE == torch.float64 else (1e-3, 1e-4)
        np.testing.assert_allclose(acceleration.cpu().numpy(), expected, atol=atol, rtol=rtol)

    def _contact(self, m: mujoco.MjModel) -> None:
        pos = np.tile(m.qpos0, (4, 1))
        pos[:, 2] = [0.0996, 0.099, 0.4, 0.098]
        vel = np.array(
            [
                [0.1, -0.3, -0.2, 0.5, 0.4, 0.6],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.2, -0.3, 0.4, 0.0, 0.0],
                [-0.2, 0.1, -0.1, 0.2, -0.3, -0.4],
            ]
        )
        self._compare(m, pos, vel)

    def test_plane_sphere(self) -> None:
        for dim in (1, 3, 4, 6):
            with self.subTest(condim=dim):
                self._contact(_scene('type="plane" size="0 0 .1"', 'type="sphere" size=".1"', dim))

    def test_plane_multicontact(self) -> None:
        for geom in ('type="box" size=".2 .1 .1"', 'type="capsule" size=".1 .2" quat="1 0 1 0"'):
            with self.subTest(geom=geom):
                self._contact(_scene('type="plane" size="0 0 .1"', geom))

    def test_rotated_and_submerged_box(self) -> None:
        model = _scene('type="plane" size="0 0 .1"', 'type="box" size=".2 .1 .1"')
        pos = np.tile(model.qpos0, (4, 1))
        angles = np.array([np.pi, 0.1, 0.45, 0.0])
        pos[:, 3] = np.cos(angles / 2)
        pos[:, 4] = np.sin(angles / 2)
        pos[:, 2] = [0.099, 0.108, 0.133, -0.11]
        self._compare(model, pos, np.zeros((4, model.nv)))

    def test_priority_and_direct_solref(self) -> None:
        floor = 'type="plane" size="0 0 .1" condim="6"'
        sphere = (
            'type="sphere" size=".1" priority="1" solref="-2000 -100" solimp=".7 .95 .002 .4 3"'
        )
        self._contact(_scene(floor, sphere))

    def test_geom_margin_and_gap(self) -> None:
        for gap in (0.0001, 0.0011):
            with self.subTest(gap=gap):
                floor = f'type="plane" size="0 0 .1" margin=".0003" gap="{gap}"'
                sphere = 'type="sphere" size=".1" margin=".0004" gap=".0001"'
                self._contact(_scene(floor, sphere))

    def test_anisotropic_pair_overrides_dynamic_pair_and_masks(self) -> None:
        for mask in (0, 1):
            with self.subTest(mask=mask):
                model = mujoco.MjModel.from_xml_string(f"""
                    <mujoco>
                      <option tolerance="1e-13"/>
                      <default><geom contype="{mask}" conaffinity="{mask}"/></default>
                      <worldbody>
                        <geom name="plane" type="plane" size="0 0 .1"/>
                        <body pos="0 0 .0996">
                          <freejoint/><geom name="ball" type="sphere" size=".1" mass="2"/>
                        </body>
                      </worldbody>
                      <contact><pair geom1="ball" geom2="plane" condim="6"
                        solref=".03 .8" margin=".0004" gap=".0001"
                        friction=".6 .3 .05 .01 .02"/></contact>
                    </mujoco>""")
                self._contact(model)

    def test_sphere_contacts(self) -> None:
        for other in (
            'type="sphere" size=".1"',
            'type="box" size=".3 .3 .1"',
            'type="capsule" size=".1 .2" quat="1 0 1 0"',
        ):
            with self.subTest(geom=other):
                self._contact(_scene(other + ' pos="0 0 -.1"', 'type="sphere" size=".1"'))

    def test_limit_and_friction(self) -> None:
        for joint in (
            'frictionloss=".3"',
            'limited="true" range="-.1 .1" margin=".001"',
            'limited="true" range="-.1 .1" frictionloss=".3"',
        ):
            with self.subTest(joint=joint):
                m = mujoco.MjModel.from_xml_string(f"""
                    <mujoco><worldbody><body>
                      <joint type="slide" {joint}/>
                      <geom type="sphere" size=".1" mass="1.5"/>
                    </body></worldbody></mujoco>""")
                self._compare(
                    m,
                    np.array([[-0.104], [0.1002], [0.0999], [0.0]]),
                    np.array([[-0.1], [0.1], [0.0], [0.4]]),
                )

    def test_reject_unknown_and_ignore_filtered(self) -> None:
        m = _scene('type="cylinder" size=".1 .1"', 'type="cylinder" size=".1 .1"')
        with self.assertRaisesRegex(NotImplementedError, "Unsupported collision pair"):
            ContactSolver(m, _DEVICE, _DTYPE, iterations=1)
        m.geom_contype[:] = 0
        self.assertFalse(ContactSolver(m, _DEVICE, _DTYPE, iterations=1).active)
