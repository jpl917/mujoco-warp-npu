"""Narrow-phase parity against independent MJCF scenes and CPU mj_forward."""

from __future__ import annotations

import os
import unittest

import mujoco
import numpy as np
import torch

from mjwarp_ascend.collision import PrimitivePair, candidates
from mjwarp_ascend.dynamics import Dynamics
from mjwarp_ascend.model import resolve_device

_TARGET = os.getenv("MJW_TEST_DEVICE", "cpu")
_DTYPE = torch.float64 if _TARGET == "cpu" else torch.float32
_DEVICE = resolve_device(_TARGET, _DTYPE)
_ASSET = """<mesh name="hull" vertex="
    -.2 -.15 -.1  .2 -.15 -.1   .2 .15 -.1  -.2 .15 -.1
    -.2 -.15 .1   .2 -.15 .1    .2 .15 .1   -.2 .15 .1"/>"""


class ShapesTest(unittest.TestCase):
    def _compare(
        self,
        first: str,
        second: str,
        positions: list[tuple[float, float, float]],
        *,
        asset: str = "",
        tol: float = 2e-5,
    ) -> None:
        model = mujoco.MjModel.from_xml_string(f"""
            <mujoco>
              <option ccd_tolerance="1e-12" ccd_iterations="200"/>
              <asset>{asset}</asset>
              <worldbody>
                <geom {first}/>
                <body>
                  <freejoint/>
                  <geom mass="1" {second}/>
                </body>
              </worldbody>
            </mujoco>""")
        pos = np.tile(model.qpos0, (len(positions), 1))
        pos[:, :3] = positions
        precisions = (torch.float32, torch.float64) if _TARGET == "cpu" else (_DTYPE,)
        for dtype in precisions:
            with self.subTest(first=first, second=second, dtype=dtype):
                self._assert_parity(model, pos, dtype, tol)

    def _assert_parity(
        self,
        model: mujoco.MjModel,
        pos: np.ndarray,
        dtype: torch.dtype,
        tol: float,
    ) -> None:
        data = mujoco.MjData(model)
        ((i, j, _),) = candidates(model)
        pair = PrimitivePair(model, i, j, _DEVICE, dtype)
        dynamics = Dynamics(model, _DEVICE, dtype)
        q = torch.tensor(pos, dtype=dtype, device=_DEVICE)
        kin = dynamics.compute(q, q.new_zeros((len(pos), model.nv)))
        result = pair.collide(kin)
        self.assertEqual(result.gap.device, _DEVICE)
        packed = (
            torch.cat(
                (result.gap[..., None], result.point, result.normal.expand_as(result.point)), -1
            )
            .cpu()
            .numpy()
        )
        self.assertTrue(np.isfinite(packed).all())
        for k, position in enumerate(pos):
            with self.subTest(position=tuple(position[:3])):
                data.qpos[:] = position
                mujoco.mj_forward(model, data)
                expected = [np.r_[c.dist, c.pos, c.frame[:3]] for c in data.contact if c.dist < 0]
                actual = packed[k, packed[k, :, 0] < 0]
                self.assertEqual(len(actual), len(expected), (actual, expected))
                # Row order is immaterial, but each witness may only match once.
                for item in actual:
                    nearest = np.linalg.norm(np.asarray(expected) - item, axis=1).argmin()
                    np.testing.assert_allclose(item, expected.pop(nearest), atol=tol, rtol=tol)

    def test_capsule_capsule(self) -> None:
        first = 'type="capsule" size=".1 .3"'
        points = [(0.0, 0.19, 0.0), (0.0, 0.3, 0.0), (0.15, 0.0, 0.45), (0.0, 0.0, 0.59)]
        self._compare(first, 'type="capsule" size=".1 .18"', points)
        self._compare(first, 'type="capsule" size=".1 .18" zaxis="1 0 0"', points)

    def test_plane_cylinder_and_ellipsoid(self) -> None:
        plane = 'type="plane" size="0 0 .1"'
        coords = [(0.0, 0.0, 0.099), (0.0, 0.0, 0.195), (0.0, 0.0, 0.25)]
        self._compare(plane, 'type="cylinder" size=".1 .2"', coords)
        self._compare(plane, 'type="cylinder" size=".1 .2" zaxis="1 0 0"', coords)
        self._compare(plane, 'type="ellipsoid" size=".1 .2 .3" zaxis="1 1 1"', coords)

    def test_sphere_cylinder(self) -> None:
        self._compare(
            'type="cylinder" size=".1 .2"',
            'type="sphere" size=".05"',
            [
                (0.14, 0.0, 0.0),
                (0.0, 0.0, 0.24),
                (0.12, 0.0, 0.24),
                (0.0, 0.3, 0.0),
                (0.0, 0.0, 0.0),
            ],
        )

    def test_parallel_cylinders(self) -> None:
        model = mujoco.MjModel.from_xml_string("""
            <mujoco>
              <option ccd_tolerance="1e-12" ccd_iterations="200"/>
              <worldbody>
                <geom type="cylinder" size=".2 .3"/>
                <body>
                  <joint type="slide" axis="1 0 0"/>
                  <joint type="slide" axis="0 0 1"/>
                  <joint type="hinge" axis="0 0 1"/>
                  <geom type="cylinder" size=".2 .3" zaxis="0 0 -1"/>
                </body>
              </worldbody>
            </mujoco>""")
        pos = np.array(
            [[0.398, 0.1, 0.6], [0.1, 0.598, 0.4], [0.43, 0.64, 0.1], [-0.395, 0.0, 0.2]]
        )
        ((i, j, _),) = candidates(model)
        q = torch.tensor(pos, device=_DEVICE, dtype=_DTYPE)
        pair = PrimitivePair(model, i, j, _DEVICE, _DTYPE)
        kin = Dynamics(model, _DEVICE, _DTYPE).compute(q, torch.zeros_like(q))
        manifold = pair.collide(kin)
        data = mujoco.MjData(model)
        np.testing.assert_allclose(
            manifold.gap.cpu().numpy().ravel(), [-0.002, -0.002, 0.05, -0.005], atol=1e-6
        )
        for world, position in enumerate(pos):
            data.qpos[:] = position
            mujoco.mj_forward(model, data)
            self.assertEqual(data.ncon, int(world != 2))
            if data.ncon:
                contact = data.contact[0]
                np.testing.assert_allclose(manifold.gap[world].cpu(), contact.dist, atol=1e-6)
                np.testing.assert_allclose(
                    manifold.normal[world, 0].cpu(), contact.frame[:3], atol=2e-5
                )
                # The witness within a flat patch is not unique for GJK.
                np.testing.assert_allclose(
                    manifold.point[world, 0].cpu(),
                    [0.5 * position[0], 0.0, 0.5 * position[1]],
                    atol=1e-6,
                )

    def test_reject_unconstrained_cylinders(self) -> None:
        for joint, axis in [
            ("<freejoint/>", "0 0 1"),
            ('<joint type="hinge" axis="1 0 0"/>', "0 0 1"),
            ('<joint type="slide" axis="1 0 0"/>', "1 0 0"),
        ]:
            model = mujoco.MjModel.from_xml_string(f"""
                <mujoco><worldbody>
                    <geom type="cylinder" size=".2 .3"/>
                    <body>{joint}<geom type="cylinder" size=".2 .3" zaxis="{axis}"/></body>
                </worldbody></mujoco>""")
            with self.assertRaisesRegex(NotImplementedError, "axes must stay parallel"):
                list(candidates(model))

    def test_sphere_ellipsoid(self) -> None:
        self._compare(
            'type="ellipsoid" size=".2 .1 .15"',
            'type="sphere" size=".05"',
            [(0.0, 0.0, 0.19), (0.19, 0.04, 0.03), (0.13, 0.11, 0.0), (0.0, 0.4, 0.2)],
        )
        self._compare(
            'type="ellipsoid" size=".2 .1 .15" euler="12 20 30"',
            'type="sphere" size=".05"',
            [(0.1, -0.05, 0.02), (0.0, 0.0, 0.18), (0.3, 0.25, 0.1)],
        )

    def test_sphere_inside_ellipsoid(self) -> None:
        from mjwarp_ascend.collision_round import sphere_ellipsoid

        center = torch.zeros((1, 3), dtype=_DTYPE, device=_DEVICE)
        size = center.new_tensor([0.2, 0.1, 0.15])
        rotation = torch.eye(3, device=_DEVICE, dtype=_DTYPE)[None]
        result = sphere_ellipsoid(center, 0.05, center, rotation, size)
        np.testing.assert_allclose(result.gap.cpu(), [[-0.15]], atol=1e-6)
        np.testing.assert_allclose(result.normal.cpu(), [[[0.0, -1.0, 0.0]]], atol=1e-6)

    def test_capsule_box(self) -> None:
        box = 'type="box" size=".2 .2 .1"'
        self._compare(
            box,
            'type="capsule" size=".05 .3" zaxis="1 0 0"',
            [(0.0, 0.0, 0.149), (0.15, 0.0, 0.145), (0.0, 0.0, 0.35)],
        )
        self._compare(
            box,
            'type="capsule" size=".05 .12"',
            [(0.0, 0.0, 0.265), (0.24, 0.0, 0.24), (0.23, 0.23, 0.23), (0.4, 0.0, 0.0)],
        )

    def test_box_box(self) -> None:
        first = 'type="box" size=".2 .2 .1"'
        self._compare(
            first,
            'type="box" size=".15 .15 .1"',
            [(0.0, 0.0, 0.199), (0.2, 0.0, 0.198), (0.4, -0.1, 0.0)],
        )
        self._compare(
            first,
            'type="box" size=".19 .19 .1" euler="0 0 30"',
            [(0.0, 0.0, 0.199), (0.2, 0.2, 0.198)],
        )
        self._compare(
            first,
            'type="box" size=".15 .15 .1" euler="12 0 0"',
            [(0.0, 0.0, 0.224), (-0.5, 0.0, 0.0)],
        )

    def test_plane_mesh(self) -> None:
        self._compare(
            'type="plane" size="0 0 .1"',
            'type="mesh" mesh="hull" euler="8 10 2"',
            [(0.0, 0.0, 0.15), (0.0, 0.0, 0.4)],
            asset=_ASSET,
        )

    def test_sphere_mesh(self) -> None:
        self._compare(
            'type="mesh" mesh="hull"',
            'type="sphere" size=".05"',
            [(0.0, 0.0, 0.149), (0.0, 0.17, 0.14), (0.22, 0.17, 0.12), (0.4, 0.3, 0.2)],
            asset=_ASSET,
        )

    def test_capsule_mesh(self) -> None:
        self._compare(
            'type="mesh" mesh="hull"',
            'type="capsule" size=".05 .12"',
            [(0.0, 0.0, 0.268), (0.24, 0.0, 0.24), (0.22, 0.17, 0.24), (0.4, 0.0, 0.0)],
            asset=_ASSET,
        )
        self._compare(
            'type="mesh" mesh="hull"',
            'type="capsule" size=".05 .12" zaxis="1 0 1"',
            [(0.1, 0.08, 0.23), (0.31, 0.0, 0.22), (0.3, 0.3, 0.3)],
            asset=_ASSET,
        )

    def test_height_field_capsule(self) -> None:
        field = 'type="hfield" hfield="terrain"'
        flat = '<hfield name="terrain" nrow="4" ncol="3" size="1 1 .2 .1"/>'
        self._compare(
            field,
            'type="capsule" size=".08 .14"',
            [(0.2, 0.1, 0.215), (0.5, 0.0, 0.213), (1.04, 0.2, 0.20), (1.2, 0.0, 0.0)],
            asset=flat,
        )
        self._compare(
            field,
            'type="capsule" size=".08 .14" zaxis="1 0 1"',
            [(0.3, 0.1, 0.175), (1.14, 0.2, 0.159), (1.35, 0.0, 0.0)],
            asset=flat,
        )

    def test_height_field_sphere(self) -> None:
        field = 'type="hfield" hfield="terrain"'
        sphere = 'type="sphere" size=".08"'
        flat = '<hfield name="terrain" nrow="4" ncol="3" size="1 1 .2 .1"/>'
        ramp = (
            '<hfield name="terrain" nrow="3" ncol="3" size="1 1 .2 .1" '
            'elevation="0 .5 1  0 .5 1  0 .5 1"/>'
        )
        self._compare(
            field,
            sphere,
            [(0.2, 0.1, 0.075), (0.5, 0.0, 0.073), (1.04, 0.2, 0.06), (1.2, 0.0, 0.0)],
            asset=flat,
        )
        self._compare(
            field, sphere, [(0.2, 0.4, 0.195), (-0.7, 0.5, 0.105), (0.7, 0.5, 0.3)], asset=ramp
        )
