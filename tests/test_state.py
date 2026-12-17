"""Device state packing and spatial support against the MuJoCo C API."""

from __future__ import annotations

import os
import unittest

import mujoco
import numpy as np
import torch

from mjwarp_ascend import make_data, put_model
from mjwarp_ascend.state import State, get_state, set_state, state_size
from mjwarp_ascend.support import apply_ft, jac, mul_m, xfrc_accumulate

_DEVICE = os.getenv("MJW_TEST_DEVICE", "cpu")

_XML = """
<mujoco>
  <size nuserdata="3"/>
  <default><geom contype="0" conaffinity="0" mass="1"/></default>
  <worldbody>
    <body pos=".1 .3 1">
      <joint type="hinge" name="h" axis="1 2 3"/>
      <geom size=".1" pos=".5 .3 0"/>
      <body pos=".4 0 .1">
        <joint type="slide" name="s" axis="1 0 1"/>
        <geom size=".2" pos="0 .2 .1"/>
      </body>
    </body>
    <body mocap="true" pos=".2 .5 .8"/>
  </worldbody>
  <equality><joint joint1="h" joint2="s" active="false"/></equality>
  <actuator><general joint="s" dyntype="integrator"/></actuator>
</mujoco>
"""


class StateTest(unittest.TestCase):
    def setUp(self) -> None:
        self.host = mujoco.MjModel.from_xml_string(_XML)
        self.model = put_model(self.host, device=_DEVICE)
        self.data = make_data(self.model, nworld=3)
        self.rng = np.random.default_rng(489)
        self.refs = []
        for i in range(3):
            ref = mujoco.MjData(self.host)
            ref.time = i + 0.125
            for name in (
                "qpos",
                "qvel",
                "qacc_warmstart",
                "act",
                "ctrl",
                "qfrc_applied",
                "xfrc_applied",
                "mocap_pos",
                "mocap_quat",
                "userdata",
            ):
                dst = getattr(ref, name)
                dst[:] = self.rng.normal(size=dst.shape)
            ref.mocap_quat[:] /= np.linalg.norm(ref.mocap_quat)
            ref.eq_active[0] = i != 1
            self.refs.append(ref)

    def _pack(self, sig: int) -> np.ndarray:
        width = mujoco.mj_stateSize(self.host, int(sig))
        self.assertEqual(state_size(self.model, sig), width)
        expected = np.zeros((3, width))
        for ref, row in zip(self.refs, expected, strict=True):
            mujoco.mj_getState(self.host, ref, row, int(sig))
        return expected

    def test_state_layout(self) -> None:
        d, m = self.data, self.model
        expected = self._pack(State.INTEGRATION)
        packed = d.qpos.new_tensor(expected)
        set_state(m, d, packed, State.INTEGRATION)
        for sig in (
            State.PHYSICS,
            State.USER,
            State.FULLPHYSICS,
            mujoco.mjtState.mjSTATE_INTEGRATION,
            State.WARMSTART | State.EQ_ACTIVE | State.MOCAP_POS | State.USERDATA,
        ):
            with self.subTest(signature=sig):
                target = self._pack(sig)
                actual = get_state(m, d, sig=sig)
                np.testing.assert_allclose(actual.cpu().numpy(), target, rtol=1e-6, atol=1e-7)
        for i in range(len(self.refs)):
            restored = mujoco.MjData(self.host)
            mujoco.mj_setState(self.host, restored, expected[i], int(State.INTEGRATION))
            for field in (
                "mocap_pos",
                "mocap_quat",
                "userdata",
                "eq_active",
                "qacc_warmstart",
                "act",
            ):
                np.testing.assert_allclose(
                    getattr(d, field)[i].cpu().numpy(),
                    getattr(restored, field),
                    rtol=1e-6,
                    atol=1e-7,
                )

    def test_masks_and_validation(self) -> None:
        m, d = self.model, self.data
        state = d.qpos.new_tensor(self._pack(State.INTEGRATION))
        before = get_state(m, d)
        active = torch.tensor([True, False, True], device=m.device)
        set_state(m, d, state, State.INTEGRATION, active)
        expected = torch.where(active[:, None], state, before)
        torch.testing.assert_close(get_state(m, d), expected)
        dst = torch.full_like(state, -2)
        get_state(m, d, dst, State.INTEGRATION, active)
        torch.testing.assert_close(dst, torch.where(active[:, None], state, -2.0))
        self.assertEqual(get_state(m, d, sig=0).shape, (3, 0))
        for sig in (-1, 1 << 30):
            with self.assertRaises(ValueError):
                set_state(m, d, state, sig)
        with self.assertRaises(ValueError):
            set_state(m, d, state[:, :-1])
        with self.assertRaises(ValueError):
            get_state(m, d, active=active[:2])
        torch.testing.assert_close(get_state(m, d), expected)

    def test_support(self) -> None:
        m, d = self.model, self.data
        set_state(m, d, d.qpos.new_tensor(self._pack(State.INTEGRATION)))
        points = self.rng.normal(size=(d.nworld, 3))
        body = torch.tensor([0, 1, 2], dtype=torch.int32, device=m.device)
        p = d.qpos.new_tensor(points)
        jp = d.qpos.new_empty((3, 3, m.nv))
        jr = torch.empty_like(jp)
        jac(m, d, jp, jr, p, body)
        expected_p = np.empty((3, 3, m.nv))
        expected_r = np.empty_like(expected_p)
        force = np.zeros((3, m.nv))
        products = np.empty_like(force)
        for i, ref in enumerate(self.refs):
            mujoco.mj_forward(self.host, ref)
            mujoco.mj_jac(self.host, ref, expected_p[i], expected_r[i], points[i], i)
            mujoco.mj_mulM(self.host, ref, products[i], ref.qvel)
            for b in range(1, m.nbody):
                ft = ref.xfrc_applied[b]
                mujoco.mj_applyFT(self.host, ref, ft[:3], ft[3:], ref.xipos[b], b, force[i])

        def check(actual, expected):
            np.testing.assert_allclose(actual.cpu().numpy(), expected, atol=2e-5, rtol=2e-5)

        check(jp, expected_p)
        check(jr, expected_r)
        jac(m, d, None, jr, p, 1)
        check(jr[1], expected_r[1])
        result = torch.ones_like(d.qvel)
        xfrc_accumulate(m, d, result)
        check(result, force + 1)
        apply_ft(m, d, d.xfrc_applied, result, False)
        check(result, force)
        skip = torch.tensor([False, True, False], device=m.device)
        mul_m(m, d, result, d.qvel, skip)
        products[1] = force[1]
        check(result, products)
