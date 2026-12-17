"""Primal and inverse constraint parity with independent MuJoCo reference."""

import os
import unittest

import mujoco
import numpy as np
import torch

import mjwarp_ascend as mjw

DEVICE = os.getenv("MJW_TEST_DEVICE", "cpu")


class ConstraintTest(unittest.TestCase):
    def compare(self, xml, *, speed=0.16, inverse_rtol=None):
        host = mujoco.MjModel.from_xml_string(xml)
        host.opt.tolerance = 1e-13
        m = mjw.put_model(
            host,
            device=DEVICE,
            dtype=torch.float64 if DEVICE == "cpu" else torch.float32,
            iterations=16,
        )
        d = mjw.make_data(m, 4)
        rng = np.random.default_rng(528)
        out = []
        for i in range(d.nworld):
            ref = mujoco.MjData(host)
            if host.neq:
                ref.eq_active[:] = i != 2
            if "cone=" in xml or "override" in xml:
                ref.qpos[2] = (0.0994, 0.0998, 0.101, 0.098)[i]
            else:
                mujoco.mj_integratePos(host, ref.qpos, rng.normal(size=host.nv), 0.018 * i)
            if i:
                ref.qvel[:] = rng.normal(size=m.nv) * speed
            for attr in ("qpos", "qvel", "eq_active"):
                getattr(d, attr)[i].copy_(torch.as_tensor(getattr(ref, attr)))
            mujoco.mj_forward(host, ref)
            mujoco.mj_inverse(host, ref)
            out.append(ref.qacc.copy())
        mjw.forward(m, d)
        tol = 2e-3 if DEVICE != "cpu" else 2e-5
        np.testing.assert_allclose(d.qacc.cpu(), out, atol=tol, rtol=tol / 20)
        d.qacc.fill_(0.35)
        mjw.inverse(m, d)
        for i in range(d.nworld):
            ref = mujoco.MjData(host)
            for attr in ("qpos", "qvel", "qacc", "eq_active"):
                getattr(ref, attr)[:] = getattr(d, attr)[i].cpu()
            mujoco.mj_inverse(host, ref)
            rtol = inverse_rtol if DEVICE != "cpu" and inverse_rtol else tol / 20
            np.testing.assert_allclose(
                d.qfrc_inverse[i].cpu(), ref.qfrc_inverse, atol=tol, rtol=rtol
            )

    def test_conjugate_gradient(self):
        for cone in ("pyramidal", "elliptic"):
            with self.subTest(cone=cone):
                xml = f"""<mujoco><option solver="CG" cone="{cone}"/>
                <worldbody><geom type="plane" size="0 0 .1"/>
                <body><freejoint/><geom type="sphere" size=".1" mass="1"/></body>
                </worldbody></mujoco>"""
                self.compare(xml, speed=0.04)

    def test_cones(self):
        for dim in (3, 4, 6):
            with self.subTest(dim=dim):
                self.compare(f"""<mujoco><option cone="elliptic" impratio="2"/>
                 <default><geom condim="{dim}" friction=".64 .015 .003"/></default>
                 <worldbody><geom type="plane" size="0 0 .1"/>
                 <body><freejoint/><geom type="sphere" size=".1" mass="1"/></body>
                 </worldbody></mujoco>""")

    def test_override(self):
        self.compare("""<mujoco><option o_margin=".0001" o_friction=".7 .7 .005 .0001 .0001">
            <flag override="enable"/></option>
            <worldbody><geom type="plane" size="0 0 .1"/>
            <body><freejoint/><geom type="sphere" size=".1" mass="1"/></body></worldbody></mujoco>""")

    def test_connect_and_weld(self):
        for kind in ("connect", "weld"):
            for use_sites in (False, True):
                with self.subTest(kind=kind, sites=use_sites):
                    link = (
                        'site1="s1" site2="s2"'
                        if use_sites
                        else 'body1="a" body2="b" anchor=".1 0 0"'
                    )
                    self.compare(f"""<mujoco><worldbody>
                      <body name="a"><freejoint/><geom size=".05" mass=".5"/>
                       <site name="s1" pos=".1 0 0" euler="0 0 3"/></body>
                      <body name="b" pos=".2 0 0"><freejoint/><geom size=".06" mass=".7"/>
                       <site name="s2" pos="-.1 0 0"/></body></worldbody>
                      <equality><{kind} {link}/></equality></mujoco>""")

    def test_fixed_tendon(self):
        for equality in (
            '<joint joint1="x" joint2="y" polycoef="0 1 .3 .1 -.1"/>',
            '<tendon tendon1="t"/>',
            "",
        ):
            with self.subTest(equality=equality):
                self.compare(f"""<mujoco><worldbody><body>
                <joint name="x" type="slide" axis="1 0 0"/>
                <joint name="y" type="slide" axis="0 1 0"/><geom size=".1" mass="1"/>
                </body></worldbody><tendon>
                <fixed name="t" range="-.01 .01" frictionloss=".04" armature=".2">
                <joint joint="x" coef="1"/><joint joint="y" coef="-.7"/></fixed></tendon>
                <equality>{equality}</equality></mujoco>""")

    def test_spatial_tendon(self):
        # With a 0.046 m moment arm the inverse force amplifies a single
        # FP32 ulp of length. CPU FP32 reproduces 2.50e-4 relative error.
        for equality in ('<tendon tendon1="t"/>', ""):
            with self.subTest(equality=equality):
                self.compare(
                    f"""<mujoco><worldbody>
                <site name="a" pos="0 .25 .05"/>
                <body><joint type="hinge" axis="0 1 0"/>
                <geom size=".1" mass="1" pos=".6 0 .1"/>
                <site name="b" pos=".6 0 .1"/></body></worldbody>
                <tendon><spatial name="t" armature=".2" frictionloss=".018" range="0 .65">
                <site site="a"/><site site="b"/></spatial></tendon>
                <equality>{equality}</equality></mujoco>""",
                    inverse_rtol=3e-4,
                )

    def test_adhesion_includes_gap_contacts(self):
        host = mujoco.MjModel.from_xml_string("""<mujoco>
        <worldbody><geom type="plane" size="0 0 .1"/>
        <body name="foot"><joint type="slide" axis="0 0 1"/>
        <joint type="hinge" axis="1 0 1"/>
        <geom size=".1" pos=".1 0 0" margin=".01"/>
        <geom size=".1" pos="0 .1 0" margin=".01" gap=".01"/>
        <geom size=".1" pos=".1 .1 0" gap=".01"/></body></worldbody>
        <actuator><adhesion body="foot" gain="1.5" ctrlrange="0 1"/></actuator>
        </mujoco>""")
        m = mjw.put_model(host, device=DEVICE)
        d = mjw.make_data(m, 4)
        d.ctrl.fill_(0.5)
        ref = mujoco.MjData(host)
        ref.ctrl[:] = 0.5
        expected = []
        for w, z in enumerate((0.12, 0.105, 0.095, 0.085)):
            d.qpos[w, 0] = ref.qpos[0] = z
            mujoco.mj_forward(host, ref)
            expected.append(ref.qfrc_actuator.copy())
        mjw.forward(m, d)
        np.testing.assert_allclose(d.qfrc_actuator.cpu(), expected, atol=1e-6)

    def test_ball_limit(self):
        self.compare("""<mujoco><worldbody><body>
        <joint type="ball" range="0 1.1"/><geom type="box" size=".1 .2 .3" mass="1"/>
        </body></worldbody></mujoco>""")
