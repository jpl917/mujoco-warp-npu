"""Compare batched generalized and actuator-space forces with mj_forward."""

from __future__ import annotations

import os
import unittest

import mujoco
import numpy as np
import torch

from mjwarp_ascend.forces import Forces
from mjwarp_ascend.model import resolve_device

_MODEL = """
<mujoco>
  <compiler angle="radian"/>
  <worldbody>
    <body>
      <joint type="free" damping="0.15"/>
      <geom type="box" size=".1 .1 .1"/>
      <body pos="0 0 1">
        <joint type="ball" damping=".25"/>
        <geom size=".1"/>
        <body pos="0 0 1">
          <joint name="arm" type="hinge" damping=".23" stiffness="3" springref="-.21"
                 actuatorfrcrange="-1.1 .8"/>
          <joint name="rail" type="slide" damping=".15" stiffness="4" springref=".19"/>
          <geom size=".1"/>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor joint="arm" gear="-2" ctrlrange="-.35 .4"/>
    <position joint="arm" kp="6" kv=".45" gear=".6" forcerange="-1 .9"/>
    <velocity joint="rail" gear="-1.5" kv=".7" group="2"/>
    <general jointinparent="rail" gear="1.1" gaintype="affine" gainprm="1 .3 -.8"
             biastype="affine" biasprm="-.5 .4 .1"/>
  </actuator>
</mujoco>
"""


class ForcesTest(unittest.TestCase):
    def _check_reference(self, model: mujoco.MjModel) -> None:
        rng = np.random.default_rng(173)
        count = 17
        qpos = np.tile(model.qpos0, (count, 1))
        qpos[:, -2:] = rng.uniform(-0.4, 0.4, size=(count, 2))
        qvel = rng.normal(size=(count, model.nv))
        ctrl = rng.normal(size=(count, model.nu))
        data = mujoco.MjData(model)
        expected = []
        for pos, vel, control in zip(qpos, qvel, ctrl, strict=True):
            data.qpos[:] = pos
            data.qvel[:] = vel
            data.ctrl[:] = control
            mujoco.mj_forward(model, data)
            expected.append(
                (data.qfrc_passive.copy(), data.qfrc_actuator.copy(), data.actuator_force.copy())
            )

        device = os.environ.get("MJW_TEST_DEVICE", "cpu")
        dtype = torch.float64 if device == "cpu" else torch.float32
        target_device = resolve_device(device, dtype)
        forces = Forces(model, target_device, dtype)
        inputs = tuple(
            torch.tensor(x, dtype=dtype, device=target_device) for x in (qpos, qvel, ctrl)
        )
        actual = forces.compute(*inputs)
        tol = 1e-12 if device == "cpu" else 2e-6
        for values, target in zip(actual, zip(*expected, strict=True), strict=True):
            np.testing.assert_allclose(values.cpu().numpy(), np.stack(target), atol=tol, rtol=tol)
        np.testing.assert_array_equal(
            inputs[2].cpu().numpy(), ctrl.astype(inputs[2].cpu().numpy().dtype)
        )

    def test_mixed_transmissions_and_shared_joint_limits(self) -> None:
        self._check_reference(mujoco.MjModel.from_xml_string(_MODEL))

    def test_motor_only(self) -> None:
        xml = _MODEL.split("<position")[0] + "</actuator></mujoco>"
        self._check_reference(mujoco.MjModel.from_xml_string(xml))

    def test_without_actuators(self) -> None:
        xml = _MODEL.split("<actuator>")[0] + "</mujoco>"
        self._check_reference(mujoco.MjModel.from_xml_string(xml))

    def test_disable_flags(self) -> None:
        model = mujoco.MjModel.from_xml_string(_MODEL)
        for flag in ("ACTUATION", "CLAMPCTRL", "PASSIVE", "SPRING", "DAMPER"):
            bit = getattr(mujoco.mjtDisableBit, f"mjDSBL_{flag}", None)
            if bit is not None:
                with self.subTest(flag=flag):
                    model.opt.disableflags = int(bit)
                    self._check_reference(model)
        model.opt.disableflags = 0
        model.opt.disableactuator = 1 << 2
        self._check_reference(model)

    def test_unsupported_models_fail_at_compilation(self) -> None:
        for attribute, replacement, diagnostic in [
            ('type="ball"', 'type="ball" stiffness="1"', "springs"),
            ("<body>", '<body gravcomp="1">', "compensation"),
            ('gaintype="affine"', 'dyntype="filter" dynprm=".4"', "Stateful"),
        ]:
            with self.subTest(feature=diagnostic):
                model = mujoco.MjModel.from_xml_string(_MODEL.replace(attribute, replacement))
                with self.assertRaisesRegex(NotImplementedError, diagnostic):
                    Forces(model, torch.device("cpu"), torch.float64)
