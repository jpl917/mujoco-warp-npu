"""Ascend C control loop for the pinned Panda workcell, ABI v1."""

import ctypes
import hashlib
import os
from pathlib import Path

import mujoco
import numpy as np
import torch

_MODEL = "3f534811bdc304e589c370d1e53f2653e7a1483a5bc882df3395b26cf2fcefec"


def _rotation(quat):
    matrix = np.empty(9)
    mujoco.mju_quat2Mat(matrix, quat)
    return matrix.reshape(3, 3).T.ravel()


def parameters(env):
    """Pack model constants once, in the same order as native/panda/step.cpp."""
    m = env.host
    solver = env.model.constraints
    xml = Path(__file__).parents[1] / "tasks" / "panda.xml"
    if hashlib.sha256(xml.read_text(encoding="utf8").encode()).hexdigest() != _MODEL:
        raise ValueError("Panda physics v1 requires the bundled, unchanged panda.xml")
    expected = [(i, j) for i in range(5) for j in range(i + 1, 6) if (i, j) != (1, 2)]
    if [pair.geoms for pair in solver.pairs] != expected or solver.iterations != 8:
        raise ValueError("unexpected Panda contact layout")
    data = np.zeros(512, np.float32)
    for i in range(2, 12):
        j = (i - 2) * 32
        data[j : j + 28] = np.r_[
            m.body_pos[i],
            _rotation(m.body_quat[i]),
            m.body_ipos[i],
            _rotation(m.body_iquat[i]),
            m.body_inertia[i],
            m.body_mass[i],
        ]
    for i, limit in enumerate(solver.limits):
        j = 320 + 8 * i
        data[j : j + 7] = [
            m.dof_armature[i],
            m.actuator_gainprm[i, 0],
            -m.actuator_biasprm[i, 2],
            m.actuator_forcerange[i, 1],
            limit.low,
            limit.high,
            limit.inv,
        ]
    data[392:404].reshape(3, 4)[:] = np.column_stack((m.body_mass[12:], m.body_inertia[12:]))
    data[404:440].reshape(6, 6)[:] = np.column_stack((m.geom_pos, m.geom_size))
    data[440:454] = [pair.inv for pair in solver.pairs]
    return data


class NativeControl:
    """Run five substeps per action. Buffers belong to the creating NPU stream."""

    def __init__(self, env):
        if env.device.type != "npu" or os.getenv("TASK_QUEUE_ENABLE") != "0":
            raise ValueError("Ascend C Panda requires NPU and TASK_QUEUE_ENABLE=0")
        if torch.npu.current_device() != env.device.index:
            raise ValueError("select the current NPU before constructing PandaEnv")
        if env.data.nworld > 65535:
            raise ValueError("Ascend C Panda supports at most 65535 worlds per launch")
        default = Path(__file__).resolve().parents[3] / "build" / "panda"
        root = Path(os.environ.get("MJW_PANDA_DIR", default)).resolve()
        lib = root / "lib" / "libpanda_step.so"
        if not lib.is_file():
            lib = root / "libpanda_step.so"
        if not lib.is_file():
            raise RuntimeError("Run scripts/build-panda.sh and set MJW_PANDA_DIR to build/panda")
        self.library = ctypes.CDLL(str(lib))
        self.launch = self.library.mjw_panda_control_v1
        self.launch.restype = None
        self.launch.argtypes = [ctypes.c_uint32] + [ctypes.c_void_p] * 4
        self.params = torch.tensor(parameters(env), device=env.device)
        self.inputs = torch.zeros((env.data.nworld, 192), device=env.device, dtype=torch.float32)
        self.outputs = torch.empty((env.data.nworld, 88), device=env.device, dtype=torch.float32)
        self.stream = torch.npu.current_stream(env.device)

    def advance(self, d):
        if (
            torch.npu.current_device() != d.qpos.device.index
            or torch.npu.current_stream(d.qpos.device).npu_stream != self.stream.npu_stream
        ):
            raise RuntimeError("Panda physics must run on its creating stream")
        x = self.inputs
        x[:, :30].copy_(d.qpos)
        x[:, 30:57].copy_(d.qvel)
        x[:, 57:66].copy_(d.ctrl)
        x[:, 66:72].copy_(d.geom_friction[:, :, 0])
        x[:, 72:99].copy_(d.qfrc_applied)
        x[:, 99:189].copy_(d.xfrc_applied.flatten(1))
        y = self.outputs
        self.launch(
            x.shape[0], self.stream.npu_stream, self.params.data_ptr(), x.data_ptr(), y.data_ptr()
        )
        d.qpos.copy_(y[:, :30])
        d.qvel.copy_(y[:, 30:57])
        d.qacc.copy_(y[:, 57:84])
        d.qacc_warmstart.copy_(d.qacc)
        d.time.add_(0.01)
