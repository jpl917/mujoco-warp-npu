"""Batched joint control and paired lift / place tasks using real simulated contact."""

from __future__ import annotations

import atexit
import weakref
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path

import mujoco
import numpy as np
import torch

from ..forward import step
from ..graph import StepGraph
from ..model import make_data, put_model
from ..rendering.poses import refresh_poses

OBJECTS = ("FoamBrick", "GelatinBox", "TomatoSoupCan")
NAMES = ("foam brick", "gelatin box", "tomato soup can")
INSTRUCTIONS = tuple(
    prompt.format(item)
    for prompt in (
        "Lift the {} and hold it above the table.",
        "Move the {} to the blue strip and release it.",
    )
    for item in NAMES
)
HOME = np.array([0, -0.4, 0, -2.25, 0, 1.85, 0.785398])
ROOT = Path(__file__).parents[1] / "tasks"


def inverse(model, goal, seed):
    """Solve a downward tool pose by damped least squares, off the stepping path."""
    d = mujoco.MjData(model)
    d.qpos[:7] = seed
    joint = model.jnt_range[:7]
    jp, jr = np.empty((2, 3, model.nv))
    for _ in range(80):
        mujoco.mj_kinematics(model, d)
        mujoco.mj_comPos(model, d)
        i = model.body("hand").id
        r = d.xmat[i].reshape(3, 3)
        point = d.xpos[i] + 0.101 * r[:, 2]
        error = np.r_[goal - point, 0.5 * np.cross(r.T, np.diag([1.0, -1.0, -1.0])).sum(0)]
        if np.linalg.norm(error) < 1e-5 and r[2, 2] < -0.999:
            return d.qpos[:7].copy()
        mujoco.mj_jac(model, d, jp, jr, point, i)
        j = np.vstack((jp[:, :7], jr[:, :7]))
        delta = j.T @ np.linalg.solve(j @ j.T + 0.0003 * np.eye(6), error)
        d.qpos[:7] = np.clip(
            d.qpos[:7] + np.clip(delta, -0.12, 0.12), joint[:, 0] + 0.02, joint[:, 1] - 0.02
        )
    raise ValueError(f"unreachable TCP goal {goal}")


@lru_cache(maxsize=1)
def paths():
    """Joint targets in radians plus finger half-gap for six tasks at three slots."""
    m = mujoco.MjModel.from_xml_path(str(ROOT / "panda.xml"))
    home = inverse(m, np.array([0.49, 0, 0.23]), HOME)
    tracks = []
    for task in range(6):
        obj = task % 3
        # The palm extends 66 mm below the flange, leaving only 35 mm
        # between the pad centre and the underside of the hand.
        z = (0.026, 0.045, 0.074)[obj]
        carry = (0.18, 0.19, 0.205)[obj]
        gap = (0.016, 0.005, 0.023)[obj]
        for y in (-0.155, 0.0, 0.155):
            q = home.copy()
            rows = [(0, np.r_[home, 0.039])]
            for t, x, h, width in [
                (45, 0.49, 0.20, 0.039),
                (100, 0.49, z, 0.039),
                (115, 0.49, z, 0.039),
                (142, 0.49, z, gap),
                (155, 0.49, z, gap),
                (215, 0.49, carry, gap),
                (235, 0.49, carry, gap),
                (284, 0.625, carry, gap),
                (330, 0.625, z + 0.004, gap),
                (355, 0.625, z + 0.004, 0.039),
                (400, 0.625, 0.18, 0.039),
            ]:
                if task < 3 and t > 235:
                    rows.append((400, rows[-1][1]))
                    break
                q = inverse(m, np.array([x, y, h]), q)
                rows.append((t, np.r_[q, width]))
            path = []
            for (a, u), (b, v) in zip(rows[:-1], rows[1:], strict=True):
                # Smooth joint targets between the solved Cartesian waypoints.
                for k in range(1, b - a + 1):
                    s = k / (b - a)
                    path.append(u + (v - u) * s * s * (3 - 2 * s))
            tracks.append(path)
    return np.array(tracks, np.float32)


class PandaEnv:
    """Advance [B,8] absolute joint/finger targets at 100 Hz of simulation time.

    Automatic selection enables fused linear solves on Ascend when Triton is
    installed. Set fused_solve=False for the portable tensor implementation.

    physics="ascendc" selects the dedicated five-substep controller. It
    bypasses StepGraph and updates qpos, qvel, qacc, warmstart and time.
    Cameras refresh poses themselves. Call forward before reading other
    derived buffers such as body transforms, forces or the mass matrix.
    """

    def __init__(
        self,
        worlds=6,
        device="npu:0",
        *,
        graph=True,
        seed=4171,
        fused_solve: bool | None = None,
        physics="tensor",
    ):
        if type(worlds) is not int or worlds < 1:
            raise ValueError("positive world count required")
        self.host = mujoco.MjModel.from_xml_path(str(ROOT / "panda.xml"))
        if physics not in ("tensor", "ascendc"):
            raise ValueError("expected tensor or ascendc physics")
        if physics == "ascendc":
            if fused_solve:
                raise ValueError("Triton linear solves only apply to tensor physics")
            fused_solve = False
        if fused_solve is None:
            fused_solve = str(device).startswith("npu") and find_spec("triton") is not None
        self.model = put_model(self.host, device=device, iterations=8, fused_solve=fused_solve)
        self.data = make_data(self.model, worlds)
        self.device = self.model.device
        self.rng = np.random.default_rng(seed)
        self._paths = torch.tensor(paths(), device=self.device)
        self._limits = torch.tensor(
            self.host.jnt_range[:8], device=self.device, dtype=torch.float32
        )
        self._initial = self.model.qpos0.expand_as(self.data.qpos).clone()
        self._target_index = torch.arange(worlds, device=self.device)
        self.reset()
        self.native = None
        if physics == "ascendc":
            from .native import NativeControl

            self.native = NativeControl(self)
        self.graph = (
            StepGraph(self.model, self.data)
            if self.native is None and graph and self.device.type == "npu"
            else None
        )
        if self.graph is not None or self.native is not None:
            atexit.register(_release_graph, weakref.ref(self))

    def close(self):
        if self.graph is not None or self.native is not None:
            torch.npu.synchronize(self.device)
            self.graph = None
            self.native = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @torch.no_grad()
    def reset(self, tasks=None):
        n = self.data.nworld
        ids = np.arange(n) % 6 if tasks is None else np.asarray(tasks)
        if ids.shape != (n,) or ids.dtype.kind not in "iu" or not np.all((ids >= 0) & (ids < 6)):
            raise ValueError("one integer task in [0,5] required per world")
        self.instructions = [INSTRUCTIONS[k] for k in ids]
        slots = np.stack([self.rng.permutation(3) for _ in ids])
        self.slots = slots
        self.ids = ids.copy()
        selected = slots[np.arange(n), ids % 3]
        self._choice = torch.as_tensor(ids % 3, device=self.device, dtype=torch.long)
        self._places = torch.as_tensor(ids >= 3, device=self.device)
        self._trajectory = self._paths.index_select(
            0, torch.as_tensor(ids * 3 + selected, device=self.device, dtype=torch.long)
        )
        d = self.data
        d.qpos.copy_(self._initial)
        d.qpos[:, :7] = self._paths[1, 0, :7]
        d.qpos[:, 7:9] = 0.039
        d.qpos[:, 10::7] = torch.as_tensor(
            (slots - 1) * 0.155, device=self.device, dtype=torch.float32
        )
        for x in (d.qvel, d.qacc, d.qacc_warmstart, d.time):
            x.zero_()
        d.ctrl.copy_(d.qpos[:, :9])
        self.lifted = torch.zeros(n, device=self.device, dtype=torch.bool)
        self.held = torch.zeros(n, device=self.device, dtype=torch.int32)
        self.tick = 0
        refresh_poses(self.model, d)

    @property
    def state(self):
        return torch.cat((self.data.qpos[:, :9], self.data.qvel[:, :9]), 1)

    def expert(self):
        return self._trajectory[:, min(self.tick, 399)].clone()

    @torch.no_grad()
    def advance(self, action):
        if (
            action.shape != (self.data.nworld, 8)
            or action.device != self.device
            or action.dtype != torch.float32
        ):
            raise ValueError("expected FP32 [worlds,8] on simulator device")
        d = self.data
        bad = ~torch.isfinite(action).all(1)
        a = torch.where(bad[:, None], d.ctrl[:, :8], action)
        a = torch.minimum(torch.maximum(a, self._limits[:, 0]), self._limits[:, 1])
        d.ctrl[:, :8].copy_(a)
        d.ctrl[:, 8].copy_(a[:, 7])
        if self.native is not None:
            self.native.advance(d)
        elif self.graph is None:
            step(self.model, d, nstep=5)
        else:
            for _ in range(5):
                self.graph.replay()
        self.tick += 1
        bad = bad | d.invalid()
        pos = d.qpos[:, 9:].reshape(-1, 3, 7)[self._target_index, self._choice, :3]
        speed = (
            d.qvel[:, 9:].reshape(-1, 3, 6)[self._target_index, self._choice, :3].square().sum(-1)
        )
        high = (pos[:, 2] > 0.125) & (speed < 0.03) & (d.qpos[:, 7] < 0.037)
        self.lifted.logical_or_(high & ~bad)
        on_strip = (
            self.lifted
            & ((pos[:, 0] - 0.625).abs() < 0.05)
            & (pos[:, 1].abs() < 0.27)
            & (pos[:, 2] < 0.07)
            & (pos[:, 2] > 0.01)
            & (d.qpos[:, 7] > 0.036)
            & (speed < 0.001)
        )
        stable = torch.where(self._places, on_strip, high) & ~bad
        self.held = torch.where(stable, self.held + 1, 0)
        return self.held >= 10, bad


def _release_graph(ref):
    env = ref()
    if env is not None:
        env.close()
