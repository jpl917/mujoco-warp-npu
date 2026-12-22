"""Parallel control tasks with decoupled simulation, camera and policy clocks."""

from __future__ import annotations

from dataclasses import dataclass
from importlib.resources import files
from typing import NamedTuple

import mujoco
import torch
from torch import Tensor

from ..camera import DEFAULT_IMAGE_SIZE
from ..forward import step
from ..graph import StepGraph
from ..model import make_data, put_model
from ..rendering.graph import CameraGraph
from ..rendering.observations import Imager
from ..rendering.poses import refresh_poses


@dataclass(frozen=True)
class EnvConfig:
    task: str = "servo"
    worlds: int = 64
    size: int = DEFAULT_IMAGE_SIZE
    views: tuple[str, ...] = ("main",)
    device: str = "npu:0"
    backend: str = "tensor"
    graph: bool = False
    substeps: int = 4
    camera_stride: int = 1
    horizon: int = 128
    randomize: bool = True
    iterations: int = 8
    studio: bool = False

    def __post_init__(self):
        if self.task not in ("servo", "navigation", "grasp"):
            raise ValueError("unknown visual task")
        if any(
            type(x) is not int or x < 1
            for x in (self.worlds, self.substeps, self.horizon, self.camera_stride, self.iterations)
        ):
            raise ValueError("counts must be positive integers")
        if not self.views or self.size < 16 or self.size % 8:
            raise ValueError("select cameras and a resolution >=16 divisible by eight")
        if self.graph and not self.device.startswith("npu"):
            raise ValueError("graph capture requires Ascend")


class Observation(NamedTuple):
    rgb: Tensor
    depth: Tensor
    proprio: Tensor
    privileged: Tensor


class Transition(NamedTuple):
    reward: Tensor
    terminated: Tensor
    truncated: Tensor
    success: Tensor
    invalid: Tensor
    final_state: Tensor


def _norm(x: Tensor) -> Tensor:
    return x.square().sum(-1).sqrt()


class VisualEnv:
    """Batched environment. Call observe before advance. Reset is automatic per world.

    Camera views can alias graph outputs. Store rollout samples before advancing.
    Only the critic may access privileged and final_state.
    """

    def __init__(self, config: EnvConfig):
        self.cfg = config
        self.task = config.task
        asset = files("mjwarp_ascend.tasks").joinpath(self.task + ".xml")
        self.host = mujoco.MjModel.from_xml_string(asset.read_text(encoding="utf-8"))
        m = put_model(self.host, device=config.device, iterations=config.iterations)
        self.model = m
        d = make_data(m, config.worlds)
        self.data = d
        self.device = m.device
        if config.backend == "lightfield":
            if config.studio or self.task != "grasp":
                raise ValueError("Mode B requires the grasp workcell")
            from ..panda.camera import LightField

            self.camera = LightField(self, config.views, config.size)
        elif config.backend == "spatialrt":
            if config.studio or self.task != "grasp":
                raise ValueError("SpatialRT is an independent grasp workcell backend")
            from ..rendering.spatialrt import WorkcellCamera

            self.camera = WorkcellCamera(
                self.host, config.views, config.size, device=m.device, worlds=config.worlds
            )
        elif config.studio:
            from ..rendering.studio import StudioCamera

            self.camera = StudioCamera(
                self.host,
                asset.read_text(encoding="utf-8"),
                self.task,
                config.views,
                config.size,
                device=m.device,
                backend=config.backend,
            )
        else:
            self.camera = Imager(
                self.host,
                config.views,
                config.size,
                config.size,
                device=m.device,
                backend=config.backend,
            )
        self.style = self.camera.appearance(config.worlds)
        self.actions = 4 if self.task == "grasp" else 2
        self.previous = d.qpos.new_zeros(config.worlds, self.actions)
        self.age = torch.zeros(config.worlds, device=m.device, dtype=torch.int32)
        self.held = torch.zeros_like(self.age)
        self._tick = 0
        self._image = None
        self._fresh = self.age.bool()
        self._start = m.qpos0.expand_as(d.qpos).clone()
        self._target = d.mocap_pos.clone()
        self._friction = m.geom_friction.expand_as(d.geom_friction).clone()
        self._initialize_worlds(torch.ones_like(self._fresh))
        self.proprio_size = self._proprio().shape[1]
        self.state_size = self._state().shape[1]
        self.step_graph = StepGraph(m, d) if config.graph else None
        self.camera_graph = None
        if config.graph and config.backend not in ("spatialrt", "lightfield"):
            tile = max(1, 2097152 // (len(config.views) * config.size**2))
            if config.studio and config.worlds > tile:
                from ..rendering.tiled_graph import TiledCameraGraph

                self.camera_graph = TiledCameraGraph(m, d, self.camera, self.style, tile)
            else:
                self.camera_graph = CameraGraph(m, d, self.camera, self.style)

    def _noise(self, *shape: int) -> Tensor:
        return torch.rand((self.cfg.worlds, *shape), device=self.device) * 2.0 - 1.0

    @torch.no_grad()
    def _initialize_worlds(self, mask: Tensor) -> None:
        """Reset integration inputs for these three stateless, plugin-free models."""
        d = self.data
        q = self._start
        target = self._target
        if self.task == "servo":
            q[:, :2] = self._noise(2) * 0.24
            target[:, 0, :2] = self._noise(2) * 0.43
            close = _norm(target[:, 0, :2] - q[:, :2]) < 0.12
            target[:, 0, 0] = torch.where(
                close, torch.where(q[:, 0] > 0, -0.32, 0.32), target[:, 0, 0]
            )
        elif self.task == "navigation":
            q[:, 0] = self._noise() * 0.65
            q[:, 1] = -1.2
            q[:, 2] = self._noise() * 0.3
            target[:, 0, 0] = self._noise() * 1.15
            target[:, 0, 1] = 1.6 + self._noise() * 0.27
        else:
            q[:, 2] = 0.18
            q[:, 5:7] = self._noise(2) * 0.115
        d.qpos.copy_(torch.where(mask[:, None], q, d.qpos))
        for x in (d.qvel, d.qacc, d.qacc_warmstart, d.ctrl, self.previous):
            x.copy_(torch.where(mask[:, None], 0.0, x))
        if self.model.nmocap:
            d.mocap_pos.copy_(torch.where(mask[:, None, None], target, d.mocap_pos))
        self.age.masked_fill_(mask, 0)
        self.held.masked_fill_(mask, 0)
        d.time.masked_fill_(mask, 0.0)
        self._fresh.logical_and_(~mask)
        if self.cfg.randomize:
            tint = 1 + 0.22 * self._noise(self.model.ngeom, 3)
            light = 1 + 0.15 * self._noise(1, 1)
            jitter = 0.008 * self._noise(self.camera.views, 3)
            if self.cfg.backend in ("spatialrt", "lightfield"):
                jitter.zero_()
            friction = self._friction * (1 + 0.2 * self._noise(self.model.ngeom, 1))
            for buf, new in (
                (self.style.tint, tint * light),
                (self.style.translation, jitter),
                (d.geom_friction, friction),
            ):
                buf.copy_(torch.where(mask[:, None, None], new, buf))

    def reset(self) -> None:
        self._initialize_worlds(torch.ones_like(self._fresh))
        self._tick = 0
        self._image = None

    def _proprio(self) -> Tensor:
        d = self.data
        if self.task == "navigation":
            yaw = d.qpos[:, 2]
            x, y, turn = d.qvel.unbind(1)
            sensors = torch.stack(
                (x * yaw.cos() + y * yaw.sin(), y * yaw.cos() - x * yaw.sin(), turn), 1
            )
        else:
            n = 5 if self.task == "grasp" else 2
            sensors = torch.cat((d.qpos[:, :n], d.qvel[:, :n]), 1)
            if self.task == "grasp":
                sensors = torch.cat((sensors, d.time[:, None]), 1)
        return torch.cat((sensors, self.previous, self._fresh[:, None].float()), 1)

    def _state(self) -> Tensor:
        d = self.data
        parts = [d.qpos, d.qvel]
        if self.model.nmocap:
            parts.append(d.mocap_pos[:, 0])
        if self.task == "grasp":
            parts.append(self.held[:, None].float())
        return torch.cat(parts, 1)

    @torch.no_grad()
    def render(self):
        if self.cfg.backend == "lightfield":
            return self.camera.capture(self.style)
        if self.camera_graph is not None:
            return self.camera_graph.replay()
        refresh_poses(self.model, self.data)
        return self.camera.capture(self.data, self.style)

    @torch.no_grad()
    def observe(self) -> Observation:
        if self._image is None or self._tick % self.cfg.camera_stride == 0:
            image = self.render()
            self._image = (image.rgb.flatten(1, 2), image.depth)
            self._fresh.fill_(True)
            rgb, depth = self._image
        else:
            # Never expose the previous episode when a reset falls between frames.
            rgb, depth = (torch.where(self._fresh[:, None, None, None], x, 0) for x in self._image)
        return Observation(rgb, depth, self._proprio(), self._state())

    def _distance(self) -> Tensor:
        q = self.data.qpos
        if self.task == "grasp":
            return _norm(q[:, :3] - q[:, 5:8])
        return _norm(q[:, :2] - self.data.mocap_pos[:, 0, :2])

    def _control(self, action: Tensor) -> None:
        d = self.data
        if self.task == "servo":
            d.ctrl.copy_(action)
        elif self.task == "navigation":
            speed, turn = action.unbind(1)
            yaw = d.qpos[:, 2]
            d.ctrl.copy_(torch.stack((-speed * yaw.sin(), speed * yaw.cos(), 2 * turn), 1))
        else:
            d.ctrl[:, :3].copy_(d.qpos[:, :3] + 0.05 * action[:, :3])
            d.ctrl[:, 3:].copy_(0.0275 * (action[:, 3:] + 1))

    def physics(self) -> None:
        if self.step_graph is None:
            step(self.model, self.data, nstep=self.cfg.substeps)
        else:
            for _ in range(self.cfg.substeps):
                self.step_graph.replay()

    @torch.no_grad()
    def advance(self, action: Tensor) -> Transition:
        if (
            action.shape != self.previous.shape
            or action.device != self.device
            or action.dtype != torch.float32
        ):
            raise ValueError("action must match [worlds,actions], device and float32 dtype")
        invalid = ~torch.isfinite(action).all(1)
        action = torch.where(invalid[:, None], 0.0, action.clamp(-1, 1))
        before = self._distance()
        self._control(action)
        self.physics()
        self.age.add_(1)
        self._tick += 1
        d = self.data
        invalid = invalid | d.invalid()
        distance = self._distance()
        reward = 8 * (before - distance) - 0.002 * action.square().sum(-1) - 0.002
        reward = reward - 0.003 * (action - self.previous).square().sum(-1)
        self.previous.copy_(action)
        if self.task == "grasp":
            height = d.qpos[:, 7]
            close = (d.qpos[:, 3:5] > 0.025).all(-1)
            stable = (height > 0.135) & (distance < 0.055) & close & (_norm(d.qvel[:, 5:8]) < 0.35)
            self.held.copy_(torch.where(stable, self.held + 1, 0))
            success = self.held >= 4
            failed = (height < -0.03) | (_norm(d.qpos[:, 5:7]) > 0.36)
            reward = reward + (0.15 - distance).clamp_min(0) + ((height - 0.041) * 4).clamp(0, 0.5)
        elif self.task == "navigation":
            success = distance < 0.25
            failed = (d.qpos[:, :2].abs() > 2.6).any(-1)
            reward = reward - 0.08 * (_norm(d.qfrc_constraint) > 0.01)
        else:
            success = distance < 0.055
            failed = (d.qpos[:, :2].abs() > 0.64).any(-1)
        success = success & ~invalid & ~failed
        terminated = success | failed | invalid
        truncated = (self.age >= self.cfg.horizon) & ~terminated
        reward = torch.where(invalid, -5.0, reward + success * 5.0 - failed * 2.0)
        final = torch.where(invalid[:, None], 0.0, self._state())
        self._initialize_worlds(terminated | truncated)
        return Transition(reward, terminated, truncated, success, invalid, final)
