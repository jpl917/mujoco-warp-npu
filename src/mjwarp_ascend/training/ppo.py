"""Batched on-policy collection and clipped PPO with timeout bootstrapping."""

from __future__ import annotations

import math
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import Tensor
from torch.nn.parallel import DistributedDataParallel

from ..environments import VisualEnv
from .policy import ActorCritic


@dataclass(frozen=True)
class PPOConfig:
    horizon: int = 16
    epochs: int = 2
    minibatch: int = 128
    learning_rate: float = 0.0003
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    entropy: float = 0.002
    max_grad_norm: float = 0.7

    def __post_init__(self):
        if any(type(n) is not int or n < 1 for n in (self.horizon, self.epochs, self.minibatch)):
            raise ValueError("positive integer rollout and batch sizes required")
        if not all(math.isfinite(v) for v in asdict(self).values()):
            raise ValueError("nonfinite PPO parameter")
        if not (0 <= self.gamma <= 1 and 0 <= self.gae_lambda <= 1 and 0 < self.clip < 1):
            raise ValueError("invalid discount, lambda or clipping ratio")
        if min(self.learning_rate, self.max_grad_norm) <= 0 or self.entropy < 0:
            raise ValueError("invalid optimizer parameter")


def advantages(
    rewards: Tensor,
    values: Tensor,
    next_values: Tensor,
    terminated: Tensor,
    truncated: Tensor,
    gamma: float,
    lam: float,
) -> Tensor:
    """Bootstrap timeout values from pre-reset states. Stop traces at both boundaries."""
    delta = rewards + gamma * torch.where(terminated, 0.0, next_values) - values
    carry = (~(terminated | truncated)).float() * (gamma * lam)
    result = torch.empty_like(delta)
    tail = torch.zeros_like(delta[0])
    for t in reversed(range(len(delta))):
        tail = delta[t] + carry[t] * tail
        result[t] = tail
    return result


class _Storage:
    """Preallocate time-major storage on the simulation device, including compact images."""

    def __init__(self, env: VisualEnv, steps: int):
        c = env.cfg

        def empty(*dims, dtype=torch.float32):
            return torch.empty((steps, c.worlds, *dims), device=env.device, dtype=dtype)

        self.rgb = empty(3 * env.camera.views, c.size, c.size, dtype=torch.uint8)
        self.depth = empty(env.camera.views, c.size, c.size, dtype=torch.float16)
        self.proprio = empty(env.proprio_size)
        self.state = empty(env.state_size)
        self.final = empty(env.state_size)
        self.raw = empty(env.actions)
        self.logp = empty()
        self.reward = empty()
        self.terminated = empty(dtype=torch.bool)
        self.truncated = empty(dtype=torch.bool)
        self.success = empty(dtype=torch.bool)
        self.invalid = empty(dtype=torch.bool)

    @property
    def nbytes(self) -> int:
        return sum(x.numel() * x.element_size() for x in vars(self).values())


class PPO:
    """One persistent model, optimizer and rollout buffer per device."""

    def __init__(self, env: VisualEnv, config: PPOConfig, *, distributed: bool = False):
        self.env = env
        self.cfg = config
        self.samples = env.cfg.worlds * config.horizon
        if self.samples < 2 or self.samples % config.minibatch:
            raise ValueError("worlds * horizon must be >=2 and divisible by minibatch")
        self.model = ActorCritic(env).to(env.device)
        self.network = (
            DistributedDataParallel(
                self.model, device_ids=[env.device.index], broadcast_buffers=False
            )
            if distributed
            else self.model
        )
        self.optimizer = torch.optim.Adam(
            self.network.parameters(), lr=config.learning_rate, foreach=False
        )
        self.buffer = _Storage(env, config.horizon)
        self.updates = 0
        self._ready = False

    @torch.no_grad()
    def collect(self) -> None:
        if self._ready:
            raise RuntimeError("consume the previous rollout before collecting again")
        b = self.buffer
        for i in range(self.cfg.horizon):
            obs = self.env.observe()
            b.rgb[i].copy_(obs.rgb)
            b.depth[i].copy_(obs.depth.clamp(0, 65504))
            b.proprio[i].copy_(obs.proprio)
            b.state[i].copy_(obs.privileged)
            raw, logp = self.model.actor.sample(b.rgb[i], b.depth[i], b.proprio[i])
            b.raw[i].copy_(raw)
            b.logp[i].copy_(logp)
            result = self.env.advance(raw.tanh())
            for name in ("reward", "terminated", "truncated", "success", "invalid"):
                getattr(b, name)[i].copy_(getattr(result, name))
            b.final[i].copy_(result.final_state)
        self._ready = True

    @torch.no_grad()
    def _targets(self):
        c, b = self.cfg, self.buffer
        states = torch.cat((b.state, b.final)).flatten(0, 1)
        values, after = self.model.critic(states).view(2, c.horizon, -1).unbind()
        adv = advantages(b.reward, values, after, b.terminated, b.truncated, c.gamma, c.gae_lambda)
        returns = values + adv
        centered = adv - adv.mean()
        normalized = centered / (centered.square().mean() + 1e-8).sqrt()
        return normalized.flatten(), returns.flatten()

    def update(self) -> dict[str, Tensor]:
        if not self._ready:
            raise RuntimeError("collect a fresh rollout before every update")
        self._ready = False
        b, c = self.buffer, self.cfg
        adv, returns = self._targets()
        inputs = [v.flatten(0, 1) for v in (b.rgb, b.depth, b.proprio, b.raw, b.state)]
        rows = []
        for _ in range(c.epochs):
            order = torch.randperm(self.samples, device=self.env.device)
            for idx in order.split(c.minibatch):
                batch = [v.index_select(0, idx) for v in inputs]
                logp, entropy, value = self.network(*batch)
                diff = logp - b.logp.flatten().index_select(0, idx)
                ratio = diff.exp()
                advantage = adv.index_select(0, idx)
                clipped = ratio.clamp(1 - c.clip, 1 + c.clip)
                policy = -torch.minimum(ratio * advantage, clipped * advantage).mean()
                critic = (value - returns.index_select(0, idx)).square().mean()
                loss = policy + 0.5 * critic - c.entropy * entropy
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                grad = torch.nn.utils.clip_grad_norm_(
                    self.network.parameters(),
                    c.max_grad_norm,
                    error_if_nonfinite=True,
                    foreach=False,
                )
                self.optimizer.step()
                rows.append(
                    torch.stack(
                        (
                            policy.detach(),
                            critic.detach(),
                            grad.detach(),
                            (ratio.detach() - 1 - diff.detach()).mean(),
                        )
                    )
                )
        stats = torch.stack(rows).mean(0)
        self.updates += 1
        metrics = dict(
            zip(
                ("policy_loss", "value_loss", "grad_norm", "approx_kl"), stats.unbind(), strict=True
            )
        )
        metrics.update(
            reward=b.reward.mean(),
            ended=(b.terminated | b.truncated).float().sum(),
            successes=b.success.float().sum(),
            invalid=b.invalid.float().sum(),
        )
        return metrics

    def save(self, path: Path) -> None:
        """Atomically publish a model/optimizer checkpoint at a rollout boundary."""
        if self._ready:
            raise RuntimeError("finish the pending PPO update first")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": 1,
            "env": asdict(self.env.cfg),
            "ppo": asdict(self.cfg),
            "updates": self.updates,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            name = Path(tmp.name)
        try:
            torch.save(payload, name)
            os.replace(name, path)
        finally:
            name.unlink(missing_ok=True)

    def _checkpoint(self, path: Path) -> dict:
        if self._ready:
            raise RuntimeError("cannot restore during an active rollout")
        data = torch.load(path, map_location="cpu", weights_only=True)
        old = data["env"]
        if data["format"] != 1 or any(
            old[k] != getattr(self.env.cfg, k) for k in ("task", "size", "views")
        ):
            raise ValueError("incompatible checkpoint or observation layout")
        return data

    def initialize_actor(self, path: Path) -> None:
        """Initialize a fresh optimizer and critic run from a compatible actor."""
        if self.updates:
            raise RuntimeError("transfer requires a new run")
        payload = self._checkpoint(path)
        self.model.actor.load_state_dict(
            {
                name.removeprefix("actor."): v
                for name, v in payload["model"].items()
                if name.startswith("actor.")
            }
        )

    def load(self, path: Path) -> None:
        """Restore weights and optimizer, starting fresh randomized episodes."""
        data = self._checkpoint(path)
        if data["ppo"] != asdict(self.cfg):
            raise ValueError("checkpoint PPO configuration mismatch")
        self.model.load_state_dict(data["model"])
        self.optimizer.load_state_dict(data["optimizer"])
        self.updates = data["updates"]
        self.env.reset()
