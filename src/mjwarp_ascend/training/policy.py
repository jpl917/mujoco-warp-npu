"""A deployable RGB-D actor and a separate privileged value network."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


class VisualPolicy(nn.Module):
    """Use only camera frames and measured proprioception to generate actions."""

    def __init__(self, views: int, size: int, proprio: int, actions: int, depth_range: float = 5.0):
        super().__init__()
        if size < 16 or size % 8 or not 0 < depth_range < float("inf"):
            raise ValueError("invalid visual encoder configuration")
        self.depth_range = depth_range
        self.encoder = nn.Sequential(
            nn.Conv2d(views * 4, 16, 5, stride=2, padding=2),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(32 * (size // 8) ** 2, 128),
            nn.ReLU(),
        )
        self.head = nn.Sequential(nn.Linear(128 + proprio, 128), nn.Tanh(), nn.Linear(128, actions))
        self.log_std = nn.Parameter(torch.full((actions,), -0.6))

    def mean(self, rgb: Tensor, depth: Tensor, proprio: Tensor) -> Tensor:
        # All RGB channels followed by one depth channel per view.
        images = torch.cat((rgb.float() / 255.0, (depth.float() / self.depth_range).clamp(0, 1)), 1)
        return self.head(torch.cat((self.encoder(images), proprio), 1))

    def forward(self, rgb: Tensor, depth: Tensor, proprio: Tensor) -> Tensor:
        return self.mean(rgb, depth, proprio).tanh()

    def sample(self, rgb, depth, proprio):
        mean = self.mean(rgb, depth, proprio)
        noise = torch.randn_like(mean)
        scale = self.log_std.clamp(-4, 1)
        raw = mean + noise * scale.exp()
        return raw, _log_prob(noise, scale)

    def evaluate(self, rgb, depth, proprio, raw):
        scale = self.log_std.clamp(-4, 1)
        noise = (raw - self.mean(rgb, depth, proprio)) * (-scale).exp()
        entropy = (scale + 0.5 * math.log(2 * math.pi * math.e)).sum()
        return _log_prob(noise, scale), entropy


def _log_prob(noise: Tensor, log_std: Tensor) -> Tensor:
    # PPO stores the pre-tanh sample. The fixed Jacobian cancels in the ratio.
    return (-0.5 * (noise.square() + math.log(2 * math.pi)) - log_std).sum(-1)


class ActorCritic(nn.Module):
    def __init__(self, env):
        super().__init__()
        self.actor = VisualPolicy(env.camera.views, env.cfg.size, env.proprio_size, env.actions)
        self.critic = nn.Sequential(
            nn.Linear(env.state_size, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )

    def forward(self, rgb, depth, proprio, raw, state):
        logp, entropy = self.actor.evaluate(rgb, depth, proprio, raw)
        return logp, entropy, self.critic(state).squeeze(-1)
