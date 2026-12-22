"""Evaluate a calibrated RGB-D sphere fit and timed grasp without privileged actor inputs."""

import argparse
import json

import torch

from mjwarp_ascend.camera import DEFAULT_IMAGE_SIZE
from mjwarp_ascend.environments import EnvConfig, VisualEnv
from mjwarp_ascend.model import resolve_device
from mjwarp_ascend.training.demonstrations import grasp_sequence
from mjwarp_ascend.training.rgbd_grasp import locate_ball


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="npu:0")
    p.add_argument("--backend", default="triton")
    p.add_argument("--worlds", type=int, default=128)
    p.add_argument("--size", type=int, default=DEFAULT_IMAGE_SIZE)
    p.add_argument("--graph", action="store_true")
    p.add_argument("--seed", type=int, default=913)
    a = p.parse_args()
    device = resolve_device(a.device, torch.float32)
    torch.manual_seed(a.seed)
    env = VisualEnv(
        EnvConfig(
            task="grasp",
            device=str(device),
            backend=a.backend,
            worlds=a.worlds,
            size=a.size,
            horizon=155,
            substeps=5,
            views=("main", "side"),
            graph=a.graph,
        )
    )
    center, valid = locate_ball(env.camera, env.render())
    # Ground truth is only used to report localization error.
    error = (center - env.data.qpos[:, 5:8]).square().sum(-1).sqrt()
    alive = valid.clone()
    success = torch.zeros_like(alive)
    invalid = torch.zeros_like(alive)
    for _ in range(env.cfg.horizon):
        q = env.data.qpos
        action = grasp_sequence(q[:, :2], q[:, 2], env.data.time, center[:, :2])
        out = env.advance(torch.where(alive[:, None], action, 0.0))
        invalid.logical_or_(alive & out.invalid)
        success.logical_or_(alive & out.success)
        alive.logical_and_(~(out.terminated | out.truncated))
    print(
        json.dumps(
            {
                "settings": vars(a),
                "valid": valid.sum().item(),
                "success": success.sum().item(),
                "invalid": invalid.sum().item(),
                "max_valid_error_m": torch.where(valid, error, 0.0).max().item()
                if valid.any()
                else None,
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
