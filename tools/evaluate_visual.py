"""Paired visual policy evaluation on unseen seeds with an optional image ablation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from mjwarp_ascend.environments import EnvConfig, VisualEnv
from mjwarp_ascend.training import VisualPolicy


@torch.no_grad()
def evaluate(env, actor, steps, seed, blank):
    torch.manual_seed(seed)
    env.reset()
    alive = torch.ones_like(env.age, dtype=torch.bool)
    won = torch.zeros_like(alive)
    bad = torch.zeros_like(alive)
    score = torch.zeros_like(env.data.time)
    for _ in range(steps):
        obs = env.observe()
        if blank:
            action = actor(torch.zeros_like(obs.rgb), torch.zeros_like(obs.depth), obs.proprio)
        else:
            action = actor(obs.rgb, obs.depth, obs.proprio)
        result = env.advance(action)
        score.add_(result.reward * alive)
        won.logical_or_(result.success & alive)
        bad.logical_or_(result.invalid & alive)
        alive.logical_and_(~(result.terminated | result.truncated))
    return {
        "seed": seed,
        "blank": blank,
        "worlds": env.cfg.worlds,
        "success": won.sum().item(),
        "invalid": bad.sum().item(),
        "return": score.mean().item(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--backend", choices=("tensor", "triton", "spatialrt", "lightfield"))
    parser.add_argument("--worlds", type=int, default=256)
    parser.add_argument("--seeds", type=int, nargs="+", default=[913, 1107, 3919])
    parser.add_argument("--studio", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--ablate", action="store_true")
    args = parser.parse_args()
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if args.backend is None:
        args.backend = (
            payload["env"]["backend"]
            if payload["env"]["backend"] in ("spatialrt", "lightfield")
            else "tensor"
        )
    cfg = EnvConfig(
        **(
            payload["env"]
            | dict(worlds=args.worlds, device=args.device, backend=args.backend, graph=args.graph)
        )
    )
    if args.studio is not None:
        from dataclasses import replace

        cfg = replace(cfg, studio=args.studio)
    env = VisualEnv(cfg)
    actor = VisualPolicy(env.camera.views, cfg.size, env.proprio_size, env.actions)
    actor.load_state_dict(
        {k.removeprefix("actor."): v for k, v in payload["model"].items() if k.startswith("actor.")}
    )
    actor.to(env.device).eval()
    metrics = [
        evaluate(env, actor, cfg.horizon, seed, blank)
        for seed in args.seeds
        for blank in ([False, True] if args.ablate else [False])
    ]
    print(
        json.dumps(
            {
                "task": cfg.task,
                "studio": cfg.studio,
                "device": cfg.device,
                "horizon": cfg.horizon,
                "updates": payload["updates"],
                "results": metrics,
            },
            allow_nan=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
