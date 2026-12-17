"""Distil a legacy servo or navigation actor from paired renders of identical states."""

import argparse
import copy
import json
from pathlib import Path

import torch

from mjwarp_ascend.environments import EnvConfig, VisualEnv
from mjwarp_ascend.rendering.graph import CameraGraph
from mjwarp_ascend.rendering.observations import Imager
from mjwarp_ascend.training.ppo import PPO, PPOConfig


@torch.no_grad()
def collect(env, legacy, teacher, student, steps):
    env.reset()
    rows = []
    for _ in range(steps):
        obs = env.observe()
        frame = legacy.replay()
        label = teacher(frame.rgb.flatten(1, 2), frame.depth, obs.proprio)
        rows.append(tuple(t.clone() for t in (obs.rgb, obs.depth.half(), obs.proprio, label)))
        action = label if student is None else student(obs.rgb, obs.depth, obs.proprio)
        env.advance(action)
    return tuple(torch.cat(parts) for parts in zip(*rows, strict=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--worlds", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--seed", type=int, default=8041)
    args = parser.parse_args()
    if args.output.exists() or min(args.rounds, args.epochs, args.worlds) < 1:
        parser.error("use a new output path and positive counts")
    payload = torch.load(args.source, map_location="cpu", weights_only=True)
    cfg = EnvConfig(
        **(
            payload["env"]
            | dict(worlds=args.worlds, device="npu:0", backend="triton", graph=True, studio=True)
        )
    )
    if (
        cfg.task not in ("servo", "navigation")
        or cfg.camera_stride != 1
        or payload["env"].get("studio", False)
    ):
        parser.error("use a legacy servo or navigation checkpoint with camera stride 1")
    torch.manual_seed(args.seed)
    env = VisualEnv(cfg)
    trainer = PPO(env, PPOConfig(**payload["ppo"]))
    trainer.initialize_actor(args.source)
    student = trainer.model.actor
    teacher = copy.deepcopy(student).eval()
    camera = Imager(env.host, cfg.views, cfg.size, cfg.size, device=env.device, backend="triton")
    legacy = CameraGraph(env.model, env.data, camera, env.style)
    archive = []
    for i in range(args.rounds):
        archive.append(collect(env, legacy, teacher, student if i else None, cfg.horizon))
        samples = [torch.cat(parts) for parts in zip(*archive, strict=True)]
        optimizer = torch.optim.Adam(student.parameters(), lr=0.0007 / (i + 1), foreach=False)
        losses = []
        for _ in range(args.epochs):
            batch = []
            for idx in torch.randperm(len(samples[0]), device=env.device).split(512):
                rgb, depth, proprio, action = (x.index_select(0, idx) for x in samples)
                prediction = student(rgb, depth, proprio)
                loss = (prediction - action).square().mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                batch.append(loss.detach())
            losses.append(torch.stack(batch).mean().item())
        print(
            json.dumps(
                dict(task=cfg.task, seed=args.seed, round=i, samples=len(samples[0]), mse=losses),
                allow_nan=False,
            ),
            flush=True,
        )
        trainer.save(args.output)


if __name__ == "__main__":
    main()
