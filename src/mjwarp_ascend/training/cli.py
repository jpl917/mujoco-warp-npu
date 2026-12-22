"""Train the asymmetric visual policy locally, or via one torchrun process per NPU."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

import torch
from torch import distributed as dist

from ..camera import DEFAULT_IMAGE_SIZE
from ..environments import EnvConfig, VisualEnv
from ..model import resolve_device
from .demonstrations import pretrain
from .ppo import PPO, PPOConfig


def _parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=("servo", "navigation", "grasp"), default="servo")
    p.add_argument("--device", default="npu:0")
    p.add_argument(
        "--backend", choices=("tensor", "triton", "spatialrt", "lightfield"), default="tensor"
    )
    p.add_argument("--worlds", type=int, default=64)
    p.add_argument("--size", type=int, default=DEFAULT_IMAGE_SIZE)
    p.add_argument("--views", nargs="+", default=["main"])
    p.add_argument("--studio", action="store_true", help="use the detailed task renderer")
    p.add_argument("--graph", action="store_true")
    p.add_argument("--no-randomize", action="store_true")
    p.add_argument("--substeps", type=int, default=4)
    p.add_argument("--camera-stride", type=int, default=1)
    p.add_argument("--episode-steps", type=int, default=128)
    p.add_argument("--horizon", type=int, default=16)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--minibatch", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--iterations", type=int, default=8, help="physics solver iterations")
    p.add_argument("--updates", type=int, default=10, help="additional PPO updates")
    p.add_argument("--seed", type=int, default=7301)
    p.add_argument("--save-every", type=int, default=10)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--metrics", type=Path, help="write rank-zero JSONL to a new file")
    p.add_argument("--resume", type=Path)
    p.add_argument(
        "--init-actor", type=Path, help="transfer only actor parameters into a fresh run"
    )
    p.add_argument(
        "--initial-std", type=float, help="initial pre-tanh exploration standard deviation"
    )
    p.add_argument("--dagger-rounds", type=int, default=0)
    p.add_argument(
        "--clone-epochs", type=int, default=0, help="pretrain from scripted grasp demonstrations"
    )
    p.add_argument("--eval-steps", type=int, default=0, help="evaluate before and after training")
    return p


def _sync(device):
    if device.type == "npu":
        torch.npu.synchronize(device)


@torch.no_grad()
def evaluate(trainer: PPO, steps: int, seed: int) -> dict:
    """Measure deterministic actions on held-out initial states, one episode per world."""
    torch.manual_seed(seed)
    env = trainer.env
    env.reset()
    alive = torch.ones_like(env.age, dtype=torch.bool)
    won = torch.zeros_like(alive)
    score = torch.zeros_like(env.data.time)
    for _ in range(steps):
        obs = env.observe()
        action = trainer.model.actor(obs.rgb, obs.depth, obs.proprio)
        transition = env.advance(action)
        score.add_(transition.reward * alive)
        won.logical_or_(transition.success & alive)
        alive.logical_and_(~(transition.terminated | transition.truncated))
    metrics = torch.stack((score.mean(), won.float().mean()))
    if dist.is_initialized():
        dist.all_reduce(metrics)
        metrics /= dist.get_world_size()
    env.reset()
    return dict(zip(("return", "success_fraction"), metrics.cpu().tolist(), strict=True))


def run(args, device, metrics=None):
    parallel = dist.is_initialized()
    rank = dist.get_rank() if parallel else 0
    workers = dist.get_world_size() if parallel else 1

    def emit(**report):
        if rank == 0:
            line = json.dumps(report, allow_nan=False)
            if metrics is not None:
                print(line, file=metrics, flush=True)
            print(line, flush=True)

    torch.manual_seed(args.seed + rank)
    cfg = EnvConfig(
        task=args.task,
        worlds=args.worlds,
        size=args.size,
        views=tuple(args.views),
        device=str(device),
        backend=args.backend,
        studio=args.studio,
        graph=args.graph,
        substeps=args.substeps,
        camera_stride=args.camera_stride,
        horizon=args.episode_steps,
        randomize=not args.no_randomize,
        iterations=args.iterations,
    )
    ppo = PPOConfig(
        horizon=args.horizon, epochs=args.epochs, minibatch=args.minibatch, learning_rate=args.lr
    )
    trainer = PPO(VisualEnv(cfg), ppo, distributed=parallel)
    if args.resume:
        trainer.load(args.resume)
    if args.init_actor:
        trainer.initialize_actor(args.init_actor)
    if args.initial_std is not None:
        with torch.no_grad():
            trainer.model.actor.log_std.fill_(math.log(args.initial_std))
    emit(
        env=asdict(cfg),
        ppo=asdict(ppo),
        workers=workers,
        rollout_bytes=trainer.buffer.nbytes,
        initial_update=trainer.updates,
        initial_std=args.initial_std,
        actor_transfer=bool(args.init_actor),
        seed=args.seed,
        torch=torch.__version__,
    )
    eval_seed = args.seed + 1000000 + rank
    if args.clone_epochs:
        emit(cloning=pretrain(trainer, args.clone_epochs, args.dagger_rounds))
        if args.checkpoint:
            trainer.save(args.checkpoint)
    if args.eval_steps:
        emit(before=evaluate(trainer, args.eval_steps, eval_seed))
        torch.manual_seed(args.seed + rank)
        trainer.env.reset()
    for i in range(args.updates):
        _sync(device)
        start = time.perf_counter()
        trainer.collect()
        _sync(device)
        mid = time.perf_counter()
        stats = trainer.update()
        values = torch.stack(list(stats.values()))
        if parallel:
            dist.all_reduce(values)
            values[:5] /= workers
        numbers = values.cpu().tolist()
        _sync(device)
        end = time.perf_counter()
        emit(
            update=trainer.updates,
            collect_s=mid - start,
            optimize_s=end - mid,
            transitions_per_s=trainer.samples * workers / (end - start),
            **dict(zip(stats, numbers, strict=True)),
        )
        if (
            rank == 0
            and args.checkpoint
            and ((i + 1) % args.save_every == 0 or i + 1 == args.updates)
        ):
            trainer.save(args.checkpoint)
    if args.eval_steps and args.updates:
        emit(after=evaluate(trainer, args.eval_steps, eval_seed))


def main():
    parser = _parser()
    args = parser.parse_args()
    if (
        args.updates < 0
        or args.clone_epochs < 0
        or args.updates + args.clone_epochs < 1
        or args.save_every < 1
        or args.eval_steps < 0
    ):
        parser.error(
            "require training updates or cloning, positive save-every and nonnegative eval-steps"
        )
    if args.dagger_rounds < 0 or (args.dagger_rounds and not args.clone_epochs):
        parser.error("DAgger requires --clone-epochs and nonnegative rounds")
    parallel = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if args.resume and (args.init_actor or args.initial_std is not None):
        parser.error("resume restores the actor and its exploration settings")
    if args.initial_std is not None and not math.exp(-4) <= args.initial_std <= math.e:
        parser.error("initial-std must be between exp(-4) and exp(1)")
    if args.clone_epochs and (parallel or args.resume or args.task != "grasp"):
        parser.error("cloning requires a fresh single-device grasp run")
    device = resolve_device(
        f"npu:{os.environ['LOCAL_RANK']}" if parallel else args.device, torch.float32
    )
    if device.type == "npu":
        torch.npu.set_device(device)
    if parallel:
        dist.init_process_group("hccl")
    try:
        with ExitStack() as stack:
            metrics = None
            if args.metrics and (not parallel or dist.get_rank() == 0):
                args.metrics.parent.mkdir(parents=True, exist_ok=True)
                metrics = stack.enter_context(args.metrics.open("x", encoding="utf-8"))
            run(args, device, metrics)
    finally:
        if parallel:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
