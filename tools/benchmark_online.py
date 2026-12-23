"""Time online Panda physics and RGB capture with scripted joint targets."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from mjwarp_ascend.panda import PandaEnv
from mjwarp_ascend.panda.live import LiveCamera


def summary(ms):
    return dict(mean_ms=round(np.mean(ms), 3), p95_ms=round(np.percentile(ms, 95), 3))


@torch.no_grad()
def run(args):
    torch.npu.set_device(args.device)
    with (
        PandaEnv(
            args.worlds, device=args.device, fused_solve=args.fused_solve, physics=args.physics
        ) as env,
        LiveCamera(env, ("free", "wrist"), rgb_only=True) as cam,
    ):
        print(
            json.dumps(
                dict(
                    worlds=args.worlds,
                    physics=args.physics,
                    device=torch.npu.get_device_name(env.device.index),
                    fused_solve=env.model.fused_solve,
                    pairs=len(env.model.constraints.pairs),
                    iterations=env.model.constraints.iterations,
                    timestep=env.model.timestep,
                )
            ),
            flush=True,
        )
        stream = torch.npu.current_stream()
        for _ in range(3):
            env.advance(env.expert())
            cam.capture()
        env.reset((np.arange(args.worlds) + 5) % 6)
        stream.synchronize()
        physical, render = [], []
        q, v, ok, bad = [], [], [], []
        wall_start = time.perf_counter()
        for _frame in range(args.frames):
            start = time.perf_counter()
            for _ in range(4):
                success, invalid = env.advance(env.expert())
                ok.append(success)
                bad.append(invalid)
            stream.synchronize()
            mid = time.perf_counter()
            rgb = cam.capture()
            stream.synchronize()
            end = time.perf_counter()
            physical.append((mid - start) * 1000)
            render.append((end - mid) * 1000)
            if args.output:
                q.append(env.data.qpos.clone())
                v.append(env.data.qvel.clone())
                stream.synchronize()
        wall = time.perf_counter() - wall_start
        total = np.add(physical, render)
        valid = torch.stack(bad)
        print(
            json.dumps(
                dict(
                    physics=summary(physical),
                    rgb=summary(render),
                    size=list(rgb.shape),
                    frames=args.frames,
                    fps=round(1000 / np.mean(total), 3),
                    total=summary(total),
                    over_40ms=int(np.count_nonzero(total > 40)),
                    wall_fps=round(args.frames / wall, 3),
                    physics_steps_per_s=round(20000 * args.worlds / np.mean(physical), 2),
                    invalid=int(valid.sum()),
                    success=ok[-1].tolist(),
                )
            ),
            flush=True,
        )
        if args.output:
            np.savez(
                args.output,
                qpos=torch.stack(q).cpu().numpy(),
                qvel=torch.stack(v).cpu().numpy(),
                success=torch.stack(ok).cpu().numpy(),
                invalid=valid.cpu().numpy(),
                physics=physical,
                render=render,
            )
        if valid.any():
            raise RuntimeError("invalid simulation state")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="npu:0")
    p.add_argument("--fused-solve", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--physics", choices=("tensor", "ascendc"), default="tensor")
    p.add_argument("--worlds", type=int, default=1)
    p.add_argument("--frames", type=int, default=100, choices=range(1, 101), metavar="1..100")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.worlds < 1:
        p.error("worlds must be positive")
    run(args)
