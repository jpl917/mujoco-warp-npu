"""Time paired fixed-view rendering including RGB-D conversion and mat shadows."""

import argparse
import json
import statistics
import time

import torch

from mjwarp_ascend.camera import DEFAULT_IMAGE_SIZE
from mjwarp_ascend.environments import EnvConfig, VisualEnv
from mjwarp_ascend.model import resolve_device


def run(size, worlds, steps):
    env = VisualEnv(
        EnvConfig(
            task="grasp",
            device="npu:0",
            backend="spatialrt",
            worlds=worlds,
            size=size,
            views=("main", "side"),
        )
    )
    for _ in range(4):
        env.render()
    torch.npu.synchronize()
    times = []
    for _ in range(3):
        start = time.perf_counter()
        for _ in range(steps):
            frame = env.render()
        torch.npu.synchronize()
        times.append(1000 * (time.perf_counter() - start) / steps)
    if not torch.isfinite(frame.depth).all() or not frame.rgb.any():
        raise RuntimeError("bad frame")
    return dict(
        size=size,
        worlds=worlds,
        batch_ms=times,
        views_per_second=worlds * 2000 / statistics.median(times),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worlds", type=int, nargs="+", default=[128, 512])
    p.add_argument("--size", type=int, nargs="+", default=[DEFAULT_IMAGE_SIZE])
    p.add_argument("--steps", type=int, default=10)
    args = p.parse_args()
    if args.steps < 1:
        p.error("positive steps required")
    device = resolve_device("npu:0", torch.float32)
    torch.npu.set_device(device)
    torch.manual_seed(4171)
    cases = [run(s, b, args.steps) for s in args.size for b in args.worlds]
    print(
        json.dumps(dict(camera_count=2, steps=args.steps, cases=cases), indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    main()
