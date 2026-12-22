"""Compare the same dynamic RGB-D scene across PyTorch, Triton and graph replay."""

from __future__ import annotations

import argparse
import json
import time
from importlib.metadata import version
from statistics import median

import torch

from mjwarp_ascend.camera import DEFAULT_IMAGE_SIZE
from mjwarp_ascend.environments import EnvConfig, VisualEnv
from mjwarp_ascend.model import resolve_device
from mjwarp_ascend.rendering.graph import CameraGraph
from mjwarp_ascend.rendering.observations import Imager
from mjwarp_ascend.rendering.poses import refresh_poses


def time_stage(fn, repeats):
    for _ in range(3):
        fn()
    torch.npu.synchronize()
    samples = []
    for _ in range(3):
        start = time.perf_counter()
        for _ in range(repeats):
            fn()
        torch.npu.synchronize()
        samples.append(1000 * (time.perf_counter() - start) / repeats)
    return median(samples)


def measure(task, n, size, views, steps, seed):
    resolve_device("npu:0", torch.float32)
    torch.manual_seed(seed)
    env = VisualEnv(EnvConfig(task=task, worlds=n, size=size, views=views))
    m, d = env.model, env.data
    camera = Imager(env.host, views, size, size, device=m.device, backend="triton")
    graph = CameraGraph(m, d, camera, env.style)

    def eager():
        refresh_poses(m, d)
        return camera.capture(d, env.style)

    ref = env.render()
    actual = graph.replay()
    match = actual.geom_id == ref.geom_id
    delta = (actual.depth - ref.depth).abs()
    pixels = delta.numel()
    colors = (actual.rgb.float() - ref.rgb.float()).abs()
    error = {
        "pixels": pixels,
        "different_ids": int((~match).sum().item()),
        "max_depth": delta.max().item(),
        "max_depth_same_id": torch.where(match, delta, 0.0).max().item(),
        "mean_depth": delta.mean().item(),
        "mean_rgb_byte": colors.mean().item(),
    }
    if (
        not torch.isfinite(actual.depth).all()
        or error["different_ids"] / pixels > 1.0e-4
        or error["mean_depth"] > 1.0e-4
        or error["mean_rgb_byte"] > 0.1
    ):
        raise RuntimeError(f"render drift: {error}")
    del ref, actual, match, colors, delta
    timings = {}
    for name, fn in (("tensor", env.render), ("triton", eager), ("triton_graph", graph.replay)):
        ms = time_stage(fn, steps)
        timings[name] = {"median_batch_ms": ms, "views_per_s": 1000 * n * len(views) / ms}
    return {
        "task": task,
        "worlds": n,
        "resolution": size,
        "cameras": views,
        "timings": timings,
        "error": error,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", default="navigation", choices=("servo", "navigation", "grasp"))
    p.add_argument("--worlds", nargs="+", default=[128, 512, 1024], type=int)
    p.add_argument("--size", type=int, default=DEFAULT_IMAGE_SIZE)
    p.add_argument("--views", nargs="+", default=["main", "side"])
    p.add_argument("--seed", type=int, default=194)
    p.add_argument("--steps", type=int, default=5)
    args = p.parse_args()
    if args.steps < 1:
        p.error("steps must be positive")
    cases = [
        measure(args.task, n, args.size, tuple(args.views), args.steps, args.seed)
        for n in args.worlds
    ]
    print(
        json.dumps(
            dict(
                torch=torch.__version__,
                torch_npu=version("torch-npu"),
                triton_ascend=version("triton-ascend"),
                chip=torch.npu.get_device_name(0),
                steps=args.steps,
                seed=args.seed,
                cases=cases,
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
