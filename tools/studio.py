"""Render paired camera views or time the complete observation path on an Ascend card."""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from mjwarp_ascend.camera import DEFAULT_IMAGE_SIZE
from mjwarp_ascend.environments import EnvConfig, VisualEnv
from mjwarp_ascend.model import resolve_device

TASKS = ("grasp", "navigation", "servo")


def preview(args):
    from PIL import Image

    panels = []
    for detailed in (False, True):
        row = []
        for task in TASKS:
            torch.manual_seed(args.seed)
            env = VisualEnv(
                EnvConfig(
                    task=task,
                    worlds=1,
                    views=("main", "side"),
                    size=args.size * args.samples,
                    studio=detailed,
                    device=args.device,
                    backend=args.backend,
                    randomize=False,
                )
            )
            image = env.render().rgb[0]
            # Pixel integration for offline RGB previews only. Training depth and IDs stay discrete.
            if args.samples > 1:
                image = torch.nn.functional.avg_pool2d(image.float(), args.samples).round().byte()
            row.append(torch.cat(tuple(image.unbind(0)), dim=1))
        panels.append(torch.cat(row, dim=2))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pixels = torch.cat(panels, dim=1).permute(1, 2, 0).contiguous().cpu().numpy()
    Image.fromarray(pixels).save(args.output)


def measure(args, task, worlds, studio):
    torch.manual_seed(args.seed)
    torch.npu.reset_peak_memory_stats()
    env = VisualEnv(
        EnvConfig(
            task=task,
            worlds=worlds,
            views=("main", "side"),
            size=args.size,
            studio=studio,
            device=args.device,
            backend=args.backend,
            graph=args.graph,
        )
    )
    for _ in range(3):
        env.render()
    torch.npu.synchronize()
    runs = []
    for _ in range(3):
        start = time.perf_counter()
        for _ in range(args.steps):
            frame = env.render()
        torch.npu.synchronize()
        runs.append((time.perf_counter() - start) * 1000 / args.steps)
    median = statistics.median(runs)
    if not torch.isfinite(frame.depth).all() or not frame.rgb.any():
        raise RuntimeError("invalid image")
    return dict(
        task=task,
        worlds=worlds,
        studio=studio,
        ms=runs,
        peak_allocated_bytes=torch.npu.max_memory_allocated(),
        median_ms=median,
        views_per_s=2000 * worlds / median,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--backend", choices=("triton", "tensor"), default="triton")
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--seed", type=int, default=372)
    parser.add_argument("--size", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--worlds", nargs="+", type=int, default=[128, 512, 1024])
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=["navigation"])
    parser.add_argument("--output", type=Path, help="save paired RGB previews instead of timing")
    parser.add_argument(
        "--samples", type=int, choices=(1, 2, 3), default=1, help="preview samples per axis"
    )
    args = parser.parse_args()
    if args.steps < 1 or args.size < 16 or args.size % 8:
        parser.error("size must be >=16 and divisible by eight, steps must be positive")
    device = resolve_device(args.device, torch.float32)
    if device.type == "npu":
        torch.npu.set_device(device)
    if args.output:
        preview(args)
        return
    if device.type != "npu":
        parser.error("timing requires Ascend")
    cases = [
        measure(args, t, n, studio)
        for t in args.tasks
        for n in args.worlds
        for studio in (False, True)
    ]
    print(json.dumps(dict(settings=vars(args), cases=cases), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
