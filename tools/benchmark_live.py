"""Measure synchronized Panda camera latency with changing joint and object poses."""

import argparse
import json
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch

from mjwarp_ascend.camera import DEFAULT_IMAGE_SIZE
from mjwarp_ascend.panda import PandaEnv
from mjwarp_ascend.panda.camera import LightField
from mjwarp_ascend.panda.live import LiveCamera


def measure(capture, env, states, download):
    stream = torch.npu.current_stream(env.device)
    for _ in range(5):
        capture()
    stream.synchronize()
    times = []
    for state in states:
        t = time.perf_counter()
        env.data.qpos[0].copy_(state)
        frame = capture()
        if download and isinstance(frame, torch.Tensor):
            frame.cpu()
        elif download:
            frame.rgb.cpu()
            frame.depth.cpu()
        stream.synchronize()
        times.append((time.perf_counter() - t) * 1000)
    return dict(
        fps=round(1000 / np.mean(times), 2),
        p50_ms=round(np.median(times), 2),
        p95_ms=round(np.percentile(times, 95), 2),
        over_40ms=sum(t > 40 for t in times),
    )


@torch.no_grad()
def benchmark(args):
    with np.load(args.episode, allow_pickle=False) as z:
        q = z["qpos"][:: args.stride].copy()
    if q.ndim != 2 or q.shape[1] != 30 or not len(q) or not np.isfinite(q).all():
        raise ValueError("Expected finite Panda qpos [T,30]")
    with PandaEnv(1, device=args.device, graph=False) as env:
        states = torch.as_tensor(q, device=env.device, dtype=torch.float32)
        for size in args.sizes:
            settings = dict(views=("free", "wrist"), size=size, textured=True)
            ref = LightField(env, **settings)
            with LiveCamera(env, rgb_only=args.rgb_only, **settings) as live:
                for c in (ref, live):
                    c.set_view((0.85, -0.56, 0.45), (0.52, -0.075, 0.13))
                for idx in np.linspace(0, len(q) - 1, 5, dtype=int):
                    env.data.qpos[0].copy_(states[idx])
                    frame = live.capture()
                    expected = ref.capture()
                    if args.rgb_only:
                        torch.testing.assert_close(frame, expected.rgb, rtol=0, atol=0)
                        continue
                    for key in ("rgb", "depth", "eye", "axes"):
                        torch.testing.assert_close(
                            getattr(frame, key), getattr(expected, key), rtol=0, atol=0
                        )
                print(
                    json.dumps(
                        dict(
                            size=size,
                            frames=len(q),
                            rgb_only=args.rgb_only,
                            eager=measure(
                                partial(ref.capture, rgb_only=args.rgb_only), env, states, False
                            ),
                            graph=measure(live.capture, env, states, False),
                            graph_to_host=measure(live.capture, env, states, True),
                        )
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("episode", type=Path)
    p.add_argument("--device", default="npu:0")
    p.add_argument("--sizes", type=int, nargs="+", default=[DEFAULT_IMAGE_SIZE])
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--rgb-only", action="store_true", help="Return and transfer only RGB pixels")
    args = p.parse_args()
    if args.stride < 1:
        p.error("stride must be positive")
    benchmark(args)
