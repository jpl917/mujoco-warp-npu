"""Benchmark batched physics and check a sample of worlds against MuJoCo."""

from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path
from time import perf_counter

import mujoco
import numpy as np
import torch

import mjwarp_ascend as sim
from mjwarp_ascend.graph import StepGraph

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def run(scene: str, args: argparse.Namespace) -> dict:
    host = mujoco.MjModel.from_xml_path(str(EXAMPLES / f"{scene}.xml"))
    m = sim.put_model(host, device=args.device)
    d = sim.make_data(m, nworld=args.worlds)

    def sync() -> None:
        if m.device.type == "npu":
            torch.npu.synchronize(m.device)

    # Keep setup and warm-up outside the measured rollout.
    if args.graph:
        advance = StepGraph(m, d).replay
    else:
        advance = partial(sim.step, m, d)
    for _ in range(args.warmup):
        advance()
    sim.reset_data(m, d)
    ramp = torch.linspace(0.25, 0.9, d.nworld, device=m.device)
    if scene == "slide":
        d.qvel[:, 0].fill_(0.8)
        d.geom_friction[:, :, 0].copy_(ramp[:, None])
    else:
        d.ctrl[:, 0].copy_(ramp)
        d.qpos[:, 1].fill_(-0.15)

    samples = sorted({0, d.nworld // 2, d.nworld - 1})
    inputs = [
        {
            key: getattr(d, key)[i].cpu().numpy().copy()
            for key in ("qpos", "qvel", "ctrl", "geom_friction")
        }
        for i in samples
    ]
    sync()
    start = perf_counter()
    for _ in range(args.steps):
        advance()
    sync()
    elapsed = perf_counter() - start

    if d.invalid().any().item():
        raise FloatingPointError(f"nonfinite state in {scene}")
    np.testing.assert_allclose(d.time.cpu(), args.steps * m.timestep, rtol=1e-4)
    errors = {"qpos": 0.0, "qvel": 0.0}
    for i, initial in zip(samples, inputs, strict=True):
        ref = mujoco.MjData(host)
        host.geom_friction[:] = initial["geom_friction"]
        for key in ("qpos", "qvel", "ctrl"):
            getattr(ref, key)[:] = initial[key]
        mujoco.mj_step(host, ref, nstep=args.steps)
        for key in errors:
            delta = getattr(d, key)[i].cpu().numpy() - getattr(ref, key)
            if not np.isfinite(delta).all():
                raise FloatingPointError(f"nonfinite {key} difference in world {i}")
            errors[key] = max(errors[key], float(np.abs(delta).max()))
    return {
        "model": scene,
        "seconds": elapsed,
        "world_steps_per_second": d.nworld * args.steps / elapsed,
        "mean_batch_ms": elapsed * 1000 / args.steps,
        "reference_worlds": samples,
        "final_state_max_abs_error": errors,
        "passed": errors["qpos"] < 1e-3 and errors["qvel"] < 1e-2,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=["arm", "slide", "both"], default="both")
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--worlds", type=int, default=256)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--steps", type=int, default=128)
    args = parser.parse_args()
    if min(args.steps, args.worlds) < 1 or args.warmup < 0:
        parser.error("worlds and steps must be positive, warmup nonnegative")
    names = ["arm", "slide"] if args.scene == "both" else [args.scene]
    results = [run(scene, args) for scene in names]
    report = {
        "settings": vars(args),
        "torch": torch.__version__,
        "mujoco": mujoco.__version__,
        "cases": results,
        "passed": all(case["passed"] for case in results),
    }
    if args.device.startswith("npu"):
        report["chip"] = torch.npu.get_device_name(torch.device(args.device))
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
