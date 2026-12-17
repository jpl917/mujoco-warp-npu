"""Reproduce the three-world Humanoid regression against native MuJoCo."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

import mjwarp_ascend as sim


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--steps", type=int, default=16)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("expected a positive step count")
    xml = Path(__file__).resolve().parents[1] / "tests/assets/humanoid.xml"
    host = mujoco.MjModel.from_xml_path(str(xml))
    m = sim.put_model(host, device=args.device)
    keys = (-1, 0, 1)
    d = sim.make_data(m, len(keys))
    sim.reset_data_keyframe(m, d, torch.tensor(keys, device=m.device))
    d.ctrl[1].fill_(0.04)
    sim.step(m, d, nstep=args.steps)
    q, v = d.qpos.cpu().numpy(), d.qvel.cpu().numpy()
    controls = d.ctrl.cpu().numpy()
    results = []
    for i, key in enumerate(keys):
        ref = mujoco.MjData(host)
        if key >= 0:
            mujoco.mj_resetDataKeyframe(host, ref, key)
        ref.ctrl[:] = controls[i]
        mujoco.mj_step(host, ref, nstep=args.steps)
        results.append(
            {
                "keyframe": key,
                "contacts_cpu": ref.ncon,
                "max_abs_qpos": float(np.max(np.abs(q[i] - ref.qpos))),
                "max_abs_qvel": float(np.max(np.abs(v[i] - ref.qvel))),
            }
        )
    print(
        json.dumps(
            {
                "device": str(m.device),
                "steps": args.steps,
                "nv": m.nv,
                "nu": m.nu,
                "reference": "MuJoCo CPU " + mujoco.__version__,
                "worlds": results,
            },
            indent=2,
            allow_nan=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
