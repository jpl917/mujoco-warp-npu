"""Run identical blocks on four surfaces, with independent friction per world."""

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import torch

import mjwarp_ascend as mjw


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--graph", action="store_true")
    args = parser.parse_args()

    host = mujoco.MjModel.from_xml_path(str(Path(__file__).with_name("slide.xml")))
    m = mjw.put_model(host, device=args.device)
    d = mjw.make_data(m, nworld=4)
    mu = d.qpos.new_tensor([0.2, 0.4, 0.6, 0.8])
    # Change both surfaces: equal-priority friction combines by maximum.
    d.geom_friction[:, :, 0].copy_(mu[:, None])
    d.qvel[:, 0].fill_(0.8)
    if args.graph:
        graph = mjw.StepGraph(m, d)
        for _ in range(200):
            graph.replay()
    else:
        mjw.step(m, d, nstep=200)
    if d.invalid().any().item():
        raise FloatingPointError("nonfinite rollout")
    print(" friction    distance_m    velocity_m_s")
    for friction, distance, speed in torch.stack((mu, d.qpos[:, 0], d.qvel[:, 0]), 1).tolist():
        print(f"{friction:9.2f} {distance:13.6f} {speed:15.6f}")


if __name__ == "__main__":
    main()
