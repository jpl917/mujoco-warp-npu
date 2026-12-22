"""Collect synchronized dual-camera demonstrations in one self-describing directory."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from mjwarp_ascend.camera import DEFAULT_IMAGE_SIZE
from mjwarp_ascend.environments import EnvConfig, VisualEnv
from mjwarp_ascend.model import resolve_device
from mjwarp_ascend.training.demonstrations import grasp_teacher

VIEWS = ("main", "side")
STEPS = 155
INSTRUCTION = "Pick up the orange ball with the parallel gripper and hold it above the mat."


@torch.no_grad()
def collect(env, root):
    n = env.cfg.worlds
    size = env.cfg.size

    def buffer(*shape, dtype=torch.float32):
        return torch.empty(STEPS, n, *shape, dtype=dtype, device=env.device)

    fields = {
        "rgb": buffer(2, size, size, 3, dtype=torch.uint8),
        "depth_m": buffer(2, size, size, dtype=torch.float16),
        "proprio": buffer(env.proprio_size),
        "action": buffer(4),
        "time_s": buffer(),
        "reward": buffer(),
        "success": buffer(dtype=torch.bool),
        "terminated": buffer(dtype=torch.bool),
        "truncated": buffer(dtype=torch.bool),
        "invalid": buffer(dtype=torch.bool),
    }
    capture_times = []
    intrinsics = []
    for name in VIEWS:
        fovy = env.host.cam_fovy[env.host.camera(name).id]
        focal = 0.5 * size / np.tan(np.deg2rad(fovy) / 2)
        intrinsics.append([[focal, 0, (size - 1) / 2], [0, focal, (size - 1) / 2], [0, 0, 1]])
    for t in range(STEPS):
        obs = env.observe()
        if t == 0:
            frame = env.render()
            eyes = frame.eye.clone()
            axes = frame.axes.clone()
        fields["time_s"][t].copy_(env.data.time)
        fields["rgb"][t].copy_(obs.rgb.reshape(n, 2, 3, size, size).permute(0, 1, 3, 4, 2))
        fields["depth_m"][t].copy_(obs.depth)
        fields["proprio"][t].copy_(obs.proprio)
        action = grasp_teacher(env)
        fields["action"][t].copy_(action)
        result = env.advance(action)
        for key in ("reward", "success", "terminated", "truncated", "invalid"):
            fields[key][t].copy_(getattr(result, key))
        if t in (4, STEPS - 1):
            torch.npu.synchronize()
            capture_times.append(time.perf_counter())
    results = []
    for i in range(n):
        done = (fields["terminated"][:, i] | fields["truncated"][:, i]).cpu().numpy()
        if not done.any():
            raise RuntimeError("episode has no boundary")
        end = int(done.argmax()) + 1
        episode = {k: v[:end, i].contiguous().cpu().numpy() for k, v in fields.items()}
        if episode["invalid"].any() or not all(np.isfinite(a).all() for a in episode.values()):
            raise RuntimeError("invalid samples")
        if not (episode["depth_m"] > 0).all():
            raise RuntimeError("invalid depth")
        episode.update(
            eye_m=eyes[i].cpu().numpy(),
            axes=axes[i].cpu().numpy(),
            K=np.asarray(intrinsics, dtype=np.float32),
            instruction=np.array(INSTRUCTION),
        )
        p = root / f"episode-{i:04d}.npz"
        np.savez_compressed(p, **episode)
        results.append(
            dict(
                path=p.name,
                steps=end,
                success=bool(episode["success"][-1]),
                sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
            )
        )
        if i == 0:
            indices = [min(k, end - 1) for k in (0, 55, 82, 124)]
            panel = np.concatenate(
                [np.concatenate(list(episode["rgb"][k]), axis=1) for k in indices]
            )
            Image.fromarray(panel).save(root / "sequence.png")
    return results, n * (STEPS - 5) / (capture_times[1] - capture_times[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--worlds", type=int, default=8)
    parser.add_argument("--size", type=int, default=DEFAULT_IMAGE_SIZE)
    parser.add_argument("--seed", type=int, default=4171)
    args = parser.parse_args()
    if args.output.exists() or args.worlds < 1 or not 32 <= args.size <= 512 or args.size % 16:
        parser.error("use a new directory, positive worlds and size 32..512 divisible by 16")
    if args.worlds * args.size**2 * STEPS * 10 > 2**31:
        parser.error("split the collection into smaller batches (2 GiB image limit)")
    device = resolve_device("npu:0", torch.float32)
    torch.npu.set_device(device)
    torch.manual_seed(args.seed)
    cfg = EnvConfig(
        device=str(device),
        task="grasp",
        views=VIEWS,
        worlds=args.worlds,
        size=args.size,
        backend="spatialrt",
        graph=True,
        substeps=5,
        horizon=STEPS,
    )
    env = VisualEnv(cfg)
    args.output.mkdir(parents=True)
    records, rate = collect(env, args.output)
    meta = dict(
        schema_version=1,
        source="scripted_state_feedback",
        instruction=INSTRUCTION,
        seed=args.seed,
        size=args.size,
        views=VIEWS,
        dt_s=env.model.timestep * cfg.substeps,
        observation="pre-action RGB uint8 [T,V,H,W,3], axial depth metres FP16 [T,V,H,W]",
        camera="eye_m [V,3], axes [V,3,3] columns right/up/back, K uses integer pixel centres",
        proprio="5 qpos, 5 qvel, elapsed seconds, previous action (4), image valid",
        action="normalized [-1,1] xyz relative setpoint (0.05 m/unit), grip (-1 open, +1 close)",
        outcome="post-action reward and flags, first episode only, no reset frames",
        rollout_steps_per_second=rate,
        episodes=records,
    )
    (args.output / "manifest.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            dict(
                episodes=len(records),
                success=sum(e["success"] for e in records),
                samples=sum(e["steps"] for e in records),
                rate=rate,
            )
        )
    )


if __name__ == "__main__":
    main()
