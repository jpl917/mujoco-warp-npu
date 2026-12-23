"""Record synchronized Mode B RGB-D, command chunks and language labels for Panda."""

import argparse
import hashlib
import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from mjwarp_ascend.camera import DEFAULT_IMAGE_SIZE
from mjwarp_ascend.panda import OBJECTS, PandaEnv
from mjwarp_ascend.panda.camera import LightField
from mjwarp_ascend.panda.live import LiveCamera


@torch.no_grad()
def record(env, args, camera):
    actions = []
    states = []
    poses = []
    samples = []
    success = []
    bad = []
    for t in range(400):
        if t % args.stride == 0:
            poses.append(env.data.qpos.clone())
            frame = camera.capture()
            samples.append(
                (
                    frame.rgb.permute(0, 1, 3, 4, 2).contiguous(),
                    frame.depth.half(),
                    frame.eye.clone(),
                    frame.axes.clone(),
                )
            )
        states.append(env.state)
        cmd = env.expert()
        actions.append(cmd)
        ok, invalid = env.advance(cmd)
        success.append(ok)
        bad.append(invalid)
    if torch.stack(bad).any():
        raise RuntimeError("invalid simulation step")
    fields = dict(
        zip(
            ("rgb", "depth_m", "eye_m", "axes"),
            (torch.stack(part, 1) for part in zip(*samples, strict=True)),
            strict=True,
        )
    )
    fields.update(
        qpos=torch.stack(poses, 1),
        qpos_qvel=torch.stack(states, 1),
        action=torch.stack(actions, 1),
        success=torch.stack(success, 1),
    )
    if not torch.isfinite(fields["depth_m"]).all() or fields["depth_m"].min() <= 0:
        raise RuntimeError("invalid depth")
    intrinsics = []
    for fov in camera.fov.values():
        f = args.size * 0.5 / np.tan(np.deg2rad(fov) / 2)
        c = (args.size - 1) * 0.5
        intrinsics.append([[f, 0, c], [0, f, c], [0, 0, 1]])
    rows = []
    for i, instruction in enumerate(env.instructions):
        data = {k: v[i].cpu().numpy() for k, v in fields.items()}
        data.update(
            instruction=np.array(instruction),
            K=np.array(intrinsics, np.float32),
            image_dt_s=np.array(0.01 * args.stride),
            image_step=np.arange(0, 400, args.stride),
            views=np.array(args.views),
            dt_s=np.array(0.01),
        )
        if not all(np.isfinite(x).all() for x in data.values() if x.dtype.kind == "f"):
            raise RuntimeError("non-finite episode")
        file = args.output / f"episode-{i:04d}.npz"
        np.savez_compressed(file, **data)
        rows.append(
            dict(
                file=file.name,
                instruction=instruction,
                task=int(env.ids[i]),
                target=OBJECTS[env.ids[i] % 3],
                object_slots=env.slots[i].tolist(),
                success=bool(data["success"][-1]),
                sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
            )
        )
        if i in (0, 5):
            strip = np.concatenate(
                [
                    np.concatenate(list(frame), axis=1)
                    for frame in data["rgb"][np.array([0, 120, 225, 330, 390]) // args.stride]
                ]
            )
            Image.fromarray(strip).save(args.output / f"views-{i}.png")
    meta = dict(
        version=1,
        seed=args.seed,
        views=args.views,
        size=args.size,
        physics=args.physics,
        stride=args.stride,
        dt_s=0.01,
        textured=args.textured,
        camera_graph=args.camera_graph,
        source="scripted IK with privileged task and slot",
        episodes=rows,
    )
    (args.output / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(
        json.dumps(
            dict(
                episodes=len(rows),
                success=sum(r["success"] for r in rows),
                images=len(samples) * len(args.views) * len(rows),
            )
        )
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--physics", choices=("tensor", "ascendc"), default="tensor")
    p.add_argument("--worlds", type=int, default=6)
    p.add_argument("--views", nargs="+", default=["main", "wrist", "free"])
    p.add_argument("--seed", type=int, default=4171)
    p.add_argument("--size", type=int, default=DEFAULT_IMAGE_SIZE)
    p.add_argument(
        "--textured", action="store_true", help="Use YCB surface colors and soft tabletop shadows"
    )
    p.add_argument(
        "--camera-graph",
        action="store_true",
        help="Capture the camera on NPU, requires TASK_QUEUE_ENABLE=0",
    )
    p.add_argument("--stride", type=int, default=10)
    args = p.parse_args()
    if args.stride < 1 or args.stride > 100 or 400 % args.stride or args.worlds < 1:
        p.error("positive worlds and stride dividing 400 in [1,100] required")
    if args.worlds * args.size**2 * len(args.views) * 5 * (400 // args.stride) > 2**30:
        p.error("reduce the image batch to at most 1 GiB")
    args.output.mkdir(parents=True)
    with PandaEnv(args.worlds, seed=args.seed, physics=args.physics) as env:
        cfg = dict(views=args.views, size=args.size, textured=args.textured)
        context = (
            LiveCamera(env, **cfg) if args.camera_graph else nullcontext(LightField(env, **cfg))
        )
        with context as camera:
            record(env, args, camera)


if __name__ == "__main__":
    main()
