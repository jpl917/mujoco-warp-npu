"""Audit unmodified MJCFs against the Ascend port and native MuJoCo."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
import traceback
from collections import Counter
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

import mujoco
import numpy as np
import torch

import mjwarp_ascend as mjw
from mjwarp_ascend.model import resolve_device


def _version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _features(m: mujoco.MjModel) -> dict:
    """Use compiled metadata to account for includes, defaults and generated objects."""
    fields = (
        "nq",
        "nv",
        "nu",
        "na",
        "nbody",
        "njnt",
        "ngeom",
        "nmesh",
        "nhfield",
        "nflex",
        "neq",
        "ntendon",
        "nmocap",
        "nplugin",
        "nsensor",
        "ncam",
        "nkey",
    )
    result = {key: int(getattr(m, key)) for key in fields}
    for key, kind, values in (
        ("geoms", mujoco.mjtGeom, m.geom_type),
        ("joints", mujoco.mjtJoint, m.jnt_type),
        ("transmissions", mujoco.mjtTrn, m.actuator_trntype),
        ("dynamics", mujoco.mjtDyn, m.actuator_dyntype),
        ("equalities", mujoco.mjtEq, m.eq_type),
        ("sensors", mujoco.mjtSensor, m.sensor_type),
    ):
        result[key] = dict(Counter(kind(int(i)).name for i in values))
    result.update(
        timestep=m.opt.timestep,
        integrator=mujoco.mjtIntegrator(m.opt.integrator).name,
        solver=mujoco.mjtSolver(m.opt.solver).name,
        cone=mujoco.mjtCone(m.opt.cone).name,
        enableflags=m.opt.enableflags,
        disableflags=m.opt.disableflags,
    )
    return result


def _unsupported(exc: Exception) -> bool:
    """Distinguish explicit port exclusions from unimplemented device kernels."""
    if not isinstance(exc, NotImplementedError) or exc.__traceback__ is None:
        return False
    last = exc.__traceback__
    while last.tb_next:
        last = last.tb_next
    module = last.tb_frame.f_globals.get("__name__", "")
    return module.startswith("mjwarp_ascend.") and "aten::" not in str(exc)


def _probe(path: Path, args: argparse.Namespace, row: dict) -> None:
    row["stage"] = "load"
    row["xml_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    model = mujoco.MjModel.from_xml_path(str(path))
    row["stage"] = "inspect"
    row["features"] = _features(model)
    if model.nv == 0:
        row.update(status="static", reason="no degrees of freedom")
        return
    if model.nv > args.max_nv or model.ngeom > args.max_geom:
        row.update(status="over_limit", reason="nv or ngeom exceeds configured limit")
        return
    row["stage"] = "compile"
    compiled = mjw.put_model(model, device=args.device)
    if compiled.device != args.device:
        raise RuntimeError(f"requested {args.device}, got {compiled.device}")
    if args.device.type == "npu":
        torch.npu.synchronize(args.device)
    row["compiled"] = True
    if args.steps == 0:
        row["status"] = "compiled"
        return

    row["stage"] = "initialize"
    ref = mujoco.MjData(model)
    data = mjw.put_data(compiled, ref)
    if data.qpos.device != args.device:
        raise RuntimeError(f"state tensors on {data.qpos.device}, expected {args.device}")
    errors = {"qpos": 0.0, "qvel": 0.0}
    row["max_abs_error"] = errors
    row["max_contacts_reference"] = 0
    for i in range(1, args.steps + 1):
        row["stage"] = "reference"
        mujoco.mj_step(model, ref)
        row["max_contacts_reference"] = max(row["max_contacts_reference"], int(ref.ncon))
        if any(w.number for w in ref.warning):
            raise RuntimeError(f"MuJoCo warning at step {i}: {ref.warning.number.tolist()}")
        row["stage"] = "candidate"
        mjw.step(compiled, data)
        for field in errors:
            value = getattr(data, field)[0].cpu().numpy()
            expected = getattr(ref, field)
            if value.shape != expected.shape:
                raise ValueError(f"{field} shape differs from reference at step {i}")
            error = float(np.max(np.abs(value - expected)))
            if not math.isfinite(error):
                raise FloatingPointError(f"nonfinite {field} comparison at step {i}")
            errors[field] = max(errors[field], error)
        row["steps_completed"] = i
    row["status"] = (
        "within_tolerance"
        if errors["qpos"] <= args.qpos_atol and errors["qvel"] <= args.qvel_atol
        else "outside_tolerance"
    )


def _audit(path: Path, args: argparse.Namespace) -> dict:
    row = {"model": path.relative_to(args.root).as_posix(), "compiled": False, "steps_completed": 0}
    try:
        _probe(path, args, row)
    except Exception as exc:
        # Keep surveying the remaining files, then fail the process on genuine
        # errors. A device failure never triggers a retry on another backend.
        row["reason"] = f"{type(exc).__name__}: {exc}"
        if row["stage"] == "load":
            row["status"] = "load_error"
        elif row["stage"] == "compile" and _unsupported(exc):
            row["status"] = "unsupported"
        else:
            row["status"] = "error"
            row["traceback"] = traceback.format_exc()
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="Defaults to installed mujoco_warp/test_data")
    parser.add_argument("--pattern", default="*.xml", help="Recursive glob relative to root")
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--steps", type=int, choices=range(4), default=0, help="0 = compile only")
    parser.add_argument("--max-nv", type=int, default=32)
    parser.add_argument("--max-geom", type=int, default=64)
    parser.add_argument("--qpos-atol", type=float, default=1e-4)
    parser.add_argument("--qvel-atol", type=float, default=1e-3)
    parser.add_argument("--strict", action="store_true", help="Also fail on numerical deviations")
    parser.add_argument("--output", type=Path, help="Write JSON to this file instead of stdout")
    args = parser.parse_args()
    if min(args.max_nv, args.max_geom) < 1:
        parser.error("size limits must be positive")
    if any(not math.isfinite(x) or x < 0 for x in (args.qpos_atol, args.qvel_atol)):
        parser.error("absolute tolerances must be finite and nonnegative")
    if args.root is None:
        try:
            dist = metadata.distribution("mujoco-warp")
        except metadata.PackageNotFoundError:
            parser.error("install the reference extra or provide --root")
        args.root = Path(dist.locate_file("mujoco_warp/test_data"))
    args.root = args.root.resolve()
    if not args.root.is_dir():
        parser.error(f"missing model directory {args.root}")
    if Path(args.pattern).is_absolute() or ".." in Path(args.pattern).parts:
        parser.error("pattern must stay within root")
    paths = sorted(p for p in args.root.rglob(args.pattern) if p.is_file() and p.suffix == ".xml")
    if not paths:
        parser.error("no XML files matched")
    if args.output and args.output.suffix.lower() != ".json":
        parser.error("--output requires a .json path")
    args.device = resolve_device(args.device, torch.float32)
    started = datetime.now(UTC).isoformat()
    rows = []
    for i, path in enumerate(paths, 1):
        row = _audit(path, args)
        rows.append(row)
        print(f"[{i}/{len(paths)}] {row['model']} {row['status']}", file=sys.stderr, flush=True)
    counts = Counter(row["status"] for row in rows)
    report = {
        "schema": 1,
        "started_utc": started,
        "root": str(args.root),
        "pattern": args.pattern,
        "reference": "native MuJoCo CPU, default reset state",
        "device": str(args.device),
        "dtype": "float32",
        "python": platform.python_version(),
        "platform": platform.machine(),
        "versions": {
            name: _version(name)
            for name in ("mujoco-warp", "mujoco", "torch", "torch-npu", "numpy")
        },
        "steps": args.steps,
        "limits": {"nv": args.max_nv, "ngeom": args.max_geom},
        "tolerance": {"qpos": args.qpos_atol, "qvel": args.qvel_atol},
        "total": len(rows),
        "compiled": sum(row["compiled"] for row in rows),
        "counts": dict(counts),
        "models": rows,
    }
    payload = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    if args.output:
        args.output.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)
    failed = (
        counts["error"] or counts["load_error"] or (args.strict and counts["outside_tolerance"])
    )
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
