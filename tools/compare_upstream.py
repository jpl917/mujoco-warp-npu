"""Differential test against the original MuJoCo Warp implementation on CPU.

Use --reference-only to build and exercise the Warp CPU kernels in isolation.
The JSON output reports worst errors across every step, coordinate and world.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from importlib.metadata import version
from pathlib import Path

import mujoco
import numpy as np

_MODELS = {
    "driven_arm": """
        <mujoco>
          <option timestep=".002"/>
          <worldbody>
            <body>
              <joint name="elbow" type="hinge" axis="0 1 0" damping=".21" armature=".03"/>
              <geom type="capsule" size=".04" fromto="0 0 0 .48 0 0" mass="1.2"/>
            </body>
          </worldbody>
          <actuator>
            <position joint="elbow" kp="7" kv=".4" ctrlrange="-.5 .5"/>
            <motor joint="elbow" gear="-.75" forcerange="-.25 .25"/>
          </actuator>
        </mujoco>
    """,
    "sliding_sphere": """
        <mujoco>
          <option timestep=".002" cone="pyramidal" solver="Newton" tolerance="1e-10"/>
          <worldbody>
            <geom type="plane" size="0 0 .1" friction=".7"/>
            <body pos="0 0 .0995">
              <freejoint/>
              <geom type="sphere" size=".1" mass="1" friction=".6"/>
            </body>
          </worldbody>
        </mujoco>
    """,
}

for _name, _integrator in (("arm_rk4", "RK4"), ("arm_implicitfast", "implicitfast")):
    _MODELS[_name] = _MODELS["driven_arm"].replace(
        "<option ", f'<option integrator="{_integrator}" '
    )
_MODELS["elliptic_sphere"] = _MODELS["sliding_sphere"].replace("pyramidal", "elliptic")
_MODELS["cg_sphere"] = _MODELS["sliding_sphere"].replace("Newton", "CG")

# Single precision. Acceleration is more sensitive to penetration errors than
# the integrated state, particularly when a friction pyramid changes active set.
_TOLERANCE = {"qpos": 2e-5, "qvel": 1e-4, "qacc": 1e-2}
_WORLDS = 4
_STEPS = 5


def _inputs(name: str, model: mujoco.MjModel) -> dict[str, np.ndarray]:
    pos = np.tile(model.qpos0.astype(np.float32), (_WORLDS, 1))
    vel = np.zeros((_WORLDS, model.nv), np.float32)
    values = {"qpos": pos, "qvel": vel}
    if model.nu:
        pos[:, 0] = [-0.5, -0.1, 0.1, 0.45]
        vel[:, 0] = [-0.2, 0.65, -0.4, 0.05]
        values["ctrl"] = np.array([[0.2, -0.4], [-0.8, 0.1], [0.6, 0.15], [-0.1, 0.5]], np.float32)
    else:
        pos[:, 2] = [0.0992, 0.0994, 0.0995, 0.0997]
        vel[:, 0] = [-0.1, 0.04, -0.02, 0.08]
        vel[:, 2] = -0.02
    return values


def _reference(model: mujoco.MjModel, values: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    import mujoco_warp as upstream

    m = upstream.put_model(model)
    d = upstream.make_data(model, nworld=_WORLDS, nconmax=8, njmax=16)
    for field, value in values.items():
        getattr(d, field).assign(value)
    samples: dict[str, list[np.ndarray]] = {key: [] for key in _TOLERANCE}
    for _ in range(_STEPS):
        upstream.step(m, d)
        for key, history in samples.items():
            # On CPU, numpy() may return a view of Warp's mutable state.
            history.append(getattr(d, key).numpy().copy())
    return {key: np.stack(history) for key, history in samples.items()}


def _candidate(
    model: mujoco.MjModel, values: dict[str, np.ndarray], device: str
) -> dict[str, np.ndarray]:
    import torch

    import mjwarp_ascend as mjw

    m = mjw.put_model(model, device=device)
    d = mjw.make_data(m, nworld=_WORLDS)
    for field, value in values.items():
        getattr(d, field).copy_(torch.from_numpy(value))
    samples: dict[str, list[torch.Tensor]] = {key: [] for key in _TOLERANCE}
    for _ in range(_STEPS):
        mjw.step(m, d)
        for key, history in samples.items():
            history.append(getattr(d, key).clone())
    return {key: torch.stack(history).cpu().numpy() for key, history in samples.items()}


def _compare(name: str, device: str | None) -> dict:
    model = mujoco.MjModel.from_xml_string(_MODELS[name])
    values = _inputs(name, model)
    reference = _reference(model, values)
    for field, history in reference.items():
        if not np.isfinite(history).all():
            return {"passed": False, "error": f"nonfinite upstream {field}"}
    if device is None:
        return {"passed": True}

    actual = _candidate(model, values, device)
    errors: dict[str, float] = {}
    for field, history in actual.items():
        if history.shape != reference[field].shape:
            return {"passed": False, "error": f"shape mismatch for {field}"}
        if not np.isfinite(history).all():
            return {"passed": False, "error": f"nonfinite candidate {field}"}
        errors[field] = float(np.max(np.abs(history - reference[field])))
    passed = all(errors[key] <= bound for key, bound in _TOLERANCE.items())
    return {"passed": passed, "max_abs_error": errors}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="npu:0", help="Candidate device, e.g. npu:0 or cpu")
    parser.add_argument("--reference-only", action="store_true", help="Run only the Warp CPU side")
    parser.add_argument(
        "--warp-cache",
        type=Path,
        default=Path(__file__).resolve().parents[1] / ".checks" / "warp-cache",
    )
    args = parser.parse_args()
    target = None if args.reference_only else args.device
    # Preserve stdout for one machine-readable report, including on a cold JIT.
    with contextlib.redirect_stdout(sys.stderr):
        import warp as wp

        wp.config.kernel_cache_dir = str(args.warp_cache.resolve())
        wp.config.quiet = True
        wp.init()
        wp.set_device("cpu")
        results = {name: _compare(name, target) for name in _MODELS}

    report = {
        "mujoco_warp": version("mujoco-warp"),
        "warp_lang": version("warp-lang"),
        "mujoco": mujoco.__version__,
        "reference_device": "cpu",
        "candidate_device": target,
        "worlds": _WORLDS,
        "steps": _STEPS,
        "absolute_tolerance": _TOLERANCE,
        "cases": results,
        "passed": all(case["passed"] for case in results.values()),
    }
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
