"""Compile MuJoCo host metadata and allocate batched, device-owned state."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields

import mujoco
import numpy as np
import torch
from torch import Tensor

from .contact import ContactSolver
from .dynamics import Dynamics
from .forces import Forces


def resolve_device(device: str | torch.device, dtype: torch.dtype) -> torch.device:
    """Load the Ascend runtime on demand. Never downgrade a requested NPU."""
    if str(device).split(":")[0] == "npu":
        try:
            import torch_npu  # noqa: F401
        except ImportError as exc:
            raise RuntimeError("Ascend requires torch_npu and a compatible CANN runtime") from exc
        if dtype != torch.float32:
            raise ValueError("Ascend requires float32")
        if not torch.npu.is_available():
            raise RuntimeError("no visible Ascend devices")
        result = torch.device(device)
        if result.index is None:
            result = torch.device("npu", torch.npu.current_device())
        return result
    if str(device) != "cpu" or dtype not in (torch.float32, torch.float64):
        raise ValueError("expected npu[:index] (float32) or cpu (float32/float64)")
    return torch.device("cpu")


@dataclass(frozen=True, eq=False)
class Model:
    """Device constants and compiled execution stages shared by all worlds."""

    device: torch.device
    dtype: torch.dtype
    nq: int
    nv: int
    nu: int
    nbody: int
    ngeom: int
    timestep: float
    qpos0: Tensor
    geom_friction: Tensor
    body_ipos: Tensor
    dynamics: Dynamics
    forces: Forces
    constraints: ContactSolver
    damping_matrix: Tensor | None


def _validate(m: mujoco.MjModel) -> None:
    if m.nv < 1 or not math.isfinite(m.opt.timestep) or m.opt.timestep <= 0:
        raise ValueError("expected a dynamic model with a finite, positive timestep")
    if m.opt.integrator != mujoco.mjtIntegrator.mjINT_EULER:
        raise NotImplementedError("only semi-implicit Euler integration is supported")
    if m.opt.solver != mujoco.mjtSolver.mjSOL_NEWTON:
        raise NotImplementedError("only Newton constraint models are supported")
    for count, feature in (
        (m.neq, "equality constraints"),
        (m.nplugin, "plugins"),
        (m.nsensor, "sensors"),
        (m.opt.enableflags, "nondefault enable flags"),
    ):
        if count:
            raise NotImplementedError(f"unsupported MJCF feature: {feature}")


def put_model(
    mjm: mujoco.MjModel,
    *,
    device: str | torch.device = "npu:0",
    dtype: torch.dtype = torch.float32,
    iterations: int = 8,
) -> Model:
    """Compile a supported MuJoCo model. All model-dependent branching happens here."""
    _validate(mjm)
    if type(iterations) is not int or iterations < 1:
        raise ValueError("iterations must be a positive integer")
    target = resolve_device(device, dtype)
    forces = Forces(mjm, target, dtype)
    damp = None
    if np.any(mjm.dof_damping) and not (
        mjm.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_EULERDAMP)
    ):
        damp = torch.eye(mjm.nv, device=target, dtype=dtype) * (mjm.opt.timestep * forces.damping)

    def tensor(value: np.ndarray) -> Tensor:
        return torch.tensor(value, device=target, dtype=dtype)

    return Model(
        device=target,
        dtype=dtype,
        nq=mjm.nq,
        nv=mjm.nv,
        nu=mjm.nu,
        nbody=mjm.nbody,
        ngeom=mjm.ngeom,
        timestep=mjm.opt.timestep,
        qpos0=tensor(mjm.qpos0),
        geom_friction=tensor(mjm.geom_friction),
        body_ipos=tensor(mjm.body_ipos),
        dynamics=Dynamics(mjm, target, dtype),
        forces=forces,
        constraints=ContactSolver(mjm, target, dtype, iterations),
        damping_matrix=damp,
    )


@dataclass(frozen=True, eq=False)
class Data:
    """Persistent tensors. Write inputs in place, e.g. d.ctrl.copy_(actions).

    World is always the leading axis. Derived quantities after step refer
    to the pre-integration state, as in MuJoCo. Call forward to refresh.
    """

    time: Tensor
    qpos: Tensor
    qvel: Tensor
    ctrl: Tensor
    qfrc_applied: Tensor
    xfrc_applied: Tensor
    geom_friction: Tensor
    qacc: Tensor
    qacc_smooth: Tensor
    qfrc_bias: Tensor
    qfrc_passive: Tensor
    qfrc_actuator: Tensor
    actuator_force: Tensor
    qfrc_constraint: Tensor
    xpos: Tensor
    xmat: Tensor

    @property
    def nworld(self) -> int:
        return self.qpos.shape[0]

    def invalid(self) -> Tensor:
        """Device boolean mask of worlds with nonfinite positions, speeds or accelerations."""
        state = torch.cat((self.qpos, self.qvel, self.qacc), dim=1)
        return ~torch.isfinite(state).all(dim=1)


def make_data(
    mjm: Model | mujoco.MjModel,
    nworld: int = 1,
    *,
    device: str | torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> Data:
    """Allocate state using a compiled model or an MJWarp-style host model."""
    if type(nworld) is not int or nworld < 1:
        raise ValueError("nworld must be a positive integer")
    if isinstance(mjm, Model):
        if device is not None or dtype is not None:
            raise ValueError("device and dtype are inherited from the compiled model")
        target, precision = mjm.device, mjm.dtype
    else:
        precision = dtype or torch.float32
        target = resolve_device(device if device is not None else "npu:0", precision)

    def zeros(*shape: int) -> Tensor:
        return torch.zeros((nworld, *shape), device=target, dtype=precision)

    def repeat(value: np.ndarray | Tensor) -> Tensor:
        src = torch.as_tensor(value, device=target, dtype=precision)
        return src.expand(nworld, *src.shape).clone()

    return Data(
        time=zeros(),
        qpos=repeat(mjm.qpos0),
        qvel=zeros(mjm.nv),
        ctrl=zeros(mjm.nu),
        qfrc_applied=zeros(mjm.nv),
        xfrc_applied=zeros(mjm.nbody, 6),
        geom_friction=repeat(mjm.geom_friction),
        qacc=zeros(mjm.nv),
        qacc_smooth=zeros(mjm.nv),
        qfrc_bias=zeros(mjm.nv),
        qfrc_passive=zeros(mjm.nv),
        qfrc_actuator=zeros(mjm.nv),
        actuator_force=zeros(mjm.nu),
        qfrc_constraint=zeros(mjm.nv),
        xpos=zeros(mjm.nbody, 3),
        xmat=zeros(mjm.nbody, 3, 3),
    )


def check_layout(m: Model, d: Data) -> None:
    """Guard against mixing incompatible device buffers before any mutation."""
    if d.qpos.device != m.device or d.qpos.dtype != m.dtype:
        raise ValueError("data and model device/dtype must match")
    if (
        d.qpos.shape != (d.nworld, m.nq)
        or d.qvel.shape != (d.nworld, m.nv)
        or d.ctrl.shape != (d.nworld, m.nu)
        or d.xpos.shape != (d.nworld, m.nbody, 3)
        or d.geom_friction.shape != (d.nworld, m.ngeom, 3)
    ):
        raise ValueError("data and model dimensions must match")


@torch.no_grad()
def reset_data(m: Model, d: Data, reset: Tensor | None = None) -> None:
    """Reset selected worlds, restoring compiled friction and clearing all outputs."""
    check_layout(m, d)
    if reset is not None and (
        reset.shape != (d.nworld,) or reset.dtype != torch.bool or reset.device != m.device
    ):
        raise ValueError("reset must be a device boolean vector of length nworld")
    initial = {"qpos": m.qpos0, "geom_friction": m.geom_friction}
    for field in fields(d):
        dst = getattr(d, field.name)
        if not dst.numel():
            continue
        value = initial.get(field.name)
        if reset is None:
            if value is None:
                dst.zero_()
            else:
                dst.copy_(value)
        else:
            mask = reset.reshape((d.nworld,) + (1,) * (dst.ndim - 1))
            dst.copy_(torch.where(mask, 0.0 if value is None else value, dst))
