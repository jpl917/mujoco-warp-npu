"""Compile MuJoCo host metadata and allocate batched, device-owned state."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING

import mujoco
import numpy as np
import torch
from torch import Tensor

from .contact import ContactSolver
from .dynamics import Dynamics
from .forces import Forces

if TYPE_CHECKING:
    from .sensor import Sensors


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
    na: int
    nsensordata: int
    nmocap: int
    neq: int
    nkey: int
    nuserdata: int
    integrator: int
    sensors: Sensors | None
    energy_enabled: bool
    mocap_pos0: Tensor
    mocap_quat0: Tensor
    eq_active0: Tensor
    keys: dict[str, Tensor]
    nbody: int
    ngeom: int
    nsite: int
    ntendon: int
    timestep: float
    qpos0: Tensor
    geom_friction: Tensor
    body_ipos: Tensor
    dynamics: Dynamics
    forces: Forces
    constraints: ContactSolver
    damping_matrix: Tensor | None
    fused_solve: bool = False


def _validate(m: mujoco.MjModel) -> None:
    if m.nv < 1 or not math.isfinite(m.opt.timestep) or m.opt.timestep <= 0:
        raise ValueError("expected a dynamic model with a finite, positive timestep")
    if m.opt.solver not in (mujoco.mjtSolver.mjSOL_NEWTON, mujoco.mjtSolver.mjSOL_CG):
        raise NotImplementedError("only Newton and CG constraint models are supported")
    supported = int(mujoco.mjtEnableBit.mjENBL_ENERGY) | int(mujoco.mjtEnableBit.mjENBL_OVERRIDE)
    for count, feature in (
        (m.nplugin, "plugins"),
        (m.nflex, "flexible bodies"),
        (m.opt.enableflags & ~supported, "nondefault enable flags"),
    ):
        if count:
            raise NotImplementedError(f"unsupported MJCF feature: {feature}")


def put_model(
    mjm: mujoco.MjModel,
    *,
    device: str | torch.device = "npu:0",
    dtype: torch.dtype = torch.float32,
    iterations: int = 8,
    fused_solve: bool = False,
) -> Model:
    """Compile a supported MuJoCo model. All model-dependent branching happens here."""
    _validate(mjm)
    if type(iterations) is not int or iterations < 1:
        raise ValueError("iterations must be a positive integer")
    target = resolve_device(device, dtype)
    if fused_solve and (target.type != "npu" or dtype != torch.float32 or mjm.nv > 32):
        raise ValueError("Fused elimination requires FP32 Ascend and at most 32 velocities")
    forces = Forces(mjm, target, dtype)
    sensors = None
    if mjm.nsensor and not mjm.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_SENSOR):
        from .sensor import Sensors

        sensors = Sensors(mjm, target, dtype, forces)
    energy = bool(mjm.opt.enableflags & int(mujoco.mjtEnableBit.mjENBL_ENERGY))
    damp = None
    if np.any(mjm.dof_damping) and not (
        mjm.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_EULERDAMP)
    ):
        damp = torch.eye(mjm.nv, device=target, dtype=dtype) * (mjm.opt.timestep * forces.damping)

    def tensor(value: np.ndarray) -> Tensor:
        return torch.tensor(value, device=target, dtype=dtype)

    mocap = np.flatnonzero(mjm.body_mocapid >= 0)
    mocap = mocap[np.argsort(mjm.body_mocapid[mocap])]
    keyfields = {
        "time": "time",
        "qpos": "qpos",
        "qvel": "qvel",
        "ctrl": "ctrl",
        "act": "act",
        "mocap_pos": "mpos",
        "mocap_quat": "mquat",
    }
    keys = {k: tensor(getattr(mjm, "key_" + v)) for k, v in keyfields.items()} if mjm.nkey else {}
    return Model(
        fused_solve=fused_solve,
        device=target,
        dtype=dtype,
        nq=mjm.nq,
        nv=mjm.nv,
        nu=mjm.nu,
        na=mjm.na,
        neq=mjm.neq,
        nkey=mjm.nkey,
        nuserdata=mjm.nuserdata,
        nmocap=mjm.nmocap,
        nsensordata=mjm.nsensordata,
        integrator=int(mjm.opt.integrator),
        sensors=sensors,
        energy_enabled=energy or bool(sensors and sensors.needs_energy),
        mocap_pos0=tensor(mjm.body_pos[mocap]),
        mocap_quat0=tensor(mjm.body_quat[mocap]),
        eq_active0=torch.tensor(mjm.eq_active0, device=target, dtype=torch.bool),
        keys=keys,
        nbody=mjm.nbody,
        ngeom=mjm.ngeom,
        nsite=mjm.nsite,
        ntendon=mjm.ntendon,
        timestep=mjm.opt.timestep,
        qpos0=tensor(mjm.qpos0),
        geom_friction=tensor(mjm.geom_friction),
        body_ipos=tensor(mjm.body_ipos),
        dynamics=Dynamics(mjm, target, dtype, forces.tr),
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
    act: Tensor
    act_dot: Tensor
    userdata: Tensor
    qacc_warmstart: Tensor
    mocap_pos: Tensor
    mocap_quat: Tensor
    eq_active: Tensor
    sensordata: Tensor
    energy: Tensor
    qfrc_inverse: Tensor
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
    qfrc_smooth: Tensor
    qM: Tensor
    actuator_length: Tensor
    actuator_velocity: Tensor
    actuator_moment: Tensor
    ten_length: Tensor
    ten_velocity: Tensor
    ten_J: Tensor
    xipos: Tensor
    geom_xpos: Tensor
    geom_xmat: Tensor
    site_xpos: Tensor
    site_xmat: Tensor
    xpos: Tensor
    xmat: Tensor

    @property
    def nworld(self) -> int:
        return self.qpos.shape[0]

    def invalid(self) -> Tensor:
        """Device boolean mask of worlds with nonfinite positions, speeds or accelerations."""
        state = torch.cat((self.qpos, self.qvel, self.qacc, self.act), dim=1)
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

    if isinstance(mjm, Model):
        pos, quat = mjm.mocap_pos0, mjm.mocap_quat0
    else:
        bodies = np.flatnonzero(mjm.body_mocapid >= 0)
        bodies = bodies[np.argsort(mjm.body_mocapid[bodies])]
        pos, quat = mjm.body_pos[bodies], mjm.body_quat[bodies]
    eq = torch.as_tensor(mjm.eq_active0, device=target, dtype=torch.bool)
    return Data(
        time=zeros(),
        qpos=repeat(mjm.qpos0),
        qvel=zeros(mjm.nv),
        ctrl=zeros(mjm.nu),
        act=zeros(mjm.na),
        act_dot=zeros(mjm.na),
        userdata=zeros(mjm.nuserdata),
        qacc_warmstart=zeros(mjm.nv),
        mocap_pos=repeat(pos),
        mocap_quat=repeat(quat),
        eq_active=eq.expand(nworld, mjm.neq).clone(),
        sensordata=zeros(mjm.nsensordata),
        energy=zeros(2),
        qfrc_inverse=zeros(mjm.nv),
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
        qfrc_smooth=zeros(mjm.nv),
        qM=zeros(mjm.nv, mjm.nv),
        actuator_length=zeros(mjm.nu),
        actuator_velocity=zeros(mjm.nu),
        actuator_moment=zeros(mjm.nu, mjm.nv),
        ten_length=zeros(mjm.ntendon),
        ten_velocity=zeros(mjm.ntendon),
        ten_J=zeros(mjm.ntendon, mjm.nv),
        xipos=zeros(mjm.nbody, 3),
        geom_xpos=zeros(mjm.ngeom, 3),
        geom_xmat=zeros(mjm.ngeom, 3, 3),
        site_xpos=zeros(mjm.nsite, 3),
        site_xmat=zeros(mjm.nsite, 3, 3),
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
        or d.act.shape != (d.nworld, m.na)
        or d.mocap_pos.shape != (d.nworld, m.nmocap, 3)
        or d.sensordata.shape != (d.nworld, m.nsensordata)
        or d.eq_active.shape != (d.nworld, m.neq)
        or d.xpos.shape != (d.nworld, m.nbody, 3)
        or d.site_xpos.shape != (d.nworld, m.nsite, 3)
        or d.ten_length.shape != (d.nworld, m.ntendon)
        or d.userdata.shape != (d.nworld, m.nuserdata)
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
    initial = {
        "qpos": m.qpos0,
        "geom_friction": m.geom_friction,
        "eq_active": m.eq_active0,
        "mocap_pos": m.mocap_pos0,
        "mocap_quat": m.mocap_quat0,
    }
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


@torch.no_grad()
def reset_data_keyframe(m: Model, d: Data, key: int | Tensor) -> None:
    """Reset to one keyframe or a device index per world. Negative one selects defaults."""
    check_layout(m, d)
    if isinstance(key, int):
        if not -1 <= key < m.nkey:
            raise IndexError("keyframe index outside model")
        index = torch.full((d.nworld,), key, dtype=torch.long, device=m.device)
    else:
        if (
            key.device != m.device
            or key.shape != (d.nworld,)
            or key.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("expected integer keyframe vector on the model device")
        index = key.long()
        if ((index < -1) | (index >= m.nkey)).any().item():
            raise IndexError("keyframe index outside model")
    reset_data(m, d)
    for name, values in m.keys.items():
        dst = getattr(d, name)
        if dst.numel():
            selected = values.index_select(0, index.clamp_min(0)).reshape_as(dst)
            active = (index >= 0).reshape((d.nworld,) + (1,) * (dst.ndim - 1))
            dst.copy_(torch.where(active, selected, dst))
