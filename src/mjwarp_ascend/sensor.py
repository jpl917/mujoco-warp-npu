# Adapted from MuJoCo Warp sensor.py, Copyright 2025 The Newton Developers.
# SPDX-License-Identifier: Apache-2.0
"""Compile MJCF sensors into batched, device-resident observations."""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import cached_property
from itertools import product
from typing import TYPE_CHECKING

import mujoco
import numpy as np
import torch
from torch import Tensor

from .camera import CameraPose
from .collision import PrimitivePair, _ordered
from .contact import ContactBatch
from .contact_sensor import ContactSensor
from .dynamics import Kinematics
from .forces import Forces
from .math3d import cross, matvec, normalize_quat
from .ray import MISS, PRIMITIVES, TriangleMesh, intersector
from .sensor_frames import Frames, Key, Observations, quat_mul

if TYPE_CHECKING:
    from .model import Data

Reader = Callable[["_State"], Tensor]


class _State(Observations):
    def __init__(self, frames: Frames, kin: Kinematics, d: Data, forces: Forces):
        super().__init__(frames, kin, d)
        self.forces = forces

    @cached_property
    def measures(self) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        return self.forces.measure(self.d.qpos, self.d.qvel, self.k)


def _key(kind: int, index: int) -> Key:
    return mujoco.mjtObj(int(kind)).name.removeprefix("mjOBJ_"), int(index)


def _frame_sensor(kind: str, obj: Key, ref: Key) -> Reader:
    if kind not in {
        "FRAMEPOS",
        "FRAMEQUAT",
        "FRAMEXAXIS",
        "FRAMEYAXIS",
        "FRAMEZAXIS",
        "FRAMELINVEL",
        "FRAMEANGVEL",
        "FRAMELINACC",
        "FRAMEANGACC",
    }:
        raise NotImplementedError(f"Unsupported frame sensor {kind}")

    def read(s: _State) -> Tensor:
        if kind == "FRAMEQUAT":
            q = s.quat(obj)
            if ref[1] < 0:
                return q
            rq = s.quat(ref)
            return quat_mul(torch.cat((rq[:, :1], -rq[:, 1:]), 1), q)
        x = s.motion(obj)
        r = s.motion(ref) if ref[1] >= 0 else None
        if kind == "FRAMEPOS":
            return x.pos if r is None else r.local(x.pos - r.pos)
        if kind.endswith("AXIS"):
            axis = x.rot[:, :, "XYZ".index(kind[5])]
            return axis if r is None else r.local(axis)
        if kind == "FRAMELINVEL":
            return x.vel if r is None else r.local(x.vel - r.vel + cross(x.pos - r.pos, r.omega))
        if kind == "FRAMEANGVEL":
            return x.omega if r is None else r.local(x.omega - r.omega)
        return x.acc if kind == "FRAMELINACC" else x.alpha

    return read


def _geoms(m: mujoco.MjModel, obj: Key) -> tuple[int, ...]:
    kind, i = obj
    if kind == "GEOM":
        return (i,)
    if kind != "BODY":
        raise NotImplementedError(f"Unsupported geometry sensor object {kind}")
    lo = int(m.body_geomadr[i])
    return tuple(range(lo, lo + int(m.body_geomnum[i])))


def _distance(m: mujoco.MjModel, f: Frames, kind: str, obj: Key, ref: Key, cutoff: float) -> Reader:
    pairs = []
    for a, b in product(_geoms(m, obj), _geoms(m, ref)):
        i, j = _ordered(m, a, b)
        if (
            m.geom_type[i] == mujoco.mjtGeom.mjGEOM_BOX
            and m.geom_type[j] == mujoco.mjtGeom.mjGEOM_BOX
        ):
            raise NotImplementedError("Box-box sensor requires a separated closest-point solver")
        pairs.append((PrimitivePair(m, i, j, f.device, f.dtype), 1 if a == i else -1))

    def read(s: _State) -> Tensor:
        distance = s.d.qpos.new_full((s.d.nworld, 1), cutoff)
        point = s.d.qpos.new_zeros((s.d.nworld, 3))
        normal = torch.zeros_like(point)
        for pair, sign in pairs:
            contacts = pair.collide(s.k)
            for index in range(contacts.gap.shape[1]):
                gap = contacts.gap[:, index : index + 1]
                better = gap < distance
                distance = torch.where(better, gap, distance)
                n = contacts.normal[:, index % contacts.normal.shape[1]]
                normal = torch.where(better, n * sign, normal)
                point = torch.where(better, contacts.point[:, index], point)
        if kind == "GEOMDIST":
            return distance
        if kind == "GEOMNORMAL":
            return normal * distance.sign()
        delta = 0.5 * distance * normal
        return torch.cat((point - delta, point + delta), -1)

    return read


def _rangefinder(m: mujoco.MjModel, f: Frames, obj: Key, meshes: dict[int, TriangleMesh]) -> Reader:
    if obj[0] != "SITE":
        raise NotImplementedError("Rangefinder requires a site")
    rays = []
    for i in range(m.ngeom):
        if m.geom_bodyid[i] == f.mounts[obj].body:
            continue
        mat = int(m.geom_matid[i])
        if (m.geom_rgba[i, 3] if mat < 0 else m.mat_rgba[mat, 3]) == 0:
            continue
        key = ("GEOM", i)
        f.attach(m, key)
        rays.append((key, intersector(m, i, f.device, f.dtype, meshes), f.tensor(m.geom_size[i])))

    def read(s: _State) -> Tensor:
        site = s.motion(obj)
        distance = s.d.qpos.new_full((s.d.nworld,), MISS)
        for key, query, size in rays:
            g = s.motion(key)
            t, _ = query(g.local(site.pos - g.pos), g.local(site.rot[:, :, 2]), size)
            distance = torch.where((t >= 0) & (t < distance), t, distance)
        return torch.where(distance < MISS, distance, -1.0)[:, None]

    return read


def _inside(m: mujoco.MjModel, f: Frames, obj: Key, ref: Key) -> Reader:
    shape = mujoco.mjtGeom(int(m.site_type[ref[1]])).name.removeprefix("mjGEOM_")
    size = f.tensor(m.site_size[ref[1]])
    if shape not in {"SPHERE", "ELLIPSOID", "CAPSULE", "CYLINDER", "BOX"}:
        raise NotImplementedError(f"Unsupported insidesite shape {shape}")

    def read(s: _State) -> Tensor:
        site = s.motion(ref)
        p = site.local(s.motion(obj).pos - site.pos)
        if shape == "BOX":
            hit = (p.abs() <= size).all(-1)
        elif shape == "ELLIPSOID":
            hit = (p / size).square().sum(-1) <= 1
        else:
            radial = p[:, :2].square().sum(-1)
            z = p[:, 2].abs()
            if shape == "CYLINDER":
                hit = (z <= size[1]) & (radial <= size[0].square())
            else:
                if shape == "CAPSULE":
                    z = (z - size[1]).clamp_min(0)
                hit = radial + z.square() <= size[0].square()
        return hit[:, None].to(p.dtype)

    return read


def _projection(m: mujoco.MjModel, f: Frames, obj: Key, ref: Key) -> Reader:
    i = ref[1]
    pose = CameraPose(m, i, f.device, f.dtype)
    resolution = m.cam_resolution[i]
    if m.cam_sensorsize[i].all():
        fx, fy = resolution * m.cam_intrinsic[i, :2] / m.cam_sensorsize[i]
    else:
        fx = fy = resolution[1] * 0.5 / math.tan(math.radians(m.cam_fovy[i]) * 0.5)
    scale = f.tensor(np.array([-fx, fy]))
    center = f.tensor(0.5 * resolution)

    def read(s: _State) -> Tensor:
        eye, axes = pose.compute(s.k.xpos, s.k.xmat)
        p = matvec(axes.transpose(-1, -2), s.motion(obj).pos - eye)
        z = p[:, 2:]
        return center + p[:, :2] * scale / torch.where(z.abs() < 1e-15, 1e-15, z)

    return read


def _limits(m: mujoco.MjModel, j: int, kind: str) -> Reader:
    if m.jnt_type[j] not in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
        raise NotImplementedError("Only scalar joint limit sensors are supported")
    disabled = int(mujoco.mjtDisableBit.mjDSBL_LIMIT) | int(mujoco.mjtDisableBit.mjDSBL_CONSTRAINT)
    if not m.jnt_limited[j] or m.opt.disableflags & disabled:
        return lambda s: torch.zeros_like(s.d.time[:, None])
    lo, hi = map(float, m.jnt_range[j])
    margin = float(m.jnt_margin[j])
    q, v = int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])

    def read(s: _State) -> Tensor:
        position = s.d.qpos[:, q : q + 1]
        lower, upper = position - lo - margin, hi - position - margin
        gap = torch.minimum(lower, upper)
        if kind == "JOINTLIMITPOS":
            return gap.clamp_max(0)
        vel = s.d.qvel[:, v : v + 1]
        return torch.where(gap < 0, torch.where(lower < upper, vel, -vel), 0.0)

    return read


def _compile(
    m: mujoco.MjModel, f: Frames, index: int, kind: str, meshes: dict[int, TriangleMesh]
) -> Reader:
    obj = _key(m.sensor_objtype[index], m.sensor_objid[index])
    ref = _key(m.sensor_reftype[index], m.sensor_refid[index])
    i = obj[1]
    if kind == "CONTACT":
        return ContactSensor(m, f, index, obj, ref)
    if kind == "CLOCK":
        return lambda s: s.d.time[:, None]
    if kind in {"E_KINETIC", "E_POTENTIAL"}:
        slot = int(kind == "E_KINETIC")
        return lambda s: s.d.energy[:, slot : slot + 1]
    if kind in {"JOINTLIMITPOS", "JOINTLIMITVEL"}:
        return _limits(m, i, kind)
    if kind in {"JOINTPOS", "BALLQUAT"}:
        q = int(m.jnt_qposadr[i])
        if kind == "BALLQUAT":
            return lambda s: normalize_quat(s.d.qpos[:, q : q + 4])
        return lambda s: s.d.qpos[:, q : q + 1]
    if kind in {"JOINTVEL", "BALLANGVEL", "JOINTACTFRC"}:
        v = int(m.jnt_dofadr[i])
        if kind == "JOINTACTFRC":
            return lambda s: s.d.qfrc_actuator[:, v : v + 1]
        width = 3 if kind == "BALLANGVEL" else 1
        return lambda s: s.d.qvel[:, v : v + width]
    if kind == "ACTUATORFRC":
        return lambda s: s.d.actuator_force[:, i : i + 1]
    measures = ("ACTUATORPOS", "ACTUATORVEL", "TENDONPOS", "TENDONVEL")
    if kind in measures:
        slot = measures.index(kind)
        return lambda s: s.measures[slot][:, i : i + 1]
    if kind in {"GEOMDIST", "GEOMNORMAL", "GEOMFROMTO"}:
        return _distance(m, f, kind, obj, ref, float(m.sensor_cutoff[index]))
    if kind in {"SUBTREECOM", "SUBTREELINVEL", "SUBTREEANGMOM"}:
        f.subtree(m, i)
        return lambda s: s.subtree(i, kind)
    if not kind.startswith("FRAME") and kind not in {
        "GYRO",
        "MAGNETOMETER",
        "VELOCIMETER",
        "ACCELEROMETER",
        "TOUCH",
        "FORCE",
        "TORQUE",
        "CAMPROJECTION",
        "RANGEFINDER",
        "INSIDESITE",
    }:
        raise NotImplementedError(f"Unsupported sensor {index}: {kind}")
    f.attach(m, obj)
    if kind == "CAMPROJECTION":
        return _projection(m, f, obj, ref)
    if ref[1] >= 0:
        f.attach(m, ref)
    if kind.startswith("FRAME"):
        return _frame_sensor(kind, obj, ref)
    if kind == "RANGEFINDER":
        if m.sensor_dim[index] != 1:
            raise NotImplementedError("Only scalar site rangefinders are supported")
        return _rangefinder(m, f, obj, meshes)
    if kind == "INSIDESITE":
        return _inside(m, f, obj, ref)
    if kind == "TOUCH":
        shape = PRIMITIVES.get(int(m.site_type[i]))
        if shape is None:
            raise NotImplementedError("Unsupported touch site geometry")
        size = f.tensor(m.site_size[i])
        body = f.mounts[obj].body

        def touch(s: _State) -> Tensor:
            site = s.motion(obj)
            total = torch.zeros_like(s.d.time)
            local = site.rot.transpose(1, 2)[:, None]
            for pair in s.contacts:
                if body not in pair.bodies:
                    continue
                direction = pair.normal if body == pair.bodies[0] else -pair.normal
                origin = pair.point - site.pos[:, None]
                t, _ = shape(matvec(local, origin), matvec(local, direction), size)
                magnitude = (pair.normal * pair.force).sum(-1)
                total = total + (((t >= 0) & (t < MISS)) * magnitude.clamp_min(0)).sum(-1)
            return total[:, None]

        return touch
    if kind in {"FORCE", "TORQUE"}:
        root = f.mounts[obj].body
        f.subtree(m, root)
        if m.neq or not root:
            raise NotImplementedError(
                "Force/torque sensors require non-world sites and no equalities"
            )
        return lambda s: s.wrench(obj, kind == "TORQUE")
    if kind == "MAGNETOMETER":
        return lambda s: s.motion(obj).local(f.magnetic)
    attr = {"ACCELEROMETER": "acc", "GYRO": "omega", "VELOCIMETER": "vel"}[kind]
    return lambda s: s.motion(obj).local(getattr(s.motion(obj), attr))


class Sensors:
    """Read sensor channels in MJCF order with MuJoCo cutoff semantics."""

    def __init__(
        self,
        mjm: mujoco.MjModel,
        device: torch.device,
        dtype: torch.dtype,
        forces: Forces | None = None,
    ):
        m = mjm
        self._forces = forces if forces is not None else Forces(m, device, dtype)
        self._frames = Frames(m, device, dtype)
        self.needs_energy = False
        self.needs_contacts = False
        self._channels = []
        meshes: dict[int, TriangleMesh] = {}
        for attr in ("sensor_delay", "sensor_interval", "sensor_history"):
            if np.any(getattr(m, attr, 0)):
                raise NotImplementedError(f"Unsupported sensor timing option {attr}")
        for i in range(m.nsensor):
            kind = mujoco.mjtSensor(int(m.sensor_type[i])).name.removeprefix("mjSENS_")
            self.needs_contacts |= kind in {"FORCE", "TORQUE", "TOUCH", "CONTACT"}
            self.needs_energy |= kind in {"E_KINETIC", "E_POTENTIAL"}
            reader = _compile(m, self._frames, i, kind, meshes)
            cutoff = float(m.sensor_cutoff[i]) if kind != "GEOMFROMTO" else 0.0
            self._channels.append((reader, cutoff, int(m.sensor_datatype[i]), int(m.sensor_dim[i])))

    def compute(
        self, kin: Kinematics, data: Data, contacts: tuple[ContactBatch, ...] = ()
    ) -> Tensor:
        """Evaluate all channels, retaining the world dimension on device."""
        state = _State(self._frames, kin, data, self._forces)
        state.contacts = contacts
        output = []
        for i, (read, cutoff, datatype, width) in enumerate(self._channels):
            value = read(state)
            if value.shape != (data.nworld, width):
                raise ValueError(f"sensor {i} produced an invalid output shape {value.shape}")
            if cutoff > 0:
                if datatype == mujoco.mjtDataType.mjDATATYPE_REAL:
                    value = value.clamp(-cutoff, cutoff)
                elif datatype == mujoco.mjtDataType.mjDATATYPE_POSITIVE:
                    value = value.clamp_max(cutoff)
            output.append(value)
        return torch.cat(output, -1) if output else data.qpos[:, :0]
