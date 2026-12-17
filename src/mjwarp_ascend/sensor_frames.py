# Adapted from MuJoCo Warp sensor.py, Copyright 2025 The Newton Developers.
# SPDX-License-Identifier: Apache-2.0
"""World-space frame motion and subtree reductions for batched sensors."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING

import mujoco
import numpy as np
import torch
from torch import Tensor

from .contact import ContactBatch
from .dynamics import Kinematics
from .math3d import cross, matmul3, matvec, normalize_quat, quat_matrix

if TYPE_CHECKING:
    from .model import Data

Key = tuple[str, int]


def quat_mul(a: Tensor, b: Tensor) -> Tensor:
    aw, av, bw, bv = a[..., :1], a[..., 1:], b[..., :1], b[..., 1:]
    return torch.cat(
        (aw * bw - (av * bv).sum(-1, keepdim=True), aw * bv + bw * av + cross(av, bv)), -1
    )


@dataclass(frozen=True, eq=False)
class Mount:
    body: int
    position: Tensor
    rotation: Tensor
    quat: Tensor


@dataclass(frozen=True, eq=False)
class Motion:
    pos: Tensor
    rot: Tensor
    vel: Tensor
    omega: Tensor
    acc: Tensor
    alpha: Tensor

    def local(self, vector: Tensor) -> Tensor:
        return matvec(self.rot.transpose(-1, -2), vector)


class Frames:
    """Immutable geometry shared by all sensor observations."""

    def __init__(self, m: mujoco.MjModel, device: torch.device, dtype: torch.dtype):
        self.device, self.dtype = device, dtype
        self.gravity = self.tensor(m.opt.gravity)
        if m.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_GRAVITY):
            self.gravity.zero_()
        self.magnetic = self.tensor(m.opt.magnetic)
        self.mounts: dict[Key, Mount] = {}
        self.parents = tuple(map(int, m.body_parentid))
        self.mocap = tuple(map(int, m.body_mocapid))
        self.mass = self.tensor(m.body_mass[:, None])
        self.inertia = self.tensor(m.body_inertia)
        self.initial = self.tensor(m.body_quat)
        self.axis = self.tensor(m.jnt_axis)
        self.ref = self.tensor(m.qpos0)
        self.joints = [
            tuple(
                (int(m.jnt_type[j]), int(m.jnt_qposadr[j]), j) for j in range(start, start + count)
            )
            for start, count in zip(m.body_jntadr, m.body_jntnum, strict=True)
        ]
        self.subtrees: dict[int, tuple[int, ...]] = {}

    def tensor(self, x: np.ndarray) -> Tensor:
        return torch.tensor(x, device=self.device, dtype=self.dtype)

    def attach(self, m: mujoco.MjModel, key: Key) -> None:
        """Resolve a local sensor frame once, including inertial vs body origin."""
        if key in self.mounts:
            return
        kind, i = key
        if kind == "BODY":
            body, pos, quat = i, m.body_ipos[i], m.body_iquat[i]
        elif kind == "XBODY":
            body, pos, quat = i, np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0])
        elif kind in ("GEOM", "CAMERA", "SITE"):
            if kind == "CAMERA" and m.cam_mode[i] != mujoco.mjtCamLight.mjCAMLIGHT_FIXED:
                raise NotImplementedError("Sensors require fixed camera attachment")
            prefix = "cam" if kind == "CAMERA" else kind.lower()
            body = int(getattr(m, prefix + "_bodyid")[i])
            pos, quat = getattr(m, prefix + "_pos")[i], getattr(m, prefix + "_quat")[i]
        else:
            raise NotImplementedError(f"Unsupported reference frame {kind}")
        q = self.tensor(quat)
        self.mounts[key] = Mount(body, self.tensor(pos), quat_matrix(q), q)

    def subtree(self, m: mujoco.MjModel, root: int) -> tuple[int, ...]:
        if root not in self.subtrees:
            ids = {root}
            for b in range(root + 1, m.nbody):
                if self.parents[b] in ids:
                    ids.add(b)
            self.subtrees[root] = tuple(sorted(ids))
            for b in self.subtrees[root]:
                self.attach(m, ("BODY", b))
        return self.subtrees[root]


class Observations:
    """Cache shared spatial observations only for the current forward pass."""

    def __init__(self, frames: Frames, kin: Kinematics, d: Data):
        self.f, self.k, self.d = frames, kin, d
        self.contacts: tuple[ContactBatch, ...] = ()
        self._motions: dict[Key, Motion] = {}

    @cached_property
    def body_motion(self) -> Motion:
        qv, qa = self.d.qvel[:, None], self.d.qacc[:, None]
        return Motion(
            self.k.xpos,
            self.k.xmat,
            matvec(self.k.jacp, qv),
            matvec(self.k.jacr, qv),
            self.k.acc + matvec(self.k.jacp, qa) - self.f.gravity,
            self.k.alpha + matvec(self.k.jacr, qa),
        )

    def motion(self, key: Key) -> Motion:
        if key not in self._motions:
            mount, base = self.f.mounts[key], self.body_motion
            i = mount.body
            rot = base.rot[:, i]
            delta = matvec(rot, mount.position)
            omega, alpha = base.omega[:, i], base.alpha[:, i]
            v = cross(omega, delta)
            self._motions[key] = Motion(
                base.pos[:, i] + delta,
                matmul3(rot, mount.rotation),
                base.vel[:, i] + v,
                omega,
                base.acc[:, i] + cross(alpha, delta) + cross(omega, v),
                alpha,
            )
        return self._motions[key]

    @cached_property
    def body_quats(self) -> list[Tensor]:
        # Replaying just the rotations preserves quaternion sign through pi.
        f, d = self.f, self.d
        quats = [f.initial[0].expand(d.nworld, 4)]
        for i in range(1, len(f.parents)):
            if f.mocap[i] >= 0:
                quats.append(normalize_quat(d.mocap_quat[:, f.mocap[i]]))
                continue
            orientation = quat_mul(quats[f.parents[i]], f.initial[i])
            for kind, q, j in f.joints[i]:
                if kind == mujoco.mjtJoint.mjJNT_FREE:
                    orientation = normalize_quat(d.qpos[:, q + 3 : q + 7])
                elif kind == mujoco.mjtJoint.mjJNT_BALL:
                    orientation = quat_mul(orientation, normalize_quat(d.qpos[:, q : q + 4]))
                elif kind == mujoco.mjtJoint.mjJNT_HINGE:
                    angle = (d.qpos[:, q : q + 1] - f.ref[q : q + 1]) * 0.5
                    rotation = torch.cat((angle.cos(), angle.sin() * f.axis[j]), -1)
                    orientation = quat_mul(orientation, rotation)
            quats.append(orientation)
        return quats

    def quat(self, key: Key) -> Tensor:
        mount = self.f.mounts[key]
        return quat_mul(self.body_quats[mount.body], mount.quat)

    def subtree(self, root: int, kind: str) -> Tensor:
        """Compute COM, velocity or angular momentum around the subtree COM."""
        ids = self.f.subtrees[root]
        # MuJoCo stores a body's entire subtree contiguously in depth-first order.
        mass = self.f.mass[ids[0] : ids[-1] + 1]
        points = torch.stack([self.motion(("BODY", b)).pos for b in ids], 1)
        total = mass.sum().clamp_min(1e-15)
        com = (mass * points).sum(1) / total
        if kind == "SUBTREECOM":
            return com
        velocity = torch.stack([self.motion(("BODY", b)).vel for b in ids], 1)
        if kind == "SUBTREELINVEL":
            return (mass * velocity).sum(1) / total
        result = cross(points - com[:, None], mass * velocity).sum(1)
        for b in ids:
            frame = self.motion(("BODY", b))
            result = result + matvec(frame.rot, self.f.inertia[b] * frame.local(frame.omega))
        return result

    def wrench(self, key: Key, torque: bool) -> Tensor:
        """Reconstruct the parent reaction including external contact loads."""
        f = self.f
        site = self.motion(key)
        result = torch.zeros_like(site.vel)
        for b in f.subtrees[f.mounts[key].body]:
            com = self.motion(("BODY", b))
            external = self.d.xfrc_applied[:, b]
            force = f.mass[b] * com.acc - external[:, :3]
            if not torque:
                result = result + force
                continue
            local_w = com.local(com.omega)
            moment = f.inertia[b] * com.local(com.alpha) + cross(local_w, f.inertia[b] * local_w)
            result = (
                result
                + matvec(com.rot, moment)
                - external[:, 3:]
                + cross(com.pos - site.pos, force)
            )
        members = f.subtrees[f.mounts[key].body]
        for pair in self.contacts:
            sign = int(pair.bodies[1] in members) - int(pair.bodies[0] in members)
            if sign:
                load = pair.force
                if torque:
                    load = pair.torque + cross(pair.point - site.pos[:, None], pair.force)
                result = result - sign * load.sum(1)
        return site.local(result)
