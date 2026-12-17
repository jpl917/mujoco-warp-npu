"""Dense, batched rigid-body dynamics for articulated MuJoCo models.

The model topology is resolved once on the host. Each step traverses that
topology, executing all worlds together on the device. A forward recursion
propagates spatial Jacobians and accelerations at zero generalized acceleration.
Projecting the resulting inertial wrenches gives the same bias force as inverse
dynamics, without forming a time derivative of each Jacobian.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import mujoco

from .tendon_inertia import TendonInertia

if TYPE_CHECKING:
    from .transmission import Transmission
import torch
from torch import Tensor

from .math3d import cross, integrate_quat, matmul3, matvec, normalize_quat, quat_matrix

_FREE = int(mujoco.mjtJoint.mjJNT_FREE)
_BALL = int(mujoco.mjtJoint.mjJNT_BALL)
_SLIDE = int(mujoco.mjtJoint.mjJNT_SLIDE)
_HINGE = int(mujoco.mjtJoint.mjJNT_HINGE)


@dataclass(frozen=True)
class Kinematics:
    """World-space body poses, origin Jacobians and generalized dynamics.

    All tensors have a leading world dimension. Jacobians have trailing shape
    (nbody, 3, nv). The equation of motion is mass @ qacc + bias = applied.
    """

    xpos: Tensor
    xmat: Tensor
    jacp: Tensor
    jacr: Tensor
    mass: Tensor
    bias: Tensor
    acc: Tensor
    alpha: Tensor
    ten_length: Tensor | None = None
    ten_J: Tensor | None = None
    adhesion: dict[int, Tensor] | None = None
    drives: tuple[Tensor, Tensor] | None = None


@dataclass(frozen=True)
class _Joint:
    kind: int
    q: int
    v: int
    offset: bool


@dataclass(frozen=True)
class _Body:
    parent: int
    joints: range
    contributes_inertia: bool
    has_offset: bool
    has_rotation: bool
    has_com_offset: bool
    has_inertial_rotation: bool


@dataclass(frozen=True)
class _Frame:
    """Body frame at qacc=0. Jacobian rows here are spatial vectors (nv, 3)."""

    pos: Tensor
    rot: Tensor
    jp: Tensor
    jr: Tensor
    omega: Tensor
    acc: Tensor
    alpha: Tensor

    def translated(self, delta: Tensor) -> _Frame:
        """Shift the origin by a world vector rigidly attached to the frame."""
        tangential = cross(self.alpha, delta)
        centripetal = cross(self.omega, cross(self.omega, delta))
        return replace(
            self,
            pos=self.pos + delta,
            jp=self.jp + cross(self.jr, delta.unsqueeze(-2)),
            acc=self.acc + tangential + centripetal,
        )


class Dynamics:
    """Compile immutable model geometry and inertial data for a device."""

    def __init__(
        self,
        m: mujoco.MjModel,
        device: torch.device,
        dtype: torch.dtype,
        transmission: Transmission | None = None,
    ):
        def tensor(value) -> Tensor:
            return torch.tensor(value, device=device, dtype=dtype)

        self._mocap = tuple(map(int, m.body_mocapid))
        self._bodies = tuple(
            _Body(
                parent=int(m.body_parentid[i]),
                joints=range(int(first), int(first + count)),
                contributes_inertia=bool(
                    m.body_weldid[i] != 0 and (m.body_mass[i] or m.body_inertia[i].any())
                ),
                has_offset=bool(m.body_pos[i].any()),
                has_rotation=bool(m.body_quat[i, 1:].any()),
                has_com_offset=bool(m.body_ipos[i].any()),
                has_inertial_rotation=bool(m.body_iquat[i, 1:].any()),
            )
            for i, (first, count) in enumerate(zip(m.body_jntadr, m.body_jntnum, strict=True))
        )
        self._joints = tuple(
            _Joint(int(kind), int(q), int(v), bool(pos.any()))
            for kind, q, v, pos in zip(
                m.jnt_type, m.jnt_qposadr, m.jnt_dofadr, m.jnt_pos, strict=True
            )
        )
        self._nv = m.nv
        self._pos = tensor(m.body_pos)
        self._rot = quat_matrix(tensor(m.body_quat))
        self._ipos = tensor(m.body_ipos)
        self._mounts = tuple(
            (
                name,
                torch.tensor(ids, device=device, dtype=torch.long),
                tensor(pos),
                quat_matrix(tensor(quat)),
            )
            for name, ids, pos, quat in (
                ("geom", m.geom_bodyid, m.geom_pos, m.geom_quat),
                ("site", m.site_bodyid, m.site_pos, m.site_quat),
            )
            if len(ids)
        )
        self._irot = quat_matrix(tensor(m.body_iquat))
        self._mass = tensor(m.body_mass).reshape(-1, 1)
        self._inertia = tensor(m.body_inertia)
        self._anchor = tensor(m.jnt_pos)
        self._axis = tensor(m.jnt_axis)
        self._ref = tensor(m.qpos0)
        self._eye3 = torch.eye(3, device=device, dtype=dtype)
        self._basis = torch.eye(m.nv, device=device, dtype=dtype)
        self._armature = self._basis * tensor(m.dof_armature)
        if m.ntendon and transmission is None:
            from .transmission import Transmission

            transmission = Transmission(m, device, dtype)
        self._transmission = transmission if m.ntendon else None
        self._tendon_inertia = TendonInertia(m, self._basis) if m.tendon_armature.any() else None
        self._gravity = tensor(m.opt.gravity)
        if m.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_GRAVITY):
            self._gravity.zero_()

    def _joint_frame(self, frame: _Frame, j: int, qpos: Tensor, qvel: Tensor) -> _Frame:
        """Compose one joint with the parent frame, in MJCF declaration order."""
        joint = self._joints[j]
        q, v = joint.q, joint.v
        if joint.kind == _FREE:
            # A free joint is always world-rooted. Its translational velocities
            # are global and its angular velocities are in the moving frame.
            rot = quat_matrix(normalize_quat(qpos[:, q + 3 : q + 7]))
            return replace(
                frame,
                pos=qpos[:, q : q + 3],
                rot=rot,
                jp=self._basis[v : v + 3].T.expand_as(frame.jp),
                jr=matmul3(self._basis[v + 3 : v + 6].T, rot.transpose(-1, -2)),
                omega=matvec(rot, qvel[:, v + 3 : v + 6]),
            )
        if joint.kind == _SLIDE:
            axis = matvec(frame.rot, self._axis[j])
            moved = frame.translated(axis * (qpos[:, q : q + 1] - self._ref[q : q + 1]))
            velocity = axis * qvel[:, v : v + 1]
            return replace(
                moved,
                jp=moved.jp + self._basis[v, :, None] * axis[:, None],
                acc=moved.acc + 2 * cross(frame.omega, velocity),
            )

        if joint.offset:
            frame = frame.translated(matvec(frame.rot, self._anchor[j]))
        if joint.kind == _HINGE:
            angle = (qpos[:, q : q + 1] - self._ref[q : q + 1]) * 0.5
            delta = torch.cat((angle.cos(), angle.sin() * self._axis[j]), -1)
            rot = matmul3(frame.rot, quat_matrix(delta))
            axis = matvec(frame.rot, self._axis[j])
            jr = self._basis[v, :, None] * axis[:, None]
            omega = axis * qvel[:, v : v + 1]
        elif joint.kind == _BALL:
            rot = matmul3(frame.rot, quat_matrix(normalize_quat(qpos[:, q : q + 4])))
            jr = matmul3(self._basis[v : v + 3].T, rot.transpose(-1, -2))
            omega = matvec(rot, qvel[:, v : v + 3])
        else:
            raise NotImplementedError(f"Unsupported joint type {joint.kind}")
        rotated = replace(
            frame,
            rot=rot,
            jr=frame.jr + jr,
            omega=frame.omega + omega,
            alpha=frame.alpha + cross(frame.omega, omega),
        )
        if joint.offset:
            return rotated.translated(-matvec(rot, self._anchor[j]))
        return rotated

    def compute(
        self,
        qpos: Tensor,
        qvel: Tensor,
        mocap_pos: Tensor | None = None,
        mocap_quat: Tensor | None = None,
    ) -> Kinematics:
        """Compute kinematics and smooth dynamics, without mutating the state."""
        worlds = qpos.shape[0]
        zero = qpos.new_zeros((worlds, 3))
        jac = qpos.new_zeros((worlds, self._nv, 3))
        world = _Frame(zero, self._eye3.expand(worlds, 3, 3), jac, jac, zero, zero, zero)
        frames = [world]
        mass = self._armature.expand(worlds, -1, -1)
        bias = qpos.new_zeros((worlds, self._nv))

        for i, body in enumerate(self._bodies[1:], 1):
            frame = frames[body.parent]
            slot = self._mocap[i]
            if slot >= 0 and mocap_pos is not None and mocap_quat is not None:
                frame = replace(
                    frame,
                    pos=mocap_pos[:, slot],
                    rot=quat_matrix(normalize_quat(mocap_quat[:, slot])),
                )
            elif body.parent == 0:
                # No inherited motion. Avoid shifting a zero spatial Jacobian
                # and composing with an identity rotation on the device.
                frame = replace(
                    frame,
                    pos=self._pos[i].expand_as(frame.pos),
                    rot=self._rot[i].expand_as(frame.rot),
                )
            else:
                if body.has_offset:
                    frame = frame.translated(matvec(frame.rot, self._pos[i]))
                if body.has_rotation:
                    frame = replace(frame, rot=matmul3(frame.rot, self._rot[i]))
            for j in body.joints:
                frame = self._joint_frame(frame, j, qpos, qvel)
            frames.append(frame)
            if not body.contributes_inertia:
                continue

            # Angular inertia is diagonal in the body's principal frame.
            # Project angular velocities and Jacobians there for Jᵀ I J
            # and Jᵀ (I α + ω × I ω), avoiding a full world inertia tensor.
            if body.has_com_offset:
                frame = frame.translated(matvec(frame.rot, self._ipos[i]))
            axes = frame.rot
            if body.has_inertial_rotation:
                axes = matmul3(axes, self._irot[i])
            angular = matmul3(frame.jr, axes)
            inertia = self._inertia[i]
            linear_mass = torch.bmm(frame.jp, frame.jp.transpose(1, 2)) * self._mass[i]
            angular_mass = torch.bmm(angular * inertia, angular.transpose(1, 2))
            mass = mass + linear_mass + angular_mass

            force = self._mass[i] * (frame.acc - self._gravity)
            local = axes.transpose(1, 2)
            omega = matvec(local, frame.omega)
            torque = inertia * matvec(local, frame.alpha) + cross(omega, inertia * omega)
            bias = bias + matvec(frame.jp, force) + matvec(angular, torque)

        k = Kinematics(
            xpos=torch.stack([f.pos for f in frames], 1),
            xmat=torch.stack([f.rot for f in frames], 1),
            jacp=torch.stack([f.jp for f in frames], 1).transpose(2, 3),
            jacr=torch.stack([f.jr for f in frames], 1).transpose(2, 3),
            mass=mass,
            bias=bias,
            acc=torch.stack([f.acc for f in frames], 1),
            alpha=torch.stack([f.alpha for f in frames], 1),
        )

        if self._transmission is not None:
            length, jacobian = self._transmission.tendon_kinematics(qpos, k)
            k = replace(k, ten_length=length, ten_J=jacobian)
            if self._tendon_inertia is not None:
                mass, bias = self._tendon_inertia.project(k, qvel)
                k = replace(k, mass=mass, bias=bias)
        return k

    def bias_derivative(self, qpos: Tensor, qvel: Tensor) -> Tensor:
        """Differentiate the quadratic RNE bias by exact polarization at fixed q.

        Each evaluation uses a batch of basis perturbations. The symmetric
        difference with unit stride cancels the constant and quadratic terms.
        """
        worlds = qpos.shape[0]
        expanded = qpos[:, None].expand(-1, self._nv, -1).flatten(0, 1)

        def evaluate(directions: Tensor) -> Tensor:
            return self.compute(expanded, directions.flatten(0, 1)).bias.reshape(
                worlds, self._nv, self._nv
            )

        plus = evaluate(qvel[:, None] + self._basis)
        minus = evaluate(qvel[:, None] - self._basis)
        return ((plus - minus) * 0.5).transpose(1, 2)

    def placements(self, k: Kinematics):
        """Yield world poses of mounted geometries and sites as batched tensors."""
        for name, ids, pos, rot in self._mounts:
            axes = k.xmat.index_select(1, ids)
            center = k.xpos.index_select(1, ids) + matvec(axes, pos)
            yield name, center, matmul3(axes, rot)

    def potential(self, kin: Kinematics) -> Tensor:
        """Gravitational energy in world coordinates."""
        centers = kin.xpos + matvec(kin.xmat, self._ipos)
        return -(centers * self._mass * self._gravity).sum(dim=(1, 2))

    def integrate(self, qpos: Tensor, qvel: Tensor, dt: float) -> Tensor:
        """Advance positions by dt at the given generalized velocity."""
        if qpos.shape[-1] == self._nv:
            return qpos + dt * qvel
        parts = []
        for joint in self._joints:
            q, v = joint.q, joint.v
            if joint.kind == _FREE:
                parts.append(qpos[:, q : q + 3] + dt * qvel[:, v : v + 3])
                q, v = q + 3, v + 3
            if joint.kind in (_FREE, _BALL):
                parts.append(integrate_quat(qpos[:, q : q + 4], qvel[:, v : v + 3], dt))
            else:
                parts.append(qpos[:, q : q + 1] + dt * qvel[:, v : v + 1])
        return torch.cat(parts, -1)
