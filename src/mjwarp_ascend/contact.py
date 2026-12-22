"""Dense primal constraint dynamics on batched device tensors.

Implements the continuous-time reference acceleration and inverse
regularization of MJWarp's constraint stage. Each contact pyramid edge is
a unilateral quadratic. Joint dry friction adds a symmetric Huber cost.
"""

from __future__ import annotations

from typing import NamedTuple

import mujoco
import numpy as np
import torch
from torch import Tensor

from .cg import conjugate_direction, secant_step
from .collision import BoxPairBatch, PrimitivePair, candidates, point_jacobian, tangents
from .collision_math import Manifold
from .cone import Cone
from .dynamics import Kinematics
from .equality import Coordinate, Equality
from .linear import solve_spd
from .math3d import matvec


class ContactBatch(NamedTuple):
    """Fixed slots for one geometry pair, with wrench on the second body."""

    geoms: tuple[int, int]
    bodies: tuple[int, int]
    active: Tensor
    gap: Tensor
    point: Tensor
    normal: Tensor
    force: Tensor
    torque: Tensor
    tangent: Tensor


class _Rows(NamedTuple):
    jac: Tensor
    reference: Tensor
    weight: Tensor


class _Response:
    """MuJoCo solref/solimp response curve, with both solref conventions."""

    def __init__(self, m: mujoco.MjModel, ref: np.ndarray, imp: np.ndarray):
        low, high, width, mid, power = map(float, imp)
        self.low = min(0.9999, max(0.0001, low))
        self.high = min(0.9999, max(0.0001, high))
        self.width = width
        self.mid = min(0.9999, max(0.0001, mid))
        self.power = max(1.0, power)
        time, ratio = map(float, ref)
        if time <= 0 and ratio <= 0:
            self.k = -time / self.high**2
            self.b = -ratio / self.high
        elif time > 0 and ratio > 0:
            if not m.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_REFSAFE):
                time = max(time, 2 * m.opt.timestep)
            self.k = 1 / (self.high * time * ratio) ** 2
            self.b = 2 / (self.high * time)
        else:
            raise ValueError("Both solref values must be positive or both nonpositive")

    def impedance(self, gap: Tensor) -> Tensor:
        if self.width <= 1e-15 or self.low == self.high:
            return torch.full_like(gap, 0.5 * (self.low + self.high))
        x = (gap.abs() / self.width).clamp_max(1.0)
        left = self.mid * (x / self.mid).clamp_max(1.0).pow(self.power)
        right = (1 - self.mid) * ((1 - x) / (1 - self.mid)).clamp_max(1.0).pow(self.power)
        return self.low + (self.high - self.low) * torch.where(x <= self.mid, left, 1 - right)

    def rows(self, jac: Tensor, gap: Tensor, inv: Tensor | float, vel: Tensor) -> _Rows:
        """Build rows shaped (worlds, points, edges, nv), then flatten points and edges."""
        imp = self.impedance(gap)
        diagonal = inv * (1.0 - imp) / imp
        weight = (gap < 0) * diagonal.clamp_min(1e-15).reciprocal()
        target = -(self.k * imp * gap).unsqueeze(-1) - self.b * matvec(jac, vel[:, None])
        weights = weight.unsqueeze(-1).expand_as(target)
        return _Rows(jac.flatten(1, 2), target.flatten(1), weights.flatten(1))

    def cone(self, jac, gap, inv, vel, mu2, friction_b=None, *, groups=1) -> Cone:
        imp = self.impedance(gap)
        speed = matvec(jac, vel[:, None])
        damping = self.b if friction_b is None else friction_b
        ref = torch.cat(
            ((-self.k * imp * gap)[..., None] - self.b * speed[..., :1], -damping * speed[..., 1:]),
            -1,
        )
        weight = (gap < 0) * ((1 - imp) * inv / imp).clamp_min(1e-15).reciprocal()
        return Cone(jac, ref, weight[..., None], mu2, groups)


class _Pair:
    """Resolve constant material parameters once, mixing sliding friction per world."""

    def __init__(
        self,
        m: mujoco.MjModel,
        i: int,
        j: int,
        pair: int | None,
        device: torch.device,
        dtype: torch.dtype,
    ):
        self.geoms = (i, j)
        self.shape = PrimitivePair(m, i, j, device, dtype)
        self.detection_margin = float(
            m.pair_margin[pair] if pair is not None else m.geom_margin[i] + m.geom_margin[j]
        )
        self.i, self.j = i, j
        self.inv = float(m.body_invweight0[self.shape.a, 0] + m.body_invweight0[self.shape.b, 0])
        self.ratio = float(m.opt.impratio)
        self.elliptic = m.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC
        self.friction_b = None
        self.material = None
        if m.opt.enableflags & int(mujoco.mjtEnableBit.mjENBL_OVERRIDE):
            self.detection_margin = float(m.opt.o_margin)
            self.margin = float(
                m.opt.o_margin
                - (m.pair_gap[pair] if pair is not None else m.geom_gap[i] + m.geom_gap[j])
            )
            self.dim = int(
                m.pair_dim[pair] if pair is not None else max(m.geom_condim[i], m.geom_condim[j])
            )
            self.material = torch.tensor(m.opt.o_friction, device=device, dtype=dtype)
            self.response = _Response(m, m.opt.o_solref, m.opt.o_solimp)
            return
        if pair is not None:
            if m.pair_gap[pair] < 0 or m.pair_margin[pair] < 0:
                raise NotImplementedError("Negative pair margin or gap is unsupported")
            self.margin = float(m.pair_margin[pair] - m.pair_gap[pair])
            self.dim = int(m.pair_dim[pair])
            self.material = torch.tensor(m.pair_friction[pair], device=device, dtype=dtype)
            self.response = _Response(m, m.pair_solref[pair], m.pair_solimp[pair])
            if self.elliptic and m.pair_solreffriction[pair].any():
                self.friction_b = _Response(m, m.pair_solreffriction[pair], m.pair_solimp[pair]).b
            return

        if any(m.geom_gap[g] < 0 or m.geom_margin[g] < 0 for g in (i, j)):
            raise NotImplementedError("Negative geom margin or gap is unsupported")
        self.margin = float(m.geom_margin[i] + m.geom_margin[j] - m.geom_gap[i] - m.geom_gap[j])
        if m.geom_priority[i] != m.geom_priority[j]:
            self.i = self.j = i if m.geom_priority[i] > m.geom_priority[j] else j
        i, j = self.i, self.j
        self.dim = int(max(m.geom_condim[i], m.geom_condim[j]))
        x, y = float(m.geom_solmix[i]), float(m.geom_solmix[j])
        x, y = (x if x >= 1e-15 else 0), (y if y >= 1e-15 else 0)
        mix = x / (x + y) if x + y >= 1e-15 else 0.5
        left, right = m.geom_solref[i], m.geom_solref[j]
        ref = (
            mix * left + (1 - mix) * right
            if min(left[0], right[0]) > 0
            else np.minimum(left, right)
        )
        imp = mix * m.geom_solimp[i] + (1 - mix) * m.geom_solimp[j]
        self.response = _Response(m, ref, imp)

    def rows(
        self, kin: Kinematics, vel: Tensor, friction: Tensor, contact: Manifold | None = None
    ) -> _Rows | Cone:
        if contact is None:
            contact = self.shape.collide(kin)
        n = contact.normal
        gap = contact.gap - self.margin
        a, b = self.shape.a, self.shape.b
        jac = point_jacobian(kin, b, contact.point) - point_jacobian(kin, a, contact.point)
        jt = jac.transpose(-2, -1)
        normal = matvec(jt, n)
        if self.dim == 1:
            return self.response.rows(normal.unsqueeze(2), gap, self.inv, vel)

        u, v = tangents(n, contact.tangent_hint)
        if self.material is None:
            mu = torch.maximum(friction[:, self.i], friction[:, self.j]).clamp_min(1e-5)
            slide_u = slide_v = mu[:, 0, None, None]
            twist = mu[:, 1, None, None]
            roll_u = roll_v = mu[:, 2, None, None]
        else:
            # Explicit pairs can assign anisotropic sliding and rolling friction.
            coeff = self.material.clamp_min(1e-5).reshape(5, 1, 1, 1)
            slide_u, slide_v, twist, roll_u, roll_v = coeff.unbind(0)
        edges = [slide_u * matvec(jt, u), slide_v * matvec(jt, v)]
        if self.dim >= 4:
            rot = (kin.jacr[:, b] - kin.jacr[:, a]).transpose(-2, -1)[:, None]
            edges.append((twist * matvec(rot, n)).expand_as(normal))
            if self.dim == 6:
                edges.append((roll_u * matvec(rot, u)).expand_as(normal))
                edges.append((roll_v * matvec(rot, v)).expand_as(normal))
        tangent = torch.stack(edges, 2)
        base = normal.unsqueeze(2)
        if self.elliptic:
            jac = torch.cat((base, tangent), 2)
            return self.response.cone(
                jac, gap, self.inv, vel, slide_u.square() / self.ratio, self.friction_b
            )
        pyramid = torch.cat((base + tangent, base - tangent), 2)
        # Pyramidal R matches the friction impedance of the elliptic formulation.
        mu2 = slide_u.squeeze(-1).square()
        inv = (2 * self.inv / self.ratio) * mu2 * (1 + mu2)
        return self.response.rows(pyramid, gap, inv, vel)

    def observe(self, kin: Kinematics, vel: Tensor, friction: Tensor, acc: Tensor) -> ContactBatch:
        """Decode each physical force without relying on the order of active slots."""
        contact = self.shape.collide(kin)
        rows = self.rows(kin, vel, friction, contact)
        n = contact.normal.expand_as(contact.point)
        if isinstance(rows, Cone):
            decoded = -rows.gradient(rows.residual(acc))
        else:
            residual = matvec(rows.jac, acc) - rows.reference
            edges = (-residual * rows.weight).clamp_min(0).reshape(*contact.gap.shape, -1)
            if self.dim == 1:
                decoded = edges
            else:
                p, q = edges.chunk(2, -1)
                decoded = torch.cat((edges.sum(-1, keepdim=True), p - q), -1)
        force = n * decoded[..., :1]
        torque = torch.zeros_like(force)
        u, v = tangents(n, contact.tangent_hint)
        if self.dim > 1:
            if self.material is not None:
                mu = self.material.clamp_min(1e-5)
            else:
                slide, twist, roll = (
                    torch.maximum(friction[:, self.i], friction[:, self.j])
                    .clamp_min(1e-5)
                    .unbind(1)
                )
                mu = torch.stack((slide, slide, twist, roll, roll), 1)[:, None]
            tangent = decoded[..., 1:] * mu[..., : self.dim - 1]
            force = force + tangent[..., :1] * u + tangent[..., 1:2] * v
            if self.dim >= 4:
                torque = tangent[..., 2:3] * n
            if self.dim == 6:
                torque = torque + tangent[..., 3:4] * u + tangent[..., 4:5] * v
        return ContactBatch(
            self.geoms,
            (self.shape.a, self.shape.b),
            contact.gap < self.margin,
            contact.gap,
            contact.point,
            n,
            force,
            torque,
            u,
        )


class _BoxContacts:
    """Pack uniform three-dimensional elliptic box contacts without culling pairs."""

    def __init__(self, pairs: list[_Pair], basis: Tensor):
        self.shapes = BoxPairBatch([p.shape for p in pairs])
        self.count = len(pairs)
        self.i = torch.tensor([p.i for p in pairs], device=basis.device, dtype=torch.long)
        self.j = torch.tensor([p.j for p in pairs], device=basis.device, dtype=torch.long)
        self.response = pairs[0].response
        self.ratio = pairs[0].ratio
        self.inv = basis.new_tensor([p.inv for p in pairs])
        self.margin = basis.new_tensor([p.margin for p in pairs])

    def rows(self, kin: Kinematics, vel: Tensor, friction: Tensor) -> Cone:
        worlds = vel.shape[0]
        contact, jac = self.shapes.collide(kin)
        gap = contact.gap - self.margin.expand(worlds, -1).reshape(-1, 1)
        jt = jac.transpose(-2, -1)
        normal = matvec(jt, contact.normal)
        u, v = tangents(contact.normal)
        slide = friction[..., 0]
        mu = (
            torch.maximum(slide.index_select(1, self.i), slide.index_select(1, self.j))
            .clamp_min(1e-5)
            .reshape(-1, 1, 1)
        )
        rows = torch.stack((normal, mu * matvec(jt, u), mu * matvec(jt, v)), 2)
        inv = self.inv.expand(worlds, -1).reshape(-1, 1)
        speed = vel[:, None].expand(-1, self.count, -1).flatten(0, 1)
        return self.response.cone(
            rows, gap, inv, speed, mu.square() / self.ratio, groups=self.count
        )


class _Limit:
    """One pair of lower and upper joint stops."""

    def __init__(self, m: mujoco.MjModel, j: int, basis: Tensor):
        if m.jnt_type[j] not in (mujoco.mjtJoint.mjJNT_SLIDE, mujoco.mjtJoint.mjJNT_HINGE):
            raise NotImplementedError("Only hinge and slide joint limits are supported")
        self.pos = int(m.jnt_qposadr[j])
        dof = int(m.jnt_dofadr[j])
        self.low = float(m.jnt_range[j, 0] + m.jnt_margin[j])
        self.high = float(m.jnt_range[j, 1] - m.jnt_margin[j])
        self.inv = float(m.dof_invweight0[dof])
        self.response = _Response(m, m.jnt_solref[j], m.jnt_solimp[j])
        self.jac = torch.stack((basis[dof], -basis[dof]))[:, None, :]

    def rows(self, kin: Kinematics, pos: Tensor, vel: Tensor) -> _Rows:
        q = pos[:, self.pos]
        gap = torch.stack((q - self.low, self.high - q), -1)
        return self.response.rows(self.jac.expand(q.shape[0], -1, -1, -1), gap, self.inv, vel)


class _BallLimit:
    """Cone-angle stop on the shortest rotation of a ball joint."""

    def __init__(self, m: mujoco.MjModel, j: int, basis: Tensor):
        self.pos = int(m.jnt_qposadr[j])
        v = int(m.jnt_dofadr[j])
        self.axes = basis[v : v + 3]
        self.bound = float(max(m.jnt_range[j]) - m.jnt_margin[j])
        self.inv = float(m.dof_invweight0[v])
        self.response = _Response(m, m.jnt_solref[j], m.jnt_solimp[j])

    def rows(self, kin: Kinematics, pos: Tensor, vel: Tensor) -> _Rows:
        quat = pos[:, self.pos : self.pos + 4]
        norm = quat[:, 1:].square().sum(-1, keepdim=True).sqrt()
        angle = 2 * torch.atan2(norm, quat[:, :1].abs())
        axis = quat[:, 1:] / norm.clamp_min(1e-15)
        jac = matvec(self.axes.T, torch.where(quat[:, :1] < 0, axis, -axis))
        return self.response.rows(jac[:, None, None], self.bound - angle, self.inv, vel)


class _TendonLimit:
    def __init__(self, m: mujoco.MjModel, i: int, basis: Tensor):
        self.c = Coordinate(m, i, True, basis)
        self.low = float(m.tendon_range[i, 0] + m.tendon_margin[i])
        self.high = float(m.tendon_range[i, 1] - m.tendon_margin[i])
        self.response = _Response(m, m.tendon_solref_lim[i], m.tendon_solimp_lim[i])

    def rows(self, kin: Kinematics, pos: Tensor, vel: Tensor) -> _Rows:
        length, direction = self.c.evaluate(kin, pos)
        jac = torch.stack((direction, -direction), 1).unsqueeze(2)
        gap = torch.cat((length - self.low, self.high - length), 1)
        return self.response.rows(jac, gap, self.c.inv, vel)


class ContactSolver:
    """Fixed-iteration primal Newton or nonlinear CG with batched line search."""

    def __init__(
        self, m: mujoco.MjModel, device: torch.device, dtype: torch.dtype, iterations: int
    ):
        if iterations < 1:
            raise ValueError("Constraint iterations must be positive")
        self.iterations = iterations
        self.cg = m.opt.solver == mujoco.mjtSolver.mjSOL_CG
        flags = mujoco.mjtDisableBit
        disabled = int(m.opt.disableflags)
        self.active = False
        if disabled & int(flags.mjDSBL_CONSTRAINT):
            return
        basis = torch.eye(m.nv, device=device, dtype=dtype)
        self.equalities = []
        if not disabled & int(flags.mjDSBL_EQUALITY):
            for i in range(m.neq):
                self.equalities.append(
                    (Equality(m, i, basis), _Response(m, m.eq_solref[i], m.eq_solimp[i]))
                )
        self.ne = sum(eq.size for eq, _ in self.equalities)
        self.limits = []
        if not disabled & int(flags.mjDSBL_LIMIT):
            for j in np.flatnonzero(m.jnt_limited):
                cls = _BallLimit if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_BALL else _Limit
                self.limits.append(cls(m, j, basis))
            self.limits.extend(_TendonLimit(m, t, basis) for t in np.flatnonzero(m.tendon_limited))
        self.pairs = []
        if not disabled & int(flags.mjDSBL_CONTACT):
            for i, j, pair in candidates(m):
                self.pairs.append(_Pair(m, i, j, pair, device, dtype))

        self.boxes = None
        if len(self.pairs) > 1 and all(
            p.elliptic
            and p.dim == 3
            and p.material is None
            and all(m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX for g in p.geoms)
            and vars(p.response) == vars(self.pairs[0].response)
            for p in self.pairs
        ):
            self.boxes = _BoxContacts(self.pairs, basis)

        self.loss = None
        if not disabled & int(flags.mjDSBL_FRICTIONLOSS):
            self._compile_friction(m, basis)
        self.active = bool(self.equalities or self.pairs or self.limits or self.loss is not None)
        if self.active:
            if m.opt.noslip_iterations:
                raise NotImplementedError("NoSlip postprocessing is unsupported")
            self.trials = basis.new_tensor([0.5**i for i in range(21 if self.cg else 12)])
            if not self.cg and not (self.limits or self.pairs or self.loss is not None):
                self.iterations = 1

    def _compile_friction(self, m: mujoco.MjModel, basis: Tensor) -> None:
        self.friction_tendons = tuple(map(int, np.flatnonzero(m.tendon_frictionloss)))
        rows, loss, damp, weights = [], [], [], []
        for jac, friction, inv, refs, imps in (
            (np.eye(m.nv), m.dof_frictionloss, m.dof_invweight0, m.dof_solref, m.dof_solimp),
            (
                None,
                m.tendon_frictionloss,
                m.tendon_invweight0,
                m.tendon_solref_fri,
                m.tendon_solimp_fri,
            ),
        ):
            for i in np.flatnonzero(friction):
                r = _Response(m, refs[i], imps[i])
                imp = r.low if r.width > 1e-15 else (r.low + r.high) / 2
                if jac is not None:
                    rows.append(jac[i])
                loss.append(friction[i])
                damp.append(r.b)
                weights.append(imp / max(1e-15, (1 - imp) * inv[i]))
        if loss:
            self.loss = basis.new_tensor(np.asarray(loss))
            self.friction_jac = basis.new_tensor(np.asarray(rows).reshape(-1, m.nv))
            self.damping = basis.new_tensor(damp)
            self.friction_weight = basis.new_tensor(np.asarray(weights))

    def _assemble(
        self, kin, qpos, qvel, geom_friction, eq_active
    ) -> tuple[_Rows | None, list[Cone]]:
        rows, cones = [], []
        for eq, response in self.equalities:
            error, jac = eq.evaluate(kin, qpos)
            imp = response.impedance(error.square().sum(-1, keepdim=True).sqrt())
            ref = -response.k * imp * error - response.b * matvec(jac, qvel)
            enabled = eq_active[:, eq.index : eq.index + 1] if eq_active is not None else eq.enabled
            weight = enabled * ((1 - imp) * eq.inv / imp).clamp_min(1e-15).reciprocal()
            rows.append(_Rows(jac, ref, weight.expand_as(error)))
        rows.extend(limit.rows(kin, qpos, qvel) for limit in self.limits)
        # Bound peak scratch for the dense pairwise Hessian products.
        if (
            self.boxes is not None
            and qvel.numel() * qvel.shape[-1] * self.boxes.count * 24 * qvel.element_size()
            <= 128 * 1024**2
        ):
            cones.append(self.boxes.rows(kin, qvel, geom_friction))
        else:
            for pair in self.pairs:
                block = pair.rows(kin, qvel, geom_friction)
                if isinstance(block, Cone):
                    cones.append(block)
                else:
                    rows.append(block)
        if self.loss is not None:
            jac = self.friction_jac.expand(qvel.shape[0], -1, -1)
            if self.friction_tendons:
                extra = torch.stack([kin.ten_J[:, i] for i in self.friction_tendons], 1)
                jac = torch.cat((jac, extra), 1) if jac.shape[1] else extra
            ref = -self.damping * matvec(jac, qvel)
            rows.append(_Rows(jac, ref, self.friction_weight.expand_as(ref)))
        scalar = _Rows(*(torch.cat(col, 1) for col in zip(*rows, strict=True))) if rows else None
        return scalar, cones

    def adhesion(self, k: Kinematics, body: int) -> Tensor:
        """Average negative normal rows over detections, including inactive gaps."""
        row = torch.zeros_like(k.bias)
        count = row[:, :1]
        if not self.active:
            return row
        for pair in self.pairs:
            a, b = pair.shape.a, pair.shape.b
            if body not in (a, b):
                continue
            contact = pair.shape.collide(k)
            detected = (contact.gap < pair.detection_margin).unsqueeze(-1)
            jac = point_jacobian(k, b, contact.point) - point_jacobian(k, a, contact.point)
            normal = matvec(jac.transpose(-1, -2), contact.normal)
            row = row - (normal * detected).sum(1)
            count = count + detected.to(row.dtype).sum(1)
        return row / count.clamp_min(1)

    def observe(
        self, kin: Kinematics, qvel: Tensor, geom_friction: Tensor, acc: Tensor
    ) -> tuple[ContactBatch, ...]:
        if not self.active:
            return ()
        return tuple(p.observe(kin, qvel, geom_friction, acc) for p in self.pairs)

    def force(self, kin, qpos, qvel, acc, geom_friction, eq_active=None) -> Tensor:
        """Inverse constraint response evaluated at a prescribed acceleration."""
        result = torch.zeros_like(acc)
        if not self.active:
            return result
        rows, cones = self._assemble(kin, qpos, qvel, geom_friction, eq_active)
        if rows is not None:
            grad, _ = self._penalty(matvec(rows.jac, acc) - rows.reference, rows.weight)
            result = result - matvec(rows.jac.transpose(1, 2), grad)
        for cone in cones:
            result = cone.accumulate(result, -cone.project_gradient(cone.residual(acc)))
        return result

    def solve(
        self,
        kin: Kinematics,
        qpos: Tensor,
        qvel: Tensor,
        smooth_acc: Tensor,
        geom_friction: Tensor,
        eq_active: Tensor | None = None,
        *,
        fused_solve: bool = False,
    ) -> Tensor:
        """Minimize Gauss' principle plus unilateral, bilateral and cone costs."""
        if not self.active:
            return smooth_acc
        rows, cones = self._assemble(kin, qpos, qvel, geom_friction, eq_active)
        acceleration = smooth_acc
        history = None
        for _ in range(self.iterations):
            smooth = matvec(kin.mass, acceleration - smooth_acc)
            gradient, hessian = smooth, kin.mass
            if rows is not None:
                jac, ref, weight = rows
                residual = matvec(jac, acceleration) - ref
                derivative, curvature = self._penalty(residual, weight)
                gradient = gradient + matvec(jac.transpose(1, 2), derivative)
                # For wide systems avoid a (B,R,V,V) temporary.
                if not self.cg:
                    if jac.shape[-1] > 8 or jac.shape[1] > 64:
                        hessian = hessian + torch.bmm(
                            jac.transpose(1, 2), jac * curvature[..., None]
                        )
                    else:
                        hessian = hessian + (
                            (jac * curvature[..., None]).unsqueeze(-1) * jac.unsqueeze(-2)
                        ).sum(1)
            cone_residuals = []
            for cone in cones:
                r = cone.residual(acceleration)
                cone_residuals.append(r)
                if self.cg:
                    gradient = cone.accumulate(gradient, cone.project_gradient(r))
                else:
                    grad, hess = cone.derivatives(r)
                    gradient, hessian = (
                        cone.accumulate(gradient, grad),
                        cone.accumulate(hessian, hess),
                    )
            if self.cg:
                history = conjugate_direction(kin.mass, gradient, history)
                direction = history.direction
            else:
                direction = solve_spd(hessian, -gradient, fused=fused_solve)
            if not self.cg and not (self.pairs or self.limits or self.loss is not None):
                return acceleration + direction
            linear = (smooth * direction).sum(-1, keepdim=True)
            quadratic = (matvec(kin.mass, direction) * direction).sum(-1, keepdim=True)
            slope = linear + self.trials * quadratic
            if rows is not None:
                along = matvec(jac, direction)
                candidate = residual[:, None] + self.trials[:, None] * along[:, None]
                slopes, _ = self._penalty(candidate, weight[:, None])
                slope = slope + (slopes * along[:, None]).sum(-1)
            for cone, r in zip(cones, cone_residuals, strict=True):
                slope = cone.accumulate(slope, cone.slope(r, direction, self.trials))
            if self.cg:
                # Bracket the directional derivative's zero, then interpolate.
                # A unit preconditioned step bounds a steepest descent minimum.
                scale = secant_step(
                    slope, self.trials, (gradient * direction).sum(-1, keepdim=True)
                )
                acceleration = acceleration + scale * direction
                continue
            tolerance = 1e-5 * (gradient * direction).sum(-1, keepdim=True).abs()
            accepted = (slope <= tolerance) * self.trials
            scale = accepted.amax(-1, keepdim=True).clamp_min(0.5**12)
            acceleration = acceleration + scale * direction
        return acceleration

    def _penalty(self, residual: Tensor, weight: Tensor) -> tuple[Tensor, Tensor]:
        """Gradient and curvature of bilateral, unilateral and Huber rows."""
        if not self.ne and self.loss is None:
            return residual.clamp_max(0) * weight, (residual < 0) * weight
        stop = residual.shape[-1] - (0 if self.loss is None else self.loss.shape[0])
        first, second = [], []
        if self.ne:
            first.append(residual[..., : self.ne] * weight[..., : self.ne])
            second.append(weight[..., : self.ne].expand_as(first[-1]))
        if self.ne < stop:
            r, w = residual[..., self.ne : stop], weight[..., self.ne : stop]
            first.append(r.clamp_max(0) * w)
            second.append((r < 0) * w)
        if self.loss is not None:
            dry = residual[..., stop:] * weight[..., stop:]
            first.append(torch.minimum(torch.maximum(dry, -self.loss), self.loss))
            second.append((dry.abs() < self.loss) * weight[..., stop:])
        return torch.cat(first, -1), torch.cat(second, -1)
