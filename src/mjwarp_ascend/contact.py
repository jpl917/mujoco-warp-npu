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

from .collision import PrimitivePair, candidates, point_jacobian, tangents
from .dynamics import Kinematics
from .linear import solve_spd
from .math3d import matvec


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
        self.shape = PrimitivePair(m, i, j, device, dtype)
        self.i, self.j = i, j
        self.inv = float(m.body_invweight0[self.shape.a, 0] + m.body_invweight0[self.shape.b, 0])
        self.ratio = float(m.opt.impratio)
        self.material = None
        if pair is not None:
            if m.pair_gap[pair] < 0 or m.pair_margin[pair] < 0:
                raise NotImplementedError("Negative pair margin or gap is unsupported")
            self.margin = float(m.pair_margin[pair] - m.pair_gap[pair])
            self.dim = int(m.pair_dim[pair])
            self.material = torch.tensor(m.pair_friction[pair], device=device, dtype=dtype)
            self.response = _Response(m, m.pair_solref[pair], m.pair_solimp[pair])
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

    def rows(self, kin: Kinematics, vel: Tensor, friction: Tensor) -> _Rows:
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
        pyramid = torch.cat((base + tangent, base - tangent), 2)
        # Pyramidal R matches the friction impedance of the elliptic formulation.
        mu2 = slide_u.squeeze(-1).square()
        inv = (2 * self.inv / self.ratio) * mu2 * (1 + mu2)
        return self.response.rows(pyramid, gap, inv, vel)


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

    def rows(self, pos: Tensor, vel: Tensor) -> _Rows:
        q = pos[:, self.pos]
        gap = torch.stack((q - self.low, self.high - q), -1)
        return self.response.rows(self.jac.expand(q.shape[0], -1, -1, -1), gap, self.inv, vel)


class ContactSolver:
    """Fixed-iteration semismooth Newton solver with a batched line search."""

    def __init__(
        self, m: mujoco.MjModel, device: torch.device, dtype: torch.dtype, iterations: int
    ):
        if iterations < 1:
            raise ValueError("Constraint iterations must be positive")
        self.iterations = iterations
        flags = mujoco.mjtDisableBit
        disabled = int(m.opt.disableflags)
        self.active = False
        if disabled & int(flags.mjDSBL_CONSTRAINT):
            return
        if m.neq and not disabled & int(flags.mjDSBL_EQUALITY):
            raise NotImplementedError("Equality constraints are unsupported")
        basis = torch.eye(m.nv, device=device, dtype=dtype)
        self.limits = []
        if not disabled & int(flags.mjDSBL_LIMIT):
            self.limits = [_Limit(m, j, basis) for j in range(m.njnt) if m.jnt_limited[j]]
        self.pairs = []
        if not disabled & int(flags.mjDSBL_CONTACT):
            for i, j, pair in candidates(m):
                if m.opt.cone != mujoco.mjtCone.mjCONE_PYRAMIDAL:
                    raise NotImplementedError("Only pyramidal contact cones are supported")
                if m.opt.enableflags & int(mujoco.mjtEnableBit.mjENBL_OVERRIDE):
                    raise NotImplementedError("Contact parameter override is unsupported")
                self.pairs.append(_Pair(m, i, j, pair, device, dtype))

        self.loss = None
        if not disabled & int(flags.mjDSBL_FRICTIONLOSS) and np.any(m.dof_frictionloss):
            indices = np.flatnonzero(m.dof_frictionloss)
            responses = [_Response(m, m.dof_solref[i], m.dof_solimp[i]) for i in indices]
            self.loss = torch.tensor(m.dof_frictionloss[indices], device=device, dtype=dtype)
            self.friction_jac = torch.stack([basis[int(i)] for i in indices])
            self.damping = torch.tensor([r.b for r in responses], device=device, dtype=dtype)
            imp = np.array([r.low if r.width > 1e-15 else (r.low + r.high) / 2 for r in responses])
            weight = imp / ((1 - imp) * m.dof_invweight0[indices])
            self.friction_weight = torch.tensor(weight, device=device, dtype=dtype)

        self.active = bool(self.pairs or self.limits or self.loss is not None)
        if self.active:
            if m.opt.noslip_iterations:
                raise NotImplementedError("NoSlip postprocessing is unsupported")
            self.trials = torch.tensor([0.5**i for i in range(10)], device=device, dtype=dtype)

    def solve(
        self, kin: Kinematics, qpos: Tensor, qvel: Tensor, smooth_acc: Tensor, geom_friction: Tensor
    ) -> Tensor:
        """Minimize the sum of Gauss' principle and convex constraint penalties."""
        if not self.active:
            return smooth_acc
        rows = [limit.rows(qpos, qvel) for limit in self.limits]
        rows.extend(pair.rows(kin, qvel, geom_friction) for pair in self.pairs)
        if self.loss is not None:
            jac = self.friction_jac.expand(qvel.shape[0], -1, -1)
            ref = -self.damping * matvec(jac, qvel)
            rows.append(_Rows(jac, ref, self.friction_weight.expand_as(ref)))
        jac, ref, weight = (torch.cat(column, 1) for column in zip(*rows, strict=True))
        transpose = jac.transpose(1, 2)
        acceleration = smooth_acc
        for _ in range(self.iterations):
            residual = matvec(jac, acceleration) - ref
            derivative, curvature = self._penalty(residual, weight)
            smooth = matvec(kin.mass, acceleration - smooth_acc)
            gradient = smooth + matvec(transpose, derivative)
            # Sum weighted outer products without mixed-precision matrix multiply.
            hessian = kin.mass + (
                (jac * curvature[..., None]).unsqueeze(-1) * jac.unsqueeze(-2)
            ).sum(1)
            direction = solve_spd(hessian, -gradient)
            # Evaluate the directional derivative of all trial steps in parallel.
            along = matvec(jac, direction)
            candidate = residual[:, None] + self.trials[:, None] * along[:, None]
            slopes, _ = self._penalty(candidate, weight[:, None])
            linear = (smooth * direction).sum(-1, keepdim=True)
            quadratic = (matvec(kin.mass, direction) * direction).sum(-1, keepdim=True)
            slope = linear + self.trials * quadratic + (slopes * along[:, None]).sum(-1)
            tolerance = 1e-5 * (gradient * direction).sum(-1, keepdim=True).abs()
            accepted = (slope <= tolerance) * self.trials
            scale = accepted.amax(-1, keepdim=True).clamp_min(0.5**10)
            acceleration = acceleration + scale * direction
        return acceleration

    def _penalty(self, residual: Tensor, weight: Tensor) -> tuple[Tensor, Tensor]:
        """Return first and generalized second derivatives per constraint."""
        if self.loss is None:
            return residual.clamp_max(0) * weight, (residual < 0) * weight
        split = residual.shape[-1] - self.loss.shape[0]
        dry = residual[..., split:] * weight[..., split:]
        clipped = torch.minimum(torch.maximum(dry, -self.loss), self.loss)
        first = torch.cat((residual[..., :split].clamp_max(0) * weight[..., :split], clipped), -1)
        active = torch.cat((residual[..., :split] < 0, dry.abs() < self.loss), -1)
        return first, active * weight
