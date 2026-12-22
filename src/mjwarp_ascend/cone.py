# Port of the regularized cone cost in MuJoCo's constraint solver.
# SPDX-License-Identifier: Apache-2.0
"""Analytic gradient and curvature for elliptic contacts in scaled coordinates."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from .math3d import matvec


@dataclass(frozen=True, eq=False)
class Cone:
    """One manifold of equal-dimensional cones; tangents include friction scales.

    The scaled residual is (n,t). In the sliding region the penalty is
    w*(n-||t||)^2 / (2*(1+mu²)). In the sticking region it is quadratic.
    """

    jac: Tensor  # [B,points,dim,nv]
    reference: Tensor  # [B,points,dim]
    weight: Tensor  # [B,points,1]
    mu2: Tensor  # [B or 1,1,1]

    groups: int = 1

    def _per_pair(self, x: Tensor) -> Tensor:
        if self.groups == 1:
            return x
        return x[:, None].expand(-1, self.groups, -1).flatten(0, 1)

    def accumulate(self, base: Tensor, terms: Tensor) -> Tensor:
        """Preserve pair order and rounding of the original FP32 solver."""
        if self.groups == 1:
            return base + terms
        for term in terms.unflatten(0, (-1, self.groups)).unbind(1):
            base = base + term
        return base

    def residual(self, acc: Tensor) -> Tensor:
        return matvec(self.jac, self._per_pair(acc)[:, None]) - self.reference

    def _terms(self, r: Tensor, trial: bool):
        n, t = r[..., :1], r[..., 1:]
        norm = t.square().sum(-1, keepdim=True).sqrt()
        length = norm.clamp_min(1e-15)
        u = t / length
        weight = self.weight[:, None] if trial else self.weight
        mu2 = self.mu2[:, None] if trial else self.mu2
        bottom = (norm + mu2 * n <= 0) & (n < 0)
        slide = (n < norm) & (~bottom)
        quadratic = weight * bottom
        surface = weight * slide / (1 + mu2)
        normal = quadratic * n + surface * (n - norm)
        tangent = quadratic / mu2 * t - surface * (n - norm) * u
        return torch.cat((normal, tangent), -1), u, quadratic, surface, n / length

    def gradient(self, r: Tensor) -> Tensor:
        """Derivative in scaled contact coordinates."""
        return self._terms(r, False)[0]

    def project_gradient(self, r: Tensor) -> Tensor:
        """Accumulate generalized forces without allocating a dense Hessian."""
        return matvec(self.jac.flatten(1, 2).transpose(1, 2), self.gradient(r).flatten(1))

    def derivatives(self, r: Tensor) -> tuple[Tensor, Tensor]:
        """Return Jᵀ grad and Jᵀ H J without materializing block diagonals."""
        grad, u, quad, surface, ratio = self._terms(r, False)
        n, t = self.jac[:, :, :1], self.jac[:, :, 1:]
        projection = (t * u[..., None]).sum(-2, keepdim=True)
        normal = (quad + surface)[..., None] * n - surface[..., None] * projection
        tangent = (quad / self.mu2 + surface * (1 - ratio))[..., None] * t
        tangent = tangent + (surface * u)[..., None] * (ratio[..., None] * projection - n)
        hj = torch.cat((normal, tangent), 2)
        j = self.jac.flatten(1, 2)
        gradient = matvec(j.transpose(1, 2), grad.flatten(1))
        hessian = (j.unsqueeze(-1) * hj.flatten(1, 2).unsqueeze(-2)).sum(1)
        return gradient, hessian

    def slope(self, r: Tensor, delta: Tensor, trial: Tensor) -> Tensor:
        along = matvec(self.jac, self._per_pair(delta)[:, None])
        point = r[:, None] + trial[:, None, None] * along[:, None]
        deriv = self._terms(point, True)[0]
        return (deriv * along[:, None]).sum(dim=(-1, -2))
