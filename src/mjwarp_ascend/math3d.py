"""Broadcastable spatial algebra using real-valued device tensors.

Vectors occupy the last dimension. Quaternions use MuJoCo's scalar-first
convention and rotations map local column vectors into the parent frame.
"""

from __future__ import annotations

import torch
from torch import Tensor


def cross(a: Tensor, b: Tensor) -> Tensor:
    """Return a × b, including when the operands have different batch ranks."""
    ax, ay, az = a.unbind(-1)
    bx, by, bz = b.unbind(-1)
    return torch.stack((ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx), -1)


def matvec(matrix: Tensor, vector: Tensor) -> Tensor:
    """Compute (..., rows, cols) times (..., cols) with batch broadcasting."""
    return (matrix * vector.unsqueeze(-2)).sum(-1)


def matmul3(a: Tensor, b: Tensor) -> Tensor:
    """Multiply matrices over a spatial axis without reduced-precision GEMM."""
    return (a.unsqueeze(-1) * b.unsqueeze(-3)).sum(-2)


def normalize_quat(q: Tensor) -> Tensor:
    """Normalize rotation quaternions, treating the zero quaternion as identity."""
    length = torch.sqrt((q * q).sum(-1, keepdim=True))
    identity = torch.cat((torch.ones_like(q[..., :1]), torch.zeros_like(q[..., 1:])), -1)
    return torch.where(length < 1e-15, identity, q / length.clamp_min(1e-15))


def quat_matrix(q: Tensor) -> Tensor:
    """Convert a unit quaternion into a 3×3 rotation matrix."""
    w, x, y, z = q.unbind(-1)
    xx, yy, zz = x * x, y * y, z * z
    xy, yz, zx = x * y, y * z, z * x
    wx, wy, wz = w * x, w * y, w * z
    return torch.stack(
        (
            torch.stack((1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (zx + wy)), -1),
            torch.stack((2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx)), -1),
            torch.stack((2 * (zx - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)), -1),
        ),
        -2,
    )


def integrate_quat(q: Tensor, omega: Tensor, dt: float) -> Tensor:
    """Apply the exponential map of body-local angular velocity on the right."""
    speed = torch.sqrt((omega * omega).sum(-1, keepdim=True))
    half_angle = speed * (0.5 * dt)
    scale = torch.where(speed > 1e-15, half_angle.sin() / speed.clamp_min(1e-15), 0.5 * dt)
    real, imag = q[..., :1], q[..., 1:]
    c, v = half_angle.cos(), omega * scale
    scalar = real * c - (imag * v).sum(-1, keepdim=True)
    vector = real * v + c * imag + cross(imag, v)
    return normalize_quat(torch.cat((scalar, vector), -1))
