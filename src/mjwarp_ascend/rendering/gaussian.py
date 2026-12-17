"""Depth-tested anisotropic Gaussian overlays for small static scene layers."""

from __future__ import annotations

import torch
from torch import Tensor

from ..math3d import matmul3, matvec, normalize_quat, quat_matrix
from .observations import Imager, VisualFrame


class GaussianLayer:
    """Front-to-back Gaussian alpha composition in perspective camera space.

    Inputs are static world-space centers [N,3], positive standard deviations
    [N,3], orientations [N,4] (wxyz), linear opacity [N] and RGB [N,3] in [0,1].
    Only appearance changes. The underlying metric depth and IDs remain geometric.
    """

    def __init__(
        self,
        camera: Imager,
        centers: Tensor,
        scales: Tensor,
        rotations: Tensor,
        opacity: Tensor,
        colors: Tensor,
    ):
        if camera._offsets is not None or min(camera.width, camera.height) < 2:
            raise ValueError("perspective views of at least 2x2 are required")
        n = len(centers)
        tensors = (centers, scales, rotations, opacity, colors)
        shapes = ((n, 3), (n, 3), (n, 4), (n,), (n, 3))
        for t, shape in zip(tensors, shapes, strict=True):
            if (
                t.shape != shape
                or t.device != camera._device
                or t.dtype != torch.float32
                or not torch.isfinite(t).all()
            ):
                raise ValueError("expected finite FP32 Gaussian parameters on the camera device")
        if not n or (scales <= 0).any() or (rotations.square().sum(-1) < 1e-12).any():
            raise ValueError("empty layer or degenerate Gaussian")
        if any(((t < 0) | (t > 1)).any() for t in (opacity, colors)):
            raise ValueError("colors and opacity must be in [0,1]")
        self.centers = centers.detach().clone()
        self.basis = quat_matrix(normalize_quat(rotations.detach())) * scales.detach()[:, None, :]
        self.rgba = torch.cat((colors.detach(), opacity.detach()[:, None]), 1)
        self._near = camera._near
        self._uv = camera._rays[..., :2]
        self._variance = 0.25 * (self._uv[:, 1, 1] - self._uv[:, 0, 0]).square()
        self._chunk = max(1, 262144 // (camera.views * camera.width * camera.height))

    def _project(self, eye, axes):
        local = axes.transpose(-2, -1)[:, :, None]
        xyz = matvec(local, self.centers - eye[:, :, None])
        z = -xyz[..., 2]
        depth = z.clamp_min(max(self._near, 1.0e-7))
        mean = xyz[..., :2] / depth[..., None]
        # Differentiate x/(-z), y/(-z) against each scaled principal axis.
        basis = matmul3(local, self.basis)
        j = (basis[..., :2, :] + mean[..., None] * basis[..., 2:3, :]) / depth[..., None, None]
        a, b = j.unbind(-2)
        vx = (a * a).sum(-1) + self._variance[None, :, None, 0]
        vy = (b * b).sum(-1) + self._variance[None, :, None, 1]
        xy = (a * b).sum(-1)
        inv = (vx * vy - xy.square()).clamp_min(1.0e-20).reciprocal()
        conic = torch.stack((vy * inv, -2 * xy * inv, vx * inv), -1)
        rgba = self.rgba.expand(*mean.shape[:-1], 4)
        attributes = torch.cat((mean, z[..., None], conic, rgba), -1)
        order = z.argsort(-1)
        return attributes.gather(2, order[..., None].expand_as(attributes))

    def _compose(self, rgb, depth, eye, axes):
        sorted_points = self._project(eye, axes)
        trans = torch.ones_like(depth)
        total = torch.zeros_like(rgb, dtype=depth.dtype)
        block = max(1, min(64, 1048576 // depth.numel()))
        u, v = self._uv.unbind(-1)
        for points in sorted_points.split(block, 2):
            x, y, z, a, b, c, r, g, blue, opacity = points[..., None, None, :].unbind(-1)
            dx = u[None, :, None] - x
            dy = v[None, :, None] - y
            power = (a * dx.square() + b * dx * dy + c * dy.square()).clamp_min(0.0)
            visible = (
                (z >= self._near)
                & ((depth[:, :, None] == 0) | (z < depth[:, :, None]))
                & (power < 18)
            )
            alpha = torch.where(visible, opacity * (-0.5 * power).exp(), 0.0).clamp_max(0.9999)
            accum = (1 - alpha).log().cumsum(2)
            prior = torch.cat((torch.zeros_like(accum[:, :, :1]), accum[:, :, :-1]), 2)
            weight = trans[:, :, None] * prior.exp() * alpha
            total = total + torch.stack([(weight * ch).sum(2) for ch in (r, g, blue)], 2)
            trans = trans * accum[:, :, -1].exp()
        return (total * 255 + trans[:, :, None] * rgb).clamp(0, 255).round().byte()

    @torch.no_grad()
    def composite(self, frame: VisualFrame) -> Tensor:
        """Return RGB bytes [B,V,3,H,W] with geometry occluding deeper splats."""
        if frame.depth.shape[1:] != self._uv.shape[:3]:
            raise ValueError("frame layout differs from the calibrated camera")
        out = torch.empty_like(frame.rgb)
        for start in range(0, len(out), self._chunk):
            i = slice(start, start + self._chunk)
            out[i] = self._compose(frame.rgb[i], frame.depth[i], frame.eye[i], frame.axes[i])
        return out
