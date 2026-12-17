"""Calibrated, non-learned grasp baseline for the orange sphere task."""

import torch
from torch import Tensor

from ..linear import solve_spd
from ..rendering import Imager, VisualFrame


@torch.no_grad()
def locate_ball(camera: Imager, frame: VisualFrame) -> tuple[Tensor, Tensor]:
    """Fit a sphere to orange surface points from all views, without segmentation IDs.

    Camera intrinsics/extrinsics must be calibrated. A regularized, centered
    least-squares fit avoids dependence on the sphere's distance to the origin.
    """
    red, green, blue = frame.rgb.float().unbind(2)
    mask = (red > 24) & (red > 1.55 * green) & (red > 1.7 * blue) & (frame.depth > 0)
    xyz = camera.points(frame)
    if getattr(camera, "backend", None) == "spatialrt":
        # Restrict the calibrated search to the pickup area, excluding the stop button
        # and tools. Only use measured depth, never the simulator's object pose.
        inside = xyz[..., :2].abs().amax(-1) < 0.185
        mask = mask & inside & (xyz[..., 2] < 0.10) & (xyz[..., 2] > 0.003)
    points = torch.where(mask[..., None], xyz, 0.0).flatten(1, 3)
    count = mask.float().flatten(1).sum(1, keepdim=True)
    mean = points.sum(1) / count.clamp_min(1.0)
    delta = (points - mean[:, None]) * mask.flatten(1)[..., None]
    cov = torch.bmm(delta.transpose(1, 2), delta)
    eye = torch.eye(3, dtype=points.dtype, device=points.device)
    rhs = 0.5 * (delta.square().sum(2, keepdim=True) * delta).sum(1)
    center = mean + solve_spd(cov + 1.0e-7 * eye, rhs)
    radius = (points - center[:, None]).square().sum(-1).sqrt()
    error = ((radius - 0.04).abs() * mask.flatten(1)).sum(-1) / count[:, 0].clamp_min(1.0)
    valid = (count[:, 0] >= 12) & (error < 0.004) & torch.isfinite(center).all(1)
    return torch.where(valid[:, None], center, 0.0), valid
