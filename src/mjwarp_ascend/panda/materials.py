"""Object-space color maps and contact shadows for the Panda workcell."""

from pathlib import Path

import numpy as np
import torch

from ..math3d import matvec
from .workcell import OBJECTS


def sample(colors, point):
    """Sample a [6, S, S, 3] cube map in the object's normalized frame."""
    x, y, z = point.unbind(-1)
    ax, ay, az = x.abs(), y.abs(), z.abs()
    first = (ax >= ay) & (ax >= az)
    second = ay >= az

    def select(a, b, c):
        return torch.where(first, a, torch.where(second, b, c))

    major = select(x, y, z)
    scale = major.abs().clamp_min(1e-6)
    axis = (~first).long() + (~first & ~second).long()
    face = axis * 2 + (major < 0).long()
    side = colors.shape[1]

    def pixel(v):
        return ((v / scale + 1) * (side * 0.5)).clamp(0, side - 1).long()

    u = pixel(select(y, z, x))
    v = pixel(select(z, x, y))
    idx = (face * side + v) * side + u
    return colors.view(-1, 3).index_select(0, idx.flatten()).view(*idx.shape, 3)


class ObjectMaterials:
    """Shading only. Keep all depth and visibility tests in the native renderer."""

    def __init__(self, host, device):
        path = Path(__file__).parents[1] / "tasks/ycb_maps.npz"
        with np.load(path, allow_pickle=False) as maps:
            colors, half = maps["colors"], maps["half"]
        if colors.shape != (3, 6, 256, 256, 3) or colors.dtype != np.uint8:
            raise ValueError("invalid YCB color maps")
        if half.shape != (3, 3) or not np.isfinite(half).all() or not (half > 0).all():
            raise ValueError("invalid YCB dimensions")
        self.maps = torch.as_tensor(colors, device=device, dtype=torch.float16) / 255
        self.half = torch.as_tensor(half, device=device)
        self.ids = [host.body(name).id for name in OBJECTS]
        self.hand = host.body("hand").id

    def desk(self, rgb, points, data):
        # Height-attenuated tabletop shadow; a wider soft footprint for the hand.
        shade = 1.0
        for body, h, r in zip(
            (*self.ids, self.hand),
            (0.026, 0.0365, 0.051, 0.10),
            (0.043, 0.044, 0.038, 0.085),
            strict=True,
        ):
            p = data.xpos[:, body, None, None]
            above = (p[..., 2] - h).clamp(0, 0.5)
            radius = r + above * 0.38
            delta = points[..., :2] - p[..., :2] - above[..., None] * 0.3
            falloff = delta.square().sum(-1) / radius.square()
            shade = shade * (1 - 0.36 * (-falloff * 0.87).exp() / (1 + above * 16))
        return rgb * shade[..., None]

    def shade(self, index, data, eye, ray, layer):
        body = self.ids[index]
        world = eye[:, None, None] + layer[..., 3:4].float() * ray
        delta = world - data.xpos[:, body, None, None]
        local = matvec(data.xmat[:, body, None, None].transpose(-1, -2), delta)
        albedo = sample(self.maps[index], local / self.half[index]).float()
        gain = 0.76 + 0.38 * layer[..., :3].float().mean(-1, keepdim=True)
        return albedo * gain
