"""Opt-in studio lighting for the bundled MJCF tasks. All distances are in metres."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
import torch
from torch import Tensor

from ..camera import DEFAULT_IMAGE_SIZE
from .observations import Appearance, Imager, VisualFrame


@lru_cache(maxsize=5)
def _texture(name: str, factor: int) -> np.ndarray:
    path = Path(__file__).parents[1] / "tasks/studio.npz"
    with np.load(path, allow_pickle=False) as archive:
        a = archive[name]
    if factor == 1:
        return a
    # Box prefilter once on the host. Use the same grid in the captured graph.
    n = 1024 // factor
    low = a.reshape(n, factor, n, factor, 3).mean(axis=(1, 3)).round().astype(np.uint8)
    return low.repeat(factor, axis=0).repeat(factor, axis=1)


def _visual_model(xml, task):
    """Keep joints, bodies and the physics model intact. Attach decorative shells by name."""
    root = ET.fromstring(xml)
    owners = {}
    if task == "grasp":
        for body, parent, pos, size in [
            ("left", "pad_l", "0 0 .071", ".013 .019 .028"),
            ("right", "pad_r", "0 0 .071", ".013 .019 .028"),
            ("wrist", "bridge", "0 0 .139", ".047 .032 .022"),
            ("wrist", "bridge", "0 0 .34", ".023 .023 .18"),
        ]:
            name = "trim_" + str(len(owners))
            ET.SubElement(
                root.find(f".//body[@name='{body}']"),
                "geom",
                name=name,
                type="box",
                size=size,
                pos=pos,
                contype="0",
                conaffinity="0",
                mass="0",
            )
            owners[name] = parent
    visual = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    return visual, owners


def _sample(atlas: Tensor, index: Tensor | int, u: Tensor, v: Tensor) -> Tensor:
    # Single coalesced RGB fetch per pixel, even for scenes with multiple surfaces.
    x = (u * 1024).clamp(0, 1023).long()
    y = (v * 1024).clamp(0, 1023).long()
    address = (index * 1024 + y) * 1024 + x
    return atlas.index_select(0, address.flatten()).reshape(*x.shape, 3).float() / 255


def _square(x, y):
    return torch.maximum(x.abs(), y.abs())


def _falloff(distance, width):
    return (1 - distance.clamp_min(0) / width).clamp_min(0).square()


def _mix(a, b, w):
    return a + (b - a) * w


def _vec(mask, a, b):
    return torch.where(mask[..., None], a, b)


class StudioCamera:
    """Batched RGB-D for the bundled axis-aligned workcells and mobile robot."""

    def __init__(self, host, xml, task, views, size=DEFAULT_IMAGE_SIZE, *, device, backend):
        if task not in ("grasp", "navigation", "servo"):
            raise ValueError("studio requires a packaged task")
        self.task = task
        self.views = len(views)
        self.width = self.height = size
        model, owners = _visual_model(xml, task)
        if model.nbody != host.nbody:
            raise ValueError("visual and physical body layouts disagree")
        self.camera = Imager(model, views, size, size, device=device, backend=backend)
        self.camera._near = float(host.vis.map.znear * host.stat.extent)
        self._device = device
        self._names = {model.geom(i).name: i for i in range(model.ngeom)}
        mapping = [host.geom(owners.get(name, name)).id for name in self._names]
        self._mapping = torch.tensor(mapping, device=device, dtype=torch.long)
        self._bodies = torch.tensor(model.geom_bodyid, device=device, dtype=torch.long)
        self._local = self.camera._pos
        self._size = self.camera._size
        self._count = host.ngeom
        self.instances = torch.tensor(host.geom_bodyid, device=device, dtype=torch.int32)
        keys = {
            "grasp": ("bench", "bridge"),
            "servo": ("bench",),
            "navigation": ("floor", "wall", "crate"),
        }[task]
        factor = 8 if size <= 64 else 4 if size <= 128 else 2 if size <= 256 else 1
        atlas = np.stack([_texture(k, factor) for k in keys])
        # Floating point on Ascend also avoids host fallback for byte gathers.
        self.atlas = torch.as_tensor(atlas.reshape(-1, 3), device=device, dtype=torch.float16)
        self.up = self._size.new_tensor([0.0, 0.0, 1.0])
        self.palette = self._size.new_tensor(
            [
                [0.88, 0.90, 0.94],
                [0.19, 0.21, 0.24],
                [0.51, 0.57, 0.62],
                [0.16, 0.43, 0.64],
                [0.93, 0.30, 0.061],
                [0.11, 0.67, 0.95],
                [0.91, 0.26, 0.10],
                [0.23, 0.82, 0.32],
                [0.95, 0.96, 0.97],
                [0.38, 0.43, 0.48],
                [0.98, 0.84, 0.65],
            ]
        )
        pixels = 2097152 if self._size.device.type == "npu" else 262144
        self._chunk = max(1, pixels // (self.views * size * size))

    def appearance(self, worlds):
        return Appearance(
            self._size.new_ones(worlds, self._count, 3), self._size.new_zeros(worlds, self.views, 3)
        )

    def points(self, frame, *, world=True):
        return self.camera.points(frame, world=world)

    def normals(self, frame, *, world=True):
        return self.camera.normals(frame, world=world)

    def _room(self, frame, p):
        """Extend open wall tops up to the ceiling only for cameras inside the room."""
        eye = frame.eye[:, :, None, None]
        from ..math3d import matvec

        rays = matvec(frame.axes[:, :, None, None], self.camera._rays)
        ox, oy, oz = eye.unbind(-1)
        dx, dy, dz = rays.unbind(-1)
        tx = (1.54 - torch.where(dx > 0, ox, -ox)) / dx.abs().clamp_min(1e-6)
        ty = (2.04 - torch.where(dy > 0, oy - 0.2, 0.2 - oy)) / dy.abs().clamp_min(1e-6)
        tz = (2.56 - oz) / dz.clamp_min(1e-6)
        dist = torch.minimum(tx, torch.minimum(ty, tz))
        extend = (oz < 2.56) & ((frame.depth <= 0) | (dist < frame.depth - 1e-4))
        depth = torch.where(extend, dist, frame.depth)
        ids = frame.geom_id
        g = self._names
        side = torch.where(dx > 0, g["right"], g["left"])
        end = torch.where(dy > 0, g["front"], g["rear"])
        wall = torch.where(tx < ty, side, end)
        ceiling = extend & (tz <= torch.minimum(tx, ty))
        ids = torch.where(extend, wall.to(ids.dtype), ids)
        p = eye + rays * depth[..., None]
        return p, depth, ids, ceiling

    def _surfaces(self, p, ids, centres, ceiling):
        x, y, z = p.unbind(-1)
        g = self._names
        c = self.palette

        def delta(name):
            return (p - centres[:, None, None, None, g[name]]).unbind(-1)

        if self.task == "navigation":
            lateral = (ids == g["left"]) | (ids == g["right"])
            wall = lateral | (ids == g["front"]) | (ids == g["rear"])
            box = ids == g["obstacle"]
            a, b, h = delta("obstacle")
            side = a.abs() - 0.23 > b.abs() - 0.21
            u = torch.where(lateral, (y - 0.2) / 4.08, x / 3.08) + 0.5
            u = torch.where(lateral, 0.045 + u * 0.30, u)
            u = torch.where(wall, u, x / 4.4 + 0.5)
            v = torch.where(wall, 1 - z / 2.56, 0.5 - (y - 0.2) / 4.4)
            u = torch.where(box, torch.where(side, b / 0.42, a / 0.46) + 0.5, u)
            v = torch.where(box, 1 - z / 0.38, v)
            tex = _sample(self.atlas, wall.long() + 2 * box.long(), u, v)
            top = box & (z > 0.3799)
            rim = _square(a / 0.23, b / 0.21)
            lid = _mix(c[1], c[10], _falloff((rim - 0.86).abs(), 0.07)[..., None])
            tex = _vec(top, lid * 0.69 + c[4] * 0.31, tex)
            window = _square((x.abs() - 0.97) / 0.24, (y - 0.17) / 0.76)
            roof = _vec(window < 1, c[8] * 1.65, c[0] * 0.69)
            tile = torch.maximum((x / 0.61).remainder(1), (y / 0.61).remainder(1))
            roof = _vec((tile > 0.988) & (window > 1), c[2], roof)
            outside = (x.abs() > 1.66) | ((y - 0.2).abs() > 2.10)
            tex = _vec(outside, c[1] * 0.61, tex)
            return _vec(ceiling, roof, tex)

        scale = 0.86 if self.task == "grasp" else 1.94
        u = (x / scale + 0.5).remainder(1)
        v = (0.5 - y / scale).remainder(1)
        out = _square(x, y) > scale * 0.5
        u = torch.where(out, 0.31 + 0.38 * u, u)
        v = torch.where(out, 0.32 + 0.36 * v, v)
        if self.task == "servo":
            a, b, h = delta("goal")
            ring = _square(a, b)
            marker = _vec((ring - 0.046).abs() < 0.003, c[8], c[6])
            marker = _vec((ring < 0.021) & (torch.minimum(a.abs(), b.abs()) < 0.003), c[8], marker)
            return _vec(ids == g["goal"], marker, _sample(self.atlas, 0, u, v))

        a, b, h = delta("bridge")
        bridge = ids == g["bridge"]
        face = torch.where(b.abs() > 0.0159, a / 0.23, b / 0.032)
        tex = _sample(
            self.atlas,
            bridge.long(),
            torch.where(bridge, 0.5 + face, u),
            torch.where(bridge, 0.5 - h / 0.03, v),
        )
        pads = (ids == g["pad_l"]) | (ids == g["pad_r"])
        local = torch.where(
            (ids == g["pad_l"])[..., None],
            p - centres[:, None, None, None, g["pad_l"]],
            p - centres[:, None, None, None, g["pad_r"]],
        )
        px, py, pz = local.unbind(-1)
        contact = torch.where(ids == g["pad_l"], px > 0.006, px < -0.006)
        jaw = _vec(contact, c[1] * 0.52, c[2])
        jaw = _vec((pz.abs() < 0.039) & (py.abs() < 0.035) & ~contact, c[1], jaw)
        bolt = ((py.abs() - 0.023).square() + (pz.abs() - 0.026).square()).sqrt()
        jaw = _vec((bolt < 0.005) & (bolt > 0.002) & ~contact, c[0], jaw)
        front = py.abs() > 0.0419
        fastener = (px.square() + (pz.abs() - 0.032).square()).sqrt()
        jaw = _vec(front, c[2] * 0.82, jaw)
        jaw = _vec(front & (fastener < 0.0058), c[0], jaw)
        jaw = _vec(front & (fastener < 0.003), c[1] * 0.68, jaw)
        jaw = _vec(front & (px.abs() < 0.006) & (pz.abs() < 0.017), c[1], jaw)
        jaw = _vec((pz.abs() > 0.044) & ~contact, c[3], jaw)
        tex = _vec(pads, jaw, tex)
        tex = _vec((ids == g["trim_0"]) | (ids == g["trim_1"]), c[2], tex)
        sleeve = _vec((h - 0.031).abs() < 0.006, c[3], c[1])
        latch = ((a.abs() - 0.032).square() + (h - 0.043).square()).sqrt()
        sleeve = _vec(latch < 0.004, c[0], sleeve)
        sleeve = _vec(latch < 0.002, c[1], sleeve)
        sleeve = _vec((a.abs() < 0.013) & ((h - 0.043).abs() < 0.003), c[7], sleeve)
        tex = _vec(ids == g["trim_2"], sleeve, tex)
        shaft = _vec(torch.minimum(a.abs(), b.abs()) < 0.006, c[1], c[2])
        return _vec(ids == g["trim_3"], shaft, tex)

    def _shadow(self, p, centres):
        x, y, z = p.unbind(-1)
        g = self._names
        factor = 1.0
        names = {
            "grasp": ("ball", "bridge", "pad_l", "pad_r"),
            "navigation": ("goal", "robot", "obstacle"),
            "servo": ("goal", "tip"),
        }
        for name in names[self.task]:
            j = g[name]
            ox, oy, h = centres[:, None, None, None, j].unbind(-1)
            a, b = x - ox, y - oy
            radius = self._size[j, 0]
            if name in ("ball", "tip", "robot") or (name == "goal" and self.task == "navigation"):
                dist = (a.square() + b.square()).sqrt()
                spread = radius * 0.39 + h * 0.49
                contact = _falloff(dist - radius * 0.35, radius * 1.48) / (
                    1 + 8 * (h / radius - 1).clamp_min(0)
                )
                shadow = _falloff(
                    ((a - 0.54 * h).square() + (b + 0.38 * h).square()).sqrt() - radius * 0.71,
                    spread,
                )
                factor = factor * (1 - 0.68 * contact) * (1 - 0.44 * shadow)
            else:
                sy = self._size[j, 1]
                edge = torch.maximum(a.abs() - radius, b.abs() - sy)
                dist = torch.maximum((a - 0.54 * h).abs() - radius, (b + 0.38 * h).abs() - sy)
                lift = (h - self._size[j, 2]).clamp_min(0)
                opacity = (radius / (h + 0.001)).clamp(0.18, 0.48)
                ao = _falloff(edge, 0.012 + radius * 0.39) / (1 + 18 * lift)
                factor = factor * (1 - 0.61 * ao) * (1 - opacity * _falloff(dist, 0.01 + h * 0.73))
        return factor

    def _shade(self, frame, centres, tint):
        p = self.points(frame)
        depth, ids = frame.depth, frame.geom_id
        nav = self.task == "navigation"
        if nav:
            p, depth, ids, ceiling = self._room(frame, p)
        else:
            ceiling = torch.zeros_like(ids, dtype=torch.bool)
        g = self._names
        floor = ids == g["floor" if nav else "table"]
        albedo = self._surfaces(p, ids, centres, ceiling)
        # Gather selected centre, half extents and tint without materialising [B,V,H,W,G].
        table = torch.cat((centres, self._size.expand_as(centres), tint), -1)
        count = table.shape[1]
        idx = (
            ids.long().clamp_min(0)
            + torch.arange(len(p), device=p.device)[:, None, None, None] * count
        )
        attr = table.reshape(-1, 9).index_select(0, idx.flatten()).reshape(*ids.shape, 9)
        local = p - attr[..., :3]
        # Round the shading normals over the last 1.5 mm of a machined edge.
        bevel = 0.008 if nav else 0.0015
        n = (local.abs() - attr[..., 3:6] + bevel).clamp_min(0) * local.sign()
        n = _vec(floor, self.up, n)
        if nav:
            nx, ny, nz = n.unbind(-1)
            wall = ~floor & (ids != g["obstacle"]) & (ids != g["goal"]) & (ids != g["robot"])
            n = torch.stack((nx, ny, torch.where(wall, 0.0, nz)), -1)
            n = _vec(ceiling, -self.up, n)
        colors = {"grasp": {"ball": 4}, "servo": {"tip": 5}, "navigation": {"robot": 5, "goal": 7}}
        sphere = torch.zeros_like(floor)
        for name, color in colors[self.task].items():
            mask = ids == g[name]
            sphere = sphere | mask
            albedo = _vec(mask, self.palette[color], albedo)
        n = _vec(sphere, local, n)
        n = n / n.square().sum(-1, keepdim=True).sqrt().clamp_min(1.0e-7)
        view = frame.eye[:, :, None, None] - p
        view = view / view.square().sum(-1, keepdim=True).sqrt().clamp_min(1.0e-7)
        nx, ny, nz = n.unbind(-1)
        key = (-0.54 * nx + 0.38 * ny + nz) * 0.835
        incidence = (view * n).sum(-1).clamp(0, 1)
        rx, ry, rz = (2 * incidence[..., None] * n - view).unbind(-1)
        # Reflected area lights and grazing-angle Fresnel highlights.
        softbox = _square((rx + 0.45) / 0.42, (ry - 0.35) / 0.29)
        spec = _falloff(softbox - 0.52, 0.93) * rz.clamp_min(0)
        strip = _falloff((rx - 0.78).abs(), 0.21) * (rz + 0.1).clamp_min(0)
        rim = (1 - incidence).pow(4)
        illumination = (0.43 + 0.09 * nz + 0.71 * key.clamp_min(0)).sqrt()
        x, y, z = p.unbind(-1)
        extent = 2.65 if nav else (0.55 if self.task == "grasp" else 1.18)
        pool = (1.09 - 0.36 * ((x / extent + 0.26).square() + (y / extent - 0.1).square())).clamp(
            0.49, 1.08
        )
        shade = self._shadow(p, centres)
        illumination = torch.where(floor, shade * pool, illumination)
        if nav:
            illumination = torch.where(wall, 0.85 + 0.12 * key, illumination)
            illumination = torch.where(ceiling, 1.0, illumination)
        strength = torch.where(sphere, 0.89, torch.where(floor, 0.075, 0.21))
        gloss = (spec * 0.78 + strip * 0.43 + rim * 0.26) * strength
        if self.task == "grasp":
            metal = ~(floor | sphere)
            edge = _falloff((nx.abs() + ny.abs() + nz.abs() - 1.36).abs(), 0.33)
            gloss = gloss + metal * (0.19 * edge + 0.055 * (rz + 1))
        # Window light falls across the work area. Fade the penumbra at the far edge.
        shaft = ((x - 0.42 * y) / extent + 0.06).abs()
        sunlight = 1 - _falloff(0.46 - shaft, 0.32)
        illumination = illumination * (1 - 0.14 * sunlight)
        # Sunlit panes and mullions projected onto receivers in world units.
        across = (y - 0.37 * x + 0.35 * z) / extent
        along = (x + 0.35 * y - 0.7 * z) / extent
        pane = _falloff(across.abs() - 0.49, 0.15) * _falloff((along + 0.6).abs() - 0.66, 0.23)
        mullion = _falloff((across - 0.16).abs(), 0.047) + _falloff((along + 0.52).abs(), 0.08)
        patch = pane * (1 - 0.78 * mullion.clamp(0, 1))
        illumination = illumination * (0.90 + 0.42 * patch)
        rgb = (
            albedo * attr[..., 6:].clamp_min(0).sqrt() * illumination[..., None] + gloss[..., None]
        )
        rgb = rgb + patch[..., None] * (self.palette[10] - 0.83) * 0.12
        # Smooth shoulder for highlights on bright paint and light fixtures.
        excess = (rgb - 0.85).clamp_min(0)
        rgb = rgb - excess + excess / (1 + excess * 6.67)
        visible = ids >= 0
        rgb = _vec(visible, rgb, self.palette[9])
        parent = self._mapping.index_select(0, ids.clamp_min(0).long().flatten()).reshape_as(ids)
        parent = torch.where(visible & ~ceiling, parent, -1).int()
        return (rgb.clamp(0, 1) * 255).round().byte().permute(0, 1, 4, 2, 3), depth, parent

    @torch.no_grad()
    def capture(self, d, style=None):
        style = style if style is not None else self.appearance(d.nworld)
        expanded = Appearance(style.tint.index_select(1, self._mapping), style.translation)
        frame = self.camera.capture(d, expanded)
        centres = d.xpos.index_select(1, self._bodies) + self._local
        out = []
        for i in range(0, d.nworld, self._chunk):
            s = slice(i, i + self._chunk)
            part = VisualFrame(
                frame.rgb[s], frame.depth[s], frame.geom_id[s], frame.eye[s], frame.axes[s]
            )
            out.append(self._shade(part, centres[s], expanded.tint[s]))
        rgb, depth, ids = (
            out[0] if len(out) == 1 else (torch.cat(parts) for parts in zip(*out, strict=True))
        )
        return VisualFrame(rgb, depth, ids, frame.eye, frame.axes)
