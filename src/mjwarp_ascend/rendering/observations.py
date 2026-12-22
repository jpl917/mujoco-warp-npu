"""Device-resident multi-view observations, per-world appearance and calibrated geometry."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import mujoco
import torch
from torch import Tensor

from ..camera import DEFAULT_IMAGE_SIZE
from ..math3d import matmul3, matvec
from ..model import Data
from ..ray import MISS
from ..render import Camera
from .raster import Materials


@dataclass(frozen=True)
class Appearance:
    """Per-world material multiplier [B,G,3] and camera translation [B,V,3] in world units."""

    tint: Tensor
    translation: Tensor


@dataclass(frozen=True)
class VisualFrame:
    """Channel-first RGB bytes [B,V,3,H,W]. Depth and geom IDs are [B,V,H,W]."""

    rgb: Tensor
    depth: Tensor
    geom_id: Tensor
    eye: Tensor
    axes: Tensor

    def rgbd(self, far: float = 5.0) -> Tensor:
        """Pack normalized RGB and axial depth into [B,4*V,H,W] for a policy."""
        if not 0 < far < float("inf"):
            raise ValueError("far must be finite and positive")
        depth = (self.depth / far).clamp(0, 1)
        return torch.cat((self.rgb.flatten(1, 2).to(depth.dtype) / 255, depth), 1)

    def labels(self, lookup: Tensor) -> Tensor:
        """Map visible geom IDs to class or instance IDs. Background is -1."""
        if (
            lookup.ndim != 1
            or lookup.device != self.depth.device
            or lookup.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("expected an integer label per geom on the image device")
        if lookup.numel() == 0:
            raise ValueError("empty lookup")
        mapped = lookup.index_select(0, self.geom_id.clamp_min(0).long().flatten()).reshape_as(
            self.geom_id
        )
        return torch.where(self.geom_id >= 0, mapped, -1)


class Imager(Camera):
    """Capture dynamic multi-view frames. Even a single camera retains the view axis."""

    def __init__(
        self,
        host: mujoco.MjModel,
        cameras: str | Sequence[str],
        width: int = DEFAULT_IMAGE_SIZE,
        height: int = DEFAULT_IMAGE_SIZE,
        *,
        device: str | torch.device = "npu:0",
        backend: str = "tensor",
        tile_pixels: int = 262144,
    ):
        super().__init__(
            host, [cameras] if isinstance(cameras, str) else cameras, width, height, device=device
        )
        if backend not in ("tensor", "triton", "raster"):
            raise ValueError("backend must be tensor, raster or triton")
        if type(tile_pixels) is not int or tile_pixels < 1:
            raise ValueError("tile_pixels must be a positive integer")
        if not self._geoms:
            raise ValueError("at least one visible geometry is required")
        self.backend = backend
        self.views = len(self._poses)
        self.width = width
        self.height = height
        self._chunk = max(1, tile_pixels // (self.views * width * height))
        self._ngeom = host.ngeom
        self.instances = torch.tensor(host.geom_bodyid, dtype=torch.int32, device=self._device)
        visible = [g[0] for g in self._geoms]
        self._ids = torch.tensor(visible, dtype=torch.long, device=self._device)
        self._bodies = torch.tensor(
            host.geom_bodyid[visible], device=self._device, dtype=torch.long
        )
        self._colors = torch.stack([g[-1] for g in self._geoms])
        self._kind = self._rays.new_tensor([[int(host.geom_type[i]), i] for i in visible])
        self._local = self._pos.index_select(0, self._ids)
        self._orientation = self._rot.index_select(0, self._ids)
        self._sizes = self._size.index_select(0, self._ids)
        self._uv = self._rays[..., :2].permute(0, 3, 1, 2).contiguous()
        self._materials = None
        if backend == "raster":
            if self._offsets is not None or self._near <= 0:
                raise NotImplementedError(
                    "raster requires perspective views and a positive near plane"
                )
            self._materials = Materials(host, visible, self._device)
        if backend == "triton":
            if self._device.type != "npu":
                raise ValueError("triton requires Ascend")
            if self._offsets is not None or not set(host.geom_type[visible]).issubset({0, 2, 6}):
                raise NotImplementedError(
                    "fused path requires perspective cameras and planes, spheres or boxes"
                )
            from .fused import draw

            self._draw = draw

    def appearance(self, worlds: int) -> Appearance:
        return Appearance(
            self._rays.new_ones(worlds, self._ngeom, 3), self._rays.new_zeros(worlds, self.views, 3)
        )

    def _pack(self, d: Data, style: Appearance | None):
        """Transform each primitive once per view, independent of image resolution."""
        poses = [p.compute(d.xpos, d.xmat) for p in self._poses]
        eye = torch.stack([p[0] for p in poses], 1)
        axes = torch.stack([p[1] for p in poses], 1)
        rot = d.xmat.index_select(1, self._bodies)
        center = d.xpos.index_select(1, self._bodies) + matvec(rot, self._local)
        local = matmul3(rot, self._orientation).transpose(-2, -1)
        tint = self._colors.expand(d.nworld, -1, -1)
        if style is not None:
            if (
                style.tint.shape != (d.nworld, self._ngeom, 3)
                or style.translation.shape != eye.shape
            ):
                raise ValueError("appearance batch does not match camera and geometry counts")
            if any(
                x.device != self._device or x.dtype != self._dtype
                for x in (style.translation, style.tint)
            ):
                raise ValueError("appearance dtype or device mismatch")
            eye = eye + style.translation
            tint = tint * style.tint.index_select(1, self._ids)
        rotation = matmul3(local[:, None], axes[:, :, None])
        origin = matvec(local[:, None], eye[:, :, None] - center[:, None])
        return eye, axes, rotation, origin, tint

    def _tile(self, rot, origin, colors):
        shape = (len(rot), self.views, self.height, self.width)
        depth = rot.new_full(shape, MISS)
        rgb = rot.new_zeros((*shape, 3))
        ids = torch.full(shape, -1, device=rot.device, dtype=torch.int32)
        for j, (i, _, intersect, _) in enumerate(self._geoms):
            axes = rot[:, :, j, None, None]
            direction = matvec(axes, self._rays)
            eye = origin[:, :, j, None, None] + self._near * direction
            if self._offsets is not None:
                eye = eye + matvec(axes, self._offsets)
            mesh = self._materials.meshes.get(i) if self._materials is not None else None
            texture = self._materials.textures.get(i) if self._materials is not None else None
            uv = None
            if mesh is not None:
                t, normal, uv = mesh.draw(rot[:, :, j], origin[:, :, j], self._rays, self._near)
            else:
                t, normal = intersect(eye, direction, self._size[i])
            hit = (t >= 0) & (t < MISS) & (t <= depth)
            depth = torch.where(hit, t, depth)
            ids = torch.where(hit, i, ids)
            light = (normal * axes[..., 2]).sum(-1).clamp(0, 1)
            shaded = colors[:, None, j, None, None] * (0.2 + 0.8 * light[..., None])
            if texture is not None:
                if uv is None:
                    uv = (eye + torch.where(hit, t, 0.0)[..., None] * direction)[..., :2]
                shaded = shaded * texture(uv)
            rgb = torch.where(hit[..., None], shaded, rgb)
        return (
            (rgb.clamp(0, 1) * 255).round().byte().permute(0, 1, 4, 2, 3),
            torch.where(ids >= 0, depth + self._near, 0.0),
            ids,
        )

    @torch.no_grad()
    def capture(self, d: Data, style: Appearance | None = None) -> VisualFrame:
        if (
            d.xpos.shape != (d.nworld, self._nbody, 3)
            or d.xpos.device != self._device
            or d.xpos.dtype != torch.float32
        ):
            raise ValueError("camera requires matching FP32 body poses")
        eye, axes, rotation, origin, tint = self._pack(d, style)
        if self.backend == "triton":
            records = torch.cat(
                (
                    rotation.flatten(-2),
                    origin,
                    self._sizes.expand_as(origin),
                    tint[:, None].expand_as(origin),
                    self._kind.expand(*origin.shape[:-1], 2),
                ),
                -1,
            ).contiguous()
            rgb, depth, ids = self._draw(records, self._uv, self._near)
        else:
            shape = (d.nworld, self.views, self.height, self.width)
            rgb = torch.empty(
                d.nworld,
                self.views,
                3,
                self.height,
                self.width,
                device=self._device,
                dtype=torch.uint8,
            )
            depth = eye.new_empty(shape)
            ids = torch.empty(shape, device=self._device, dtype=torch.int32)
            for start in range(0, d.nworld, self._chunk):
                s = slice(start, start + self._chunk)
                rgb[s], depth[s], ids[s] = self._tile(rotation[s], origin[s], tint[s])
        return VisualFrame(rgb, depth, ids, eye, axes)

    def points(self, frame: VisualFrame, *, world: bool = True) -> Tensor:
        """Unproject axial depth. Invalid points are zero, including in world space."""
        xyz = frame.depth[..., None] * self._rays
        if self._offsets is not None:
            xyz = xyz + self._offsets
        if world:
            xyz = frame.eye[:, :, None, None] + matvec(frame.axes[:, :, None, None], xyz)
        return torch.where((frame.depth > 0)[..., None], xyz, 0.0)

    def normals(self, frame: VisualFrame, *, world: bool = True) -> Tensor:
        """Finite-difference surface normals. Silhouettes and missing neighbors give zero."""
        p = self.points(frame, world=world)
        dx = p[:, :, 1:-1, 2:] - p[:, :, 1:-1, :-2]
        dy = p[:, :, :-2, 1:-1] - p[:, :, 2:, 1:-1]
        from ..math3d import cross

        normal = cross(dx, dy)
        unit = normal / normal.square().sum(-1, keepdim=True).sqrt().clamp_min(1e-12)
        ids = frame.geom_id
        mid = ids[:, :, 1:-1, 1:-1]
        valid = (
            (mid >= 0)
            & (mid == ids[:, :, 1:-1, 2:])
            & (mid == ids[:, :, 1:-1, :-2])
            & (mid == ids[:, :, :-2, 1:-1])
            & (mid == ids[:, :, 2:, 1:-1])
        )
        result = torch.zeros_like(p)
        result[:, :, 1:-1, 1:-1] = torch.where(valid[..., None], unit, 0.0)
        return result
