"""SpatialRT Mode A on torch_npu. The background plates are registered to grasp.xml."""

from __future__ import annotations

import ctypes
import math
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ...camera import DEFAULT_IMAGE_SIZE
from ..observations import Appearance, Imager, VisualFrame
from .mesh import workcell_mesh

CAMERAS = {
    "main": ((0.0, -0.61, 0.65), -45.0, 90.0, 48.0),
    "side": ((0.54, 0.0, 0.44), -math.degrees(math.atan(1 / 1.4)), 0.0, 52.0),
}


@lru_cache(maxsize=1)
def _native():
    default = Path(__file__).resolve().parents[4] / "build/spatialrt"
    root = Path(os.getenv("MJW_SPATIALRT_DIR", str(default))).resolve()
    if not (root / "libspatialrt_ascend910b.so").is_file():
        raise FileNotFoundError(
            "build SpatialRT first with scripts/build-spatialrt.sh and set MJW_SPATIALRT_DIR"
        )
    # CANN puts the generated AIV stubs in a sibling directory.
    for name in ("gb", "lf"):
        ctypes.CDLL(
            str(root / "lib" / f"libspatialrt_ascend910b_{name}.so"), mode=ctypes.RTLD_GLOBAL
        )
    lib = ctypes.CDLL(str(root / "libspatialrt_ascend910b.so"))
    version = lib.spatialrt_ascend_kernel_version
    version.restype = ctypes.c_int
    if version() != 0x300:
        raise RuntimeError("unexpected SpatialRT ABI, rebuild the pinned checkout")
    draw = lib.spatialrt_ascend_render_gbuffer_batch
    draw.argtypes = (
        [ctypes.c_void_p] * 15
        + [ctypes.c_int] * 6
        + [ctypes.c_float] * 2
        + [ctypes.c_int] * 2
        + [ctypes.c_void_p]
    )
    draw.restype = ctypes.c_int
    return draw, torch.npu.current_device()


def plate(name, size):
    """Filter color in area space, sample Z at one pixel to avoid mixing occlusion edges."""
    with np.load(Path(__file__).parents[2] / "tasks" / "workcell.npz", allow_pickle=False) as src:
        image = torch.from_numpy(src[name + "_rgb"])
        depth = torch.from_numpy(src[name + "_z"])
    if (
        image.shape != (640, 640, 3)
        or depth.shape != (640, 640)
        or not torch.isfinite(depth).all()
        or depth.min() <= 0
    ):
        raise ValueError("invalid workcell calibration data")
    rgb = F.interpolate(image.permute(2, 0, 1)[None].float(), size=(size, size), mode="area")
    z = F.interpolate(depth[None, None].float(), size=(size, size), mode="nearest-exact")
    return rgb[0].permute(1, 2, 0).round().byte().contiguous(), z[0, 0].contiguous()


def link_poses(xpos, qpos, indices):
    """Reflect X for the left-handed native basis. Quaternion vector parts are axial."""
    p = xpos.index_select(1, indices)
    x, y, z = p.unbind(-1)
    pos = torch.stack((-100 * x, 100 * y, 100 * z), -1)
    w, qx, qy, qz = qpos[:, 8:12].unbind(-1)
    rot = torch.stack((qx, -qy, -qz, w), -1)
    identity = rot.new_zeros(len(p), 3, 4)
    identity[..., 3] = 1.0
    return torch.cat((pos, torch.cat((identity, rot[:, None]), 1)), -1).contiguous()


class WorkcellCamera(Imager):
    """Fixed cameras with independent intrinsics, sharing one dynamic proxy across worlds."""

    def __init__(self, host, views, size=DEFAULT_IMAGE_SIZE, *, device, worlds):
        if device.type != "npu" or size % 16 or not 32 <= size <= 512:
            raise ValueError("SpatialRT requires Ascend and size 32..512 divisible by 16")
        if not views or not set(views) <= CAMERAS.keys() or len(set(views)) != len(views):
            raise ValueError("workcell supports unique main and side views only")
        if worlds > 65535:
            raise ValueError("SpatialRT batch exceeds 65535 worlds")
        super().__init__(host, views, size, size, device=device)
        self.backend = "spatialrt"
        self.worlds = worlds
        self._draw, current = _native()
        if current != device.index or torch.npu.current_device() != current:
            raise RuntimeError("use one NPU per process and select the device before rendering")
        vertices, normals, colors, links, triangles = workcell_mesh()
        vertices *= (-100.0, 100.0, 100.0)
        normals[:, 0] *= -1.0
        self._mesh = tuple(
            torch.as_tensor(x, device=device) for x in (vertices, normals, colors, links, triangles)
        )
        self._ids_body = torch.tensor(
            [host.body(k).id for k in ("wrist", "left", "right", "object")],
            device=device,
            dtype=torch.long,
        )
        self._scratch = torch.empty(worlds, len(self._mesh[0]), 8, device=device)
        self._index = torch.zeros(worlds, dtype=torch.int32, device=device)
        self._plates = []
        for name in views:
            pos, pitch, yaw, fov = CAMERAS[name]
            cam = host.camera(name)
            if not np.allclose(cam.pos, pos) or not np.isclose(float(host.cam_fovy[cam.id]), fov):
                raise ValueError("rebake workcell after changing camera calibration")
            x, y, z = pos
            coords = torch.tensor(
                [-100 * x, 100 * y, 100 * z, pitch, yaw, 0.0], device=device, dtype=torch.float32
            )
            rgb, depth = plate(name, size)
            self._plates.append(
                (rgb.to(device), (depth * 100).to(device), coords.repeat(worlds, 1), fov)
            )
        self._z = torch.stack([entry[1] for entry in self._plates])[None] * 0.01
        self._ray_world = None
        self._stream = torch.npu.current_stream(device).npu_stream

    def _draw_view(self, poses, plate):
        rgb, depth, camera, fov = plate
        out = torch.empty(
            self.worlds, self.height, self.width, 4, dtype=torch.float16, device=self._device
        )
        ptr = [t.data_ptr() for t in (*self._mesh, rgb, depth, poses, camera, self._index)]
        rc = self._draw(
            *ptr,
            None,
            self._scratch.data_ptr(),
            None,
            None,
            out.data_ptr(),
            self.worlds,
            len(self._mesh[0]),
            len(self._mesh[-1]),
            4,
            self.width,
            self.height,
            fov,
            1.0,
            1,
            1,
            self._stream,
        )
        if rc:
            raise RuntimeError(f"SpatialRT G-buffer launch failed: {rc}")
        return out

    def _shadow(self, depth, eye, axes, d):
        # The upstream four-caster shadow is tied to its own 12-link rig.
        # Only modulate the horizontal mat, leaving all foreground pixels untouched.
        from ...math3d import matvec

        if self._ray_world is None:
            self._ray_world = matvec(axes[:1, :, None, None], self._rays)
        p = eye[:, :, None, None] + self._z[..., None] * self._ray_world
        x, y, z = p.unbind(-1)
        mat = (
            (z.abs() < 0.002)
            & (x.abs() < 0.29)
            & (y.abs() < 0.275)
            & ((depth - self._z).abs() < 0.001)
        )
        ox, oy, h = d.qpos[:, 5:8].unbind(1)
        h = h[:, None, None, None].clamp(0.04, 0.5)
        dx = x - ox[:, None, None, None]
        dy = y - oy[:, None, None, None]
        r2 = dx.square() + dy.square()
        contact = torch.exp(-r2 / 0.0012) * (0.04 / h).square()
        dist = (dx - 0.43 * h).square() + (dy - 0.24 * h).square()
        shadow = torch.exp(-dist / (0.0015 + 0.27 * h.square())) * (0.04 / h)
        cx, cy, cz = d.qpos[:, :3].unbind(1)
        cz = cz[:, None, None, None]
        palm = ((x - cx[:, None, None, None] - 0.29 * cz) / 0.135).square() + (
            (y - cy[:, None, None, None] - 0.17 * cz) / 0.072
        ).square()
        factor = 1 - 0.40 * contact - 0.32 * shadow - 0.17 * torch.exp(-palm)
        return torch.where(mat, factor, 1.0)

    @torch.no_grad()
    def capture(self, d, style: Appearance | None = None):
        if (
            d.nworld != self.worlds
            or d.xpos.device != self._device
            or d.xpos.dtype != torch.float32
        ):
            raise ValueError("incompatible SpatialRT camera batch")
        if torch.npu.current_stream(self._device).npu_stream != self._stream:
            raise RuntimeError("render on the stream used to construct the workcell")
        poses = link_poses(d.xpos, d.qpos, self._ids_body)
        # With async host task queues, direct ACL calls must be ordered with torch kernels.
        queued = os.getenv("TASK_QUEUE_ENABLE") != "0"
        if queued:
            torch.npu.current_stream(self._device).synchronize()
        frames = [self._draw_view(poses, p) for p in self._plates]
        if queued:
            torch.npu.current_stream(self._device).synchronize()
        rgba = torch.stack(frames, 1).float()
        depth = rgba[..., 3].contiguous()
        camera = [p.compute(d.xpos, d.xmat) for p in self._poses]
        eye = torch.stack([p[0] for p in camera], 1)
        axes = torch.stack([p[1] for p in camera], 1)
        rgb = rgba[..., :3] * self._shadow(depth, eye, axes, d)[..., None]
        if style is not None:
            rgb = rgb * style.tint[:, None, 0, None, None, :].clamp_min(0).sqrt()
        color = (rgb.clamp(0, 1) * 255).round().byte().permute(0, 1, 4, 2, 3).contiguous()
        # Upstream Mode A has no segmentation channel. Never invent labels for training.
        return VisualFrame(color, depth, torch.full_like(depth, -1, dtype=torch.int32), eye, axes)
