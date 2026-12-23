"""SpatialRT Mode B room, near-field desk and depth-tested CAD layers."""

from __future__ import annotations

import ctypes
import math
import os
from pathlib import Path

import mujoco
import numpy as np
import torch

from ..camera import DEFAULT_IMAGE_SIZE, CameraPose, camera_rays
from ..math3d import matvec
from ..rendering.observations import Appearance, VisualFrame
from ..rendering.poses import refresh_poses
from ..rendering.spatialrt import _native
from ..rendering.spatialrt.mesh import workcell_mesh
from .materials import ObjectMaterials
from .workcell import OBJECTS, ROOT

LINKS = tuple(f"link{i}" for i in range(8)) + ("hand", "left_finger", "right_finger") + OBJECTS


def orientation(mat):
    """Largest-component quaternion conversion, stable at half-turns. Reflect X."""
    a, b, c, d, e, f, g, h, i = mat.flatten(-2).unbind(-1)
    diag = torch.stack((1 + a - e - i, 1 - a + e - i, 1 - a - e + i, 1 + a + e + i), -1)
    rows = torch.stack(
        (
            torch.stack((diag[..., 0], b + d, c + g, h - f), -1),
            torch.stack((b + d, diag[..., 1], f + h, c - g), -1),
            torch.stack((c + g, f + h, diag[..., 2], d - b), -1),
            torch.stack((h - f, c - g, d - b, diag[..., 3]), -1),
        ),
        -2,
    )
    q = rows.gather(-2, diag.argmax(-1)[..., None, None].expand(*diag.shape[:-1], 1, 4)).squeeze(-2)
    x, y, z, w = q.unbind(-1)
    return torch.stack((x, -y, -z, w), -1) / q.square().sum(-1, keepdim=True).sqrt().clamp_min(1e-7)


def camera_angles(eye, axes):
    """Local right/up/back to left-handed eye (cm), pitch/yaw/roll (degrees)."""
    x, y, z = eye.unbind(-1)
    fx, fy, fz = (-axes[..., 2]).unbind(-1)
    rx, ry, rz = axes[..., 0].unbind(-1)
    flat = (fx.square() + fy.square()).sqrt()
    yaw = torch.where(flat > 1e-6, torch.atan2(fy, -fx), 0.0)
    pitch = torch.atan2(fz, flat)
    sn, cs = yaw.sin(), yaw.cos()
    roll = torch.atan2(fz * (-rx * cs + ry * sn) - rz * flat, rx * sn + ry * cs)
    return torch.stack(
        (
            -x * 100,
            y * 100,
            z * 100,
            pitch * 180 / math.pi,
            yaw * 180 / math.pi,
            roll * 180 / math.pi,
        ),
        -1,
    ).contiguous()


def chunks(panda=True):
    """Fit each draw to the native 1024 triangle and 32-link buffers."""
    if not panda:
        yield ("wrist", "left", "right", "object"), workcell_mesh()
        return
    with np.load(ROOT / "panda.npz", allow_pickle=False) as archive:
        batch = []
        total = 0
        for name in LINKS:
            arrays = [archive[name + "_" + k] for k in ("pos", "normal", "color", "face")]
            if batch and (name in OBJECTS or total + len(arrays[-1]) > 1000):
                yield pack(batch)
                total = 0
                batch = []
            batch.append((name, *arrays))
            total += len(arrays[-1])
        yield pack(batch)


def pack(batch):
    n = 0
    data = []
    for j, (_, p, norm, c, f) in enumerate(batch):
        data.append((p, norm, c, np.full(len(p), j, np.int32), f + n))
        n += len(p)
    arrays = tuple(np.ascontiguousarray(np.concatenate(x)) for x in zip(*data, strict=True))
    if len(arrays[-1]) > 1024 or len(batch) >= 12:
        raise ValueError("native draw limit exceeded")
    return tuple(b[0] for b in batch), arrays


class LightField:
    """Batched named cameras plus one optional free viewpoint shared across a batch."""

    def __init__(self, env, views=("main", "wrist"), size=DEFAULT_IMAGE_SIZE, *, textured=False):
        self.data = env.data
        self.model = env.model
        self.device = env.device
        if self.device.type != "npu" or size % 16 or not 32 <= size <= 512:
            raise ValueError("Mode B requires Ascend and 32..512 pixels divisible by 16")
        if (
            not views
            or len(set(views)) != len(views)
            or not set(views) <= {"main", "side", "wrist", "free"}
        ):
            raise ValueError("select distinct main, side, wrist or free cameras")
        self.size = size
        self.names = tuple(views)
        self.views = len(views)
        self.pack_views = False
        self.batch = env.data.nworld
        if self.batch > 65535:
            raise ValueError("batch too large")
        self.panda = mujoco.mj_name2id(env.host, mujoco.mjtObj.mjOBJ_BODY, "hand") >= 0
        if textured and not self.panda:
            raise ValueError("YCB color maps require PandaEnv")
        self.materials = ObjectMaterials(env.host, self.device) if textured else None
        self._gb, device = _native()
        if device != self.device.index or device != torch.npu.current_device():
            raise ValueError("select the target NPU before constructing the camera")
        self.stream = torch.npu.current_stream(self.device)
        self.queue = os.getenv("TASK_QUEUE_ENABLE") != "0"
        path = Path(
            os.environ.get(
                "MJW_SPATIALRT_DIR", Path(__file__).resolve().parents[3] / "build/spatialrt"
            )
        )
        self._library = ctypes.CDLL(str(path / "libspatialrt_ascend910b.so"))
        self._lf = self._library.spatialrt_ascend_render_lightfield_batch
        self._lf.restype = ctypes.c_int
        self._lf.argtypes = (
            [ctypes.c_void_p] * 15
            + [ctypes.c_int] * 8
            + [ctypes.c_float] * 2
            + [ctypes.c_int] * 3
            + [ctypes.c_void_p]
        )

        def tensor(a):
            return torch.as_tensor(np.ascontiguousarray(a), device=self.device)

        with np.load(ROOT / "lab.npz", allow_pickle=False) as z:
            self.probe = tuple(tensor(z[k]) for k in ("origin", "rgb", "radial_cm"))
        if [tuple(t.shape) for t in self.probe] != [(3,), (6, 128, 128, 3), (6, 128, 128)] or [
            t.dtype for t in self.probe
        ] != [torch.float32, torch.uint8, torch.float32]:
            raise ValueError("invalid room probe")
        with np.load(ROOT / "studio.npz", allow_pickle=False) as z:
            self.wood = tensor(z["bench"].reshape(-1, 3).astype(np.float16))
        self.blue = tensor(np.array([0.06, 0.35, 0.72], np.float32))
        self.groups = []
        self.object_layers = {}
        for names, (p, n, c, link_ids, f) in chunks(self.panda):
            if names[0] in OBJECTS:
                self.object_layers[len(self.groups)] = OBJECTS.index(names[0])
            p *= (-100, 100, 100)
            n[:, 0] *= -1
            ids = tensor(np.asarray([env.host.body(k).id for k in names], np.int64))
            if (
                f.min() < 0
                or f.max() >= len(p)
                or link_ids.min() < 0
                or link_ids.max() >= len(names)
            ):
                raise ValueError("invalid native mesh indices")
            self.groups.append((ids, tuple(map(tensor, (p, n, c, link_ids, f)))))
        self.scratch = torch.empty(
            self.batch, max(len(g[1][0]) for g in self.groups), 8, device=self.device
        )
        self.empty = torch.zeros(size, size, 3, device=self.device, dtype=torch.uint8)
        self.far = torch.full((size, size), 2000.0, device=self.device)
        self.index = torch.zeros(self.batch, dtype=torch.int32, device=self.device)
        self.poses = {}
        self.rays = {}
        self.fov = {}
        for name in self.names:
            cid = env.host.camera("main" if name == "free" else name).id
            self.poses[name] = CameraPose(env.host, cid, self.device, torch.float32)
            self.rays[name] = tensor(camera_rays(env.host, cid, size, size)[0].astype(np.float32))
            self.fov[name] = float(env.host.cam_fovy[cid])
        if self.panda:
            self.set_view((1.12, -0.55, 0.63), (0.49, 0, 0.1))
        else:
            self.set_view((0.46, -0.65, 0.44), (0, 0, 0.09))

    def appearance(self, worlds):
        return Appearance(
            self.data.qpos.new_ones(worlds, self.model.ngeom, 3),
            self.data.qpos.new_zeros(worlds, self.views, 3),
        )

    def set_view(self, eye, target):
        """Change the free camera, in metres. Does not move any physical body."""
        a, b = np.asarray(eye, float), np.asarray(target, float)
        if (
            a.shape != (3,)
            or b.shape != (3,)
            or not np.isfinite([a, b]).all()
            or np.linalg.norm(a - b) < 1e-5
        ):
            raise ValueError("two distinct finite xyz vectors required")
        z = (a - b) / np.linalg.norm(a - b)
        x = np.cross([0, 0, 1], z)
        x = x / np.linalg.norm(x) if np.linalg.norm(x) > 1e-6 else np.array([1.0, 0.0, 0.0])
        axes = np.stack((x, np.cross(z, x), z), 1)
        self.free = tuple(
            torch.tensor(v, dtype=torch.float32, device=self.device).expand(self.batch, *v.shape)
            for v in (a, axes)
        )

    def _render(self, cam, poses, fov):
        def frame():
            return torch.empty(
                self.batch, self.size, self.size, 4, dtype=torch.float16, device=self.device
            )

        if self.queue:
            self.stream.synchronize()
        bg = frame()
        rc = self._lf(
            *([None] * 5),
            *(t.data_ptr() for t in self.probe),
            None,
            cam.data_ptr(),
            None,
            self.scratch.data_ptr(),
            None,
            None,
            bg.data_ptr(),
            1,
            128,
            self.batch,
            0,
            0,
            0,
            self.size,
            self.size,
            fov,
            1.0,
            0,
            1,
            1,
            self.stream.npu_stream,
        )
        if rc:
            raise RuntimeError(f"SpatialRT light field error {rc}")
        layers = []
        for (_, mesh), pose in zip(self.groups, poses, strict=True):
            layer = frame()
            rc = self._gb(
                *(v.data_ptr() for v in (*mesh, self.empty, self.far, pose, cam, self.index)),
                None,
                self.scratch.data_ptr(),
                None,
                None,
                layer.data_ptr(),
                self.batch,
                len(mesh[0]),
                len(mesh[-1]),
                pose.shape[1],
                self.size,
                self.size,
                fov,
                1.0,
                1,
                1,
                self.stream.npu_stream,
            )
            if rc:
                raise RuntimeError(f"SpatialRT mesh error {rc}")
            layers.append(layer)
        if self.queue:
            self.stream.synchronize()
        return bg, layers

    def _compose(self, eye, axes, name, poses, *, rgb_only=False):
        bg, layers = self._render(camera_angles(eye, axes), poses, self.fov[name])
        rays = self.paired_rays if self.pack_views else self.rays[name]
        ray = matvec(axes[:, None, None], rays)
        dz = ray[..., 2]
        distance = -eye[:, None, None, 2] / dz.clamp_max(-1e-6)
        points = eye[:, None, None] + distance[..., None] * ray
        x = points[..., 0] - (0.48 if self.panda else 0)
        y = points[..., 1]
        desk = (dz < 0) & (distance > 0) & (x.abs() < 0.68) & (y.abs() < 0.68)
        u = ((x / 1.36 + 0.5) * 1024).clamp(0, 1023).int()
        v = ((0.5 - y / 1.36) * 1024).clamp(0, 1023).int()
        rgb = self.wood.index_select(0, (v * 1024 + u).flatten()).reshape(*x.shape, 3).float() / 255
        if self.panda:
            stripe = ((x - 0.145).abs() < 0.055) & (y.abs() < 0.27)
            rgb = torch.where(stripe[..., None], self.blue, rgb)
        if self.materials is not None:
            rgb = self.materials.desk(rgb, points, self.data)
        color = torch.where(desk[..., None], rgb, bg[..., :3].float())
        depth = torch.where(desk, distance, bg[..., 3].float())
        for i, layer in enumerate(layers):
            hit = (layer[..., 3] > 0) & (layer[..., 3] < depth)
            if self.materials is not None and i in self.object_layers:
                surface = self.materials.shade(self.object_layers[i], self.data, eye, ray, layer)
            else:
                surface = layer[..., :3].float()
            color = torch.where(hit[..., None], surface, color)
            # Intermediate Z remains necessary for visibility, even for RGB.
            if not rgb_only or i + 1 < len(layers):
                depth = torch.where(hit, layer[..., 3].float(), depth)
        return (color.clamp(0, 1) * 255).round().byte().permute(0, 3, 1, 2), depth

    @torch.no_grad()
    def capture(self, style=None, *, rgb_only=False):
        """Return a VisualFrame, or just a [B,V,3,H,W] byte tensor in RGB mode."""
        if torch.npu.current_stream(self.device).npu_stream != self.stream.npu_stream:
            raise RuntimeError("camera must be used on its creating stream")
        d = self.data
        refresh_poses(self.model, d)
        x, y, z = d.xpos.unbind(-1)
        world = torch.cat((torch.stack((-x, y, z), -1) * 100, orientation(d.xmat)), -1)
        poses = [world.index_select(1, i).contiguous() for i, _ in self.groups]
        cameras = [
            self.free if name == "free" else self.poses[name].compute(d.xpos, d.xmat)
            for name in self.names
        ]
        if self.pack_views:
            # A single world broadcasts its shading inputs across the view batch.
            eye, axes = (torch.cat(parts, 0) for parts in zip(*cameras, strict=True))
            transforms = [pose.expand(self.views, -1, -1).contiguous() for pose in poses]
            rgb, depth = self._compose(eye, axes, self.names[0], transforms, rgb_only=rgb_only)
            color = rgb.unsqueeze(0)
            if not rgb_only:
                z, eye, axes = depth.unsqueeze(0), eye.unsqueeze(0), axes.unsqueeze(0)
        else:
            results = []
            for name, (eye, axes) in zip(self.names, cameras, strict=True):
                rgb, depth = self._compose(eye, axes, name, poses, rgb_only=rgb_only)
                results.append((rgb,) if rgb_only else (rgb, depth, eye, axes))
            color = torch.stack([part[0] for part in results], 1)
            if not rgb_only:
                z, eye, axes = (torch.stack([part[i] for part in results], 1) for i in (1, 2, 3))
        if style is not None:
            gain = style.tint.mean(dim=1)[:, None, :, None, None]
            color = (color.float() * gain).round().clamp(0, 255).byte()
        if rgb_only:
            return color
        return VisualFrame(color, z, torch.full_like(z, -1, dtype=torch.int32), eye, axes)
