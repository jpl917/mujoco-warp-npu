"""Optional graph replay for SpatialRT v3 on a single Ascend stream."""

import ctypes
import struct

import torch

from ..camera import DEFAULT_IMAGE_SIZE
from .camera import LightField


class _GraphRenderer(LightField):
    def __init__(self, env, views=("main", "wrist"), size=DEFAULT_IMAGE_SIZE, *, textured=True):
        super().__init__(env, views, size, textured=textured)
        if self.queue:
            raise ValueError("Start the process with TASK_QUEUE_ENABLE=0")
        # Use the exact dependency tree already opened by LightField.
        self.lib = self._library
        if self.lib.spatialrt_ascend_kernel_version() != 0x300:
            raise RuntimeError("Expected SpatialRT 0x300")
        self.sky = self.lib.ascend_launch_lightfield_internal
        self._launch_gb = self.lib.ascend_launch_gbuffer_internal
        for fn, n in ((self.sky, 14), (self._launch_gb, 13)):
            fn.restype = None
            fn.argtypes = [ctypes.c_uint32, ctypes.c_void_p] + [ctypes.c_void_p] * n
        self.null = torch.zeros(4096, device=self.device, dtype=torch.uint8)
        # Private tile scratch: 48 AIV cores x 256 tiles x 1792 FP32 values.
        self.workspace = torch.empty(48 * 256 * 1792, device=self.device, dtype=torch.float32)
        self.tiles = self.size // 16
        self.cores = min(self.tiles * self.batch, 48)
        self.params = {}
        for fov in self.fov.values():
            self.params[fov] = [self._descriptor(fov)]
            for ids, mesh in self.groups:
                self.params[fov].append(
                    self._descriptor(fov, len(mesh[0]), len(mesh[-1]), len(ids))
                )

    def _descriptor(self, fov, v=0, t=0, link_count=0):
        a, b = (1, 128) if not v else (0, 0)
        # Mirror SpatialRTAscendParams in splitspace_ascend910b.h. Keep every
        # descriptor alive: graph replay cannot use the host's rotating DMA ring.
        raw = struct.pack(
            "<14i2f",
            a,
            b,
            self.batch,
            v,
            t,
            link_count,
            self.size,
            self.size,
            self.tiles,
            self.tiles,
            0,
            1,
            1,
            self.cores,
            fov,
            1.0,
        )
        return torch.tensor(list(raw), device=self.device, dtype=torch.uint8)

    def _render(self, cam, poses, fov):
        def frame():
            return torch.empty(
                self.batch, self.size, self.size, 4, dtype=torch.float16, device=self.device
            )

        bg = frame()
        stream = self.stream.npu_stream
        params = self.params[fov]
        self.sky(
            self.cores,
            stream,
            *(
                v.data_ptr()
                for v in (
                    params[0],
                    *([self.null] * 5),
                    *self.probe,
                    self.null,
                    cam,
                    self.scratch,
                    self.workspace,
                    bg,
                )
            ),
        )
        layers = []
        for (_, mesh), pose, desc in zip(self.groups, poses, params[1:], strict=True):
            layer = frame()
            self._launch_gb(
                self.cores,
                stream,
                *(
                    v.data_ptr()
                    for v in (
                        desc,
                        *mesh,
                        self.empty,
                        self.far,
                        self.index,
                        pose,
                        cam,
                        self.scratch,
                        layer,
                    )
                ),
            )
            layers.append(layer)
        return bg, layers


class LiveCamera:
    """Graph-backed RGB-D or RGB. Borrowed outputs are overwritten on the next capture.

    With rgb_only=True capture returns the uint8 [B,V,3,H,W] tensor directly.

    Use on its creating stream, after the environment has allocated stable buffers.
    Use a context manager to release the graph before the device shuts down.
    """

    @torch.no_grad()
    def __init__(
        self,
        env,
        views=("main", "wrist"),
        size=DEFAULT_IMAGE_SIZE,
        *,
        textured=True,
        rgb_only=False,
    ):
        if env.device.type != "npu":
            raise ValueError("LiveCamera requires Ascend")
        self.device = env.device
        self.owner = torch.npu.current_stream(self.device)
        self._graph = None
        self._inputs = env.data
        self._storage = self._pointers()
        stream = torch.npu.Stream(device=self.device)
        stream.wait_stream(self.owner)
        with torch.npu.stream(stream):
            camera = _GraphRenderer(env, views, size, textured=textured)
            for _ in range(3):
                camera.capture(rgb_only=rgb_only)
            stream.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                self._frame = camera.capture(rgb_only=rgb_only)
            stream.synchronize()
        self.owner.wait_stream(stream)
        self._camera = camera
        self._graph = graph

    def _pointers(self):
        d = self._inputs
        return tuple(t.data_ptr() for t in (d.qpos, d.xpos, d.xmat, d.mocap_pos, d.mocap_quat))

    def _check(self):
        if self._graph is None:
            raise RuntimeError("camera closed")
        if torch.npu.current_stream(self.device).npu_stream != self.owner.npu_stream:
            raise RuntimeError("use LiveCamera on its creating stream")
        if self._storage != self._pointers():
            raise RuntimeError("simulation storage changed, recreate the camera")

    @property
    def fov(self):
        return self._camera.fov.copy()

    @torch.no_grad()
    def set_view(self, eye, target):
        self._check()
        # The graph references the original expanded [B, ...] views. Copy into
        # the shared first slice instead of changing the storage addresses.
        camera = self._camera
        original = camera.free
        try:
            camera.set_view(eye, target)
            for dst, src in zip(original, camera.free, strict=True):
                dst[0].copy_(src[0])
        finally:
            camera.free = original

    @torch.no_grad()
    def capture(self):
        self._check()
        self._graph.replay()
        return self._frame

    def close(self):
        if self._graph is not None:
            self.owner.synchronize()
            self._graph = None
            self._frame = None
            self._camera = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
