"""Capture a pose refresh and camera pass with stable input and output storage."""

import torch

from ..model import Data, Model
from .observations import Appearance, Imager, VisualFrame
from .poses import refresh_poses


class CameraGraph:
    """Replay on the current stream. Copy returned tensors before the next replay."""

    def __init__(self, m: Model, d: Data, camera: Imager, style: Appearance | None = None):
        if m.device.type != "npu":
            raise ValueError("CameraGraph requires an Ascend device")
        self._inputs = m, d, camera, style
        self.device = m.device

        def render():
            refresh_poses(m, d)
            return camera.capture(d, style)

        with torch.npu.device(m.device):
            stream = torch.npu.Stream()
            stream.wait_stream(torch.npu.current_stream())
            with torch.npu.stream(stream):
                for _ in range(3):
                    render()
            stream.synchronize()
            self._graph = torch.npu.NPUGraph()
            with torch.npu.graph(self._graph, stream=stream):
                self._frame = render()
            torch.npu.current_stream().wait_stream(stream)

    def replay(self) -> VisualFrame:
        with torch.npu.device(self.device):
            self._graph.replay()
        return self._frame
