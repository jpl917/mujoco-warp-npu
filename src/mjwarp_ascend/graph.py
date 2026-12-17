"""Optional static Ascend graph for repeated steps with fixed device buffers."""

from __future__ import annotations

from dataclasses import fields

import torch

from .forward import step
from .model import Data, Model, check_layout


class StepGraph:
    """Capture one step without consuming the caller's initial state.

    Keep the graph alive until all replay work is complete. Only mutate buffer
    contents in place. Create a new graph if the model, storage or batch changes.
    Capture must be performed outside concurrent work on the same process.
    """

    @torch.no_grad()
    def __init__(self, model: Model, data: Data):
        check_layout(model, data)
        if model.device.type != "npu":
            raise ValueError("StepGraph requires an Ascend device")
        self.model = model
        self.data = data
        with torch.npu.device(model.device):
            buffers = [getattr(data, field.name) for field in fields(data)]
            backup = [t.clone() for t in buffers]
            stream = torch.npu.Stream()
            stream.wait_stream(torch.npu.current_stream())
            try:
                with torch.npu.stream(stream):
                    step(model, data, nstep=3)
                stream.synchronize()
                self._graph = torch.npu.NPUGraph()
                with torch.npu.graph(self._graph, stream=stream):
                    step(model, data)
            finally:
                torch.npu.current_stream().wait_stream(stream)
                for dst, src in zip(buffers, backup, strict=True):
                    if dst.numel():
                        dst.copy_(src)
                torch.npu.current_stream().synchronize()

    def replay(self) -> None:
        """Enqueue one simulation step on the current stream."""
        with torch.npu.device(self.model.device):
            self._graph.replay()
