"""Bound graph memory by staging a fixed number of independent worlds per replay."""

from __future__ import annotations

from dataclasses import fields

import torch

from ..model import Data, Model, make_data
from .graph import CameraGraph
from .observations import Appearance, VisualFrame
from .studio import StudioCamera


class TiledCameraGraph:
    """Reuse one static graph and copy only live rows of the final partial tile.

    The camera updates body poses. Forward both the image and the refreshed poses to
    the caller. All copies and replays are ordered on the calling device stream.
    """

    @torch.no_grad()
    def __init__(self, m: Model, d: Data, camera: StudioCamera, style: Appearance, tile: int):
        if tile < 1 or tile > d.nworld:
            raise ValueError("invalid graph tile size")
        self.data = d
        self.style = style
        self.block = make_data(m, tile)
        self.look = camera.appearance(tile)
        self._stage(0, tile)
        self.graph = CameraGraph(m, self.block, camera, self.look)
        sample = self.graph.replay()
        self._output = VisualFrame(
            *(
                getattr(sample, f.name).new_empty((d.nworld, *getattr(sample, f.name).shape[1:]))
                for f in fields(VisualFrame)
            )
        )

    def _stage(self, start: int, n: int):
        s = slice(start, start + n)
        self.block.qpos[:n].copy_(self.data.qpos[s])
        if self.data.mocap_pos.numel():
            self.block.mocap_pos[:n].copy_(self.data.mocap_pos[s])
            self.block.mocap_quat[:n].copy_(self.data.mocap_quat[s])
        self.look.tint[:n].copy_(self.style.tint[s])
        self.look.translation[:n].copy_(self.style.translation[s])

    @torch.no_grad()
    def replay(self) -> VisualFrame:
        tile = self.block.nworld
        for start in range(0, self.data.nworld, tile):
            n = min(tile, self.data.nworld - start)
            s = slice(start, start + n)
            self._stage(start, n)
            frame = self.graph.replay()
            self.data.xpos[s].copy_(self.block.xpos[:n])
            self.data.xmat[s].copy_(self.block.xmat[:n])
            for f in fields(VisualFrame):
                getattr(self._output, f.name)[s].copy_(getattr(frame, f.name)[:n])
        return self._output
