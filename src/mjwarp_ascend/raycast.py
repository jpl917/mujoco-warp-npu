# Adapted from MuJoCo Warp ray.py, Copyright 2025 The Newton Developers.
# SPDX-License-Identifier: Apache-2.0
"""World-space, batched nearest-hit queries over compiled MuJoCo geometry."""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Integral
from typing import NamedTuple

import mujoco
import numpy as np
import torch
from torch import Tensor

from .math3d import matmul3, matvec, quat_matrix
from .model import Data, resolve_device
from .ray import MISS, TriangleMesh, intersector


class RayHits(NamedTuple):
    """Nearest ray parameters, geometry IDs and world-space unit normals."""

    distance: Tensor
    geom_id: Tensor
    normal: Tensor


class RayCaster:
    """Compile static geometry and group filters, reusing the current body poses."""

    def __init__(
        self,
        mjm: mujoco.MjModel,
        *,
        device: str | torch.device = "npu:0",
        dtype: torch.dtype = torch.float32,
        geomgroup: Sequence[int] | None = None,
        flg_static: bool = True,
        bodyexclude: int = -1,
    ):
        self._nbody = mjm.nbody
        self._ngeom = mjm.ngeom
        self._exclude = self._body_id(bodyexclude)
        groups = np.ones(6, dtype=bool) if geomgroup is None else np.asarray(geomgroup)
        if groups.shape != (6,) or groups.dtype.kind not in "biu":
            raise ValueError("geomgroup must contain six integer or boolean flags")
        if not isinstance(flg_static, bool):
            raise TypeError("flg_static must be a boolean")
        self._device = resolve_device(device, dtype)
        self._dtype = dtype
        self._geoms = []
        meshes: dict[int, TriangleMesh] = {}
        for i in range(mjm.ngeom):
            b = int(mjm.geom_bodyid[i])
            if not flg_static and mjm.body_weldid[b] == 0:
                continue
            if not groups[min(5, max(0, int(mjm.geom_group[i])))]:
                continue
            mat = int(mjm.geom_matid[i])
            if (mjm.mat_rgba[mat, 3] if mat >= 0 else mjm.geom_rgba[i, 3]) == 0:
                continue
            query = intersector(mjm, i, self._device, dtype, meshes)
            self._geoms.append((i, b, query))
        self._pos = torch.tensor(mjm.geom_pos, device=self._device, dtype=dtype)
        self._rot = quat_matrix(torch.tensor(mjm.geom_quat, device=self._device, dtype=dtype))
        self._size = torch.tensor(mjm.geom_size, device=self._device, dtype=dtype)

    def _body_id(self, index: int) -> int:
        if (
            isinstance(index, bool)
            or not isinstance(index, Integral)
            or not -1 <= index < self._nbody
        ):
            raise ValueError("bodyexclude must be -1 or a valid body ID")
        return int(index)

    @torch.no_grad()
    def cast(
        self,
        d: Data,
        origins: Tensor,
        directions: Tensor,
        *,
        bodyexclude: int | Tensor | None = None,
    ) -> RayHits:
        """Cast rays in all worlds after forward has refreshed the body transforms.

        Both inputs are shaped (B, N, 3). Return t such that point = origin +
        t * direction. Normalize directions for metric distances. Misses have
        distance and geom_id -1, and a zero normal. Zero directions miss.
        """
        if (
            d.xpos.shape != (d.nworld, self._nbody, 3)
            or d.xmat.shape != (*d.xpos.shape, 3)
            or d.geom_friction.shape[1] != self._ngeom
        ):
            raise ValueError("data layout does not match ray caster model")
        if not isinstance(origins, Tensor) or not isinstance(directions, Tensor):
            raise TypeError("origins and directions must be tensors")
        if (
            origins.ndim != 3
            or origins.shape != directions.shape
            or origins.shape[0] != d.nworld
            or origins.shape[2] != 3
        ):
            raise ValueError("origins and directions must have the same shape (worlds, rays, 3)")
        if any(
            x.device != self._device or x.dtype != self._dtype
            for x in (d.xpos, d.xmat, origins, directions)
        ):
            raise ValueError("rays and body poses must match the ray caster device and dtype")
        shape = origins.shape[:-1]
        exclude = self._exclude if bodyexclude is None else bodyexclude
        if isinstance(exclude, Tensor):
            if (
                exclude.shape not in ((shape[1],), shape)
                or exclude.device != self._device
                or exclude.dtype not in (torch.int32, torch.int64)
            ):
                raise ValueError(
                    "bodyexclude must be an integer device tensor of shape (N,) or (B,N)"
                )
        else:
            exclude = self._body_id(exclude)
        ids = torch.full(shape, -1, device=self._device, dtype=torch.int32)
        normal = torch.zeros_like(origins)
        if not shape[1] or not self._geoms:
            return RayHits(origins.new_full(shape, -1.0), ids, normal)

        # Scale for the local-space kernels, then restore the caller's ray
        # parameterization. Keep all validity decisions on the device.
        scale = directions.abs().amax(-1)
        valid = (scale > 0) & torch.isfinite(directions).all(-1) & torch.isfinite(origins).all(-1)
        scale = torch.where(valid, scale, 1.0)
        rays = directions / scale[..., None]
        best = origins.new_full(shape, MISS)
        for i, body, query in self._geoms:
            if isinstance(exclude, int) and body == exclude:
                continue
            rotation = matmul3(d.xmat[:, body], self._rot[i])
            center = d.xpos[:, body] + matvec(d.xmat[:, body], self._pos[i])
            local = rotation.transpose(1, 2)[:, None]
            t, n = query(
                matvec(local, origins - center[:, None]), matvec(local, rays), self._size[i]
            )
            hit = valid & (t >= 0) & (t < best)
            if isinstance(exclude, Tensor):
                hit = hit & (exclude != body)
            best = torch.where(hit, t, best)
            ids = torch.where(hit, i, ids)
            normal = torch.where(hit[..., None], matvec(rotation[:, None], n), normal)
        length = normal.square().sum(-1, keepdim=True).sqrt().clamp_min(1e-15)
        return RayHits(torch.where(ids >= 0, best / scale, -1.0), ids, normal / length)
