"""Perspective-correct mesh rasterization and MJCF RGB texture sampling.

A projected triangle is represented by three homogeneous edge functions.
Processing face blocks keeps scratch storage proportional to the tile budget.
"""

from __future__ import annotations

import mujoco
import numpy as np
import torch
from torch import Tensor

from ..math3d import cross, matvec
from ..ray import MISS


class Texture:
    """Repeat-addressed 2D RGB(A) texture, nearest pixel, top-left origin."""

    def __init__(self, m: mujoco.MjModel, mat: int, tex: int, device: torch.device):
        if m.tex_type[tex] != mujoco.mjtTexture.mjTEXTURE_2D:
            raise NotImplementedError("raster supports 2D RGB textures only")
        self.width = int(m.tex_width[tex])
        self.height = int(m.tex_height[tex])
        addr = int(m.tex_adr[tex])
        channels = int(m.tex_nchannel[tex])
        if channels < 3:
            raise NotImplementedError("texture requires at least three channels")
        image = m.tex_data[addr : addr + self.width * self.height * channels].reshape(-1, channels)
        self.colors = torch.tensor(image[:, :3], device=device, dtype=torch.float32) / 255
        self.repeat = torch.tensor(m.mat_texrepeat[mat], device=device, dtype=torch.float32)

    def __call__(self, uv: Tensor) -> Tensor:
        xy = uv * self.repeat
        u, v = (xy - xy.floor()).unbind(-1)
        index = (v * self.height).long().clamp(0, self.height - 1) * self.width + (
            u * self.width
        ).long().clamp(0, self.width - 1)
        return self.colors.index_select(0, index.flatten()).reshape(*index.shape, 3)


class RasterMesh:
    """Screen-space edge tests with a streaming inverse-depth Z buffer."""

    def __init__(self, m: mujoco.MjModel, mesh: int, device: torch.device, textured: bool):
        a = int(m.mesh_faceadr[mesh])
        faces = slice(a, a + int(m.mesh_facenum[mesh]))
        vertices = m.mesh_vert[m.mesh_face[faces] + m.mesh_vertadr[mesh]].astype(np.float64)
        n = np.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0])
        length = np.linalg.norm(n, axis=1)
        keep = length > 1e-15
        self.tris = torch.tensor(vertices[keep], device=device, dtype=torch.float32)
        self.normals = torch.tensor(
            n[keep] / length[keep, None], device=device, dtype=torch.float32
        )
        self.uv = None
        if textured:
            coords = m.mesh_facetexcoord[faces][keep]
            if m.mesh_texcoordadr[mesh] < 0 or (coords < 0).any():
                raise ValueError("textured mesh requires UV coordinates on every triangle")
            uv = m.mesh_texcoord[coords + m.mesh_texcoordadr[mesh]]
            self.uv = torch.tensor(uv, device=device, dtype=torch.float32)

    def draw(self, rot: Tensor, eye: Tensor, rays: Tensor, near: float):
        # eye and rot map the camera into the mesh-local frame.
        batch, views = eye.shape[:2]
        height, width = rays.shape[1:3]
        best = eye.new_zeros(batch, views, height, width)
        face = torch.zeros_like(best, dtype=torch.long)
        weights = eye.new_zeros((*best.shape, 3)) if self.uv is not None else None
        block = max(1, min(128, 1048576 // best.numel()))
        x, y, _ = rays.unsqueeze(0).unsqueeze(-2).unbind(-1)
        for offset in range(0, len(self.tris), block):
            tri = self.tris[offset : offset + block]
            p = matvec(rot.transpose(-1, -2)[:, :, None, None], tri - eye[:, :, None, None])
            a, b, c = p.unbind(-2)
            e0, e1, e2 = cross(b, c), cross(c, a), cross(a, b)
            determinant = (a * e0).sum(-1)
            valid = determinant.abs() > 1.0e-12
            reciprocal = torch.where(valid, determinant, 1.0).reciprocal()

            def edge(coef, scale=reciprocal):
                u, v, w = (coef * scale[..., None]).unbind(-1)
                return x * u[:, :, None, None] + y * v[:, :, None, None] - w[:, :, None, None]

            u, v, w = edge(e0), edge(e1), edge(e2)
            inv = u + v + w
            inside = (
                valid[:, :, None, None]
                & (u >= 0)
                & (v >= 0)
                & (w >= 0)
                & (inv > 0)
                & (inv <= 1.0 / near)
            )
            depth, index = torch.where(inside, inv, 0.0).max(-1)
            closer = depth > best
            face = torch.where(closer, index + offset, face)
            best = torch.maximum(best, depth)
            if weights is not None:
                bary = (
                    torch.cat([t.gather(-1, index[..., None]) for t in (u, v, w)], -1)
                    / depth.clamp_min(1.0e-15)[..., None]
                )
                weights = torch.where(closer[..., None], bary, weights)
        normals = self.normals.index_select(0, face.flatten()).reshape(*face.shape, 3)
        facing = (matvec(rot.transpose(-1, -2)[:, :, None, None], normals) * rays).sum(
            -1, keepdim=True
        )
        normals = torch.where(facing > 0, -normals, normals)
        z = torch.where(best > 0, best.clamp_min(1.0e-20).reciprocal(), MISS)
        uv = None
        if self.uv is not None:
            uv = (
                self.uv.index_select(0, face.flatten()).reshape(*face.shape, 3, 2)
                * weights[..., None]
            ).sum(-2)
        return z - near, normals, uv


class Materials:
    def __init__(self, m: mujoco.MjModel, visible: list[int], device: torch.device):
        self.meshes = {}
        self.textures = {}
        for i in visible:
            mat = int(m.geom_matid[i])
            tex = int(m.mat_texid[mat, 1]) if mat >= 0 else -1
            if tex >= 0:
                if m.geom_type[i] not in (mujoco.mjtGeom.mjGEOM_PLANE, mujoco.mjtGeom.mjGEOM_MESH):
                    raise NotImplementedError("textures require a plane or UV-mapped mesh")
                self.textures[i] = Texture(m, mat, tex, device)
            if m.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH:
                self.meshes[i] = RasterMesh(m, int(m.geom_dataid[i]), device, tex >= 0)
