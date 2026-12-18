"""Bake YCB UV textures into six direction maps per object for the NPU preview."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

NAMES = ("FoamBrick", "GelatinBox", "TomatoSoupCan")
SIZE = 256


def directions():
    # Major axis X,Y,Z. Within each pair the positive face precedes the negative.
    axis = (np.arange(SIZE) + 0.5) * 2 / SIZE - 1
    u, v = np.meshgrid(axis, axis)
    faces = np.stack([np.stack((u * 0 + sign, u, v), -1) for sign in (1, -1)])
    return np.concatenate([np.roll(faces, i, axis=-1) for i in range(3)])


def bake(cache, root, name):
    v = cache[name + "/v"].astype(float)
    if name == "TomatoSoupCan":
        a = np.deg2rad(221)
        v[:, :2] = v[:, :2] @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    half = np.abs(v).max(0)
    f = cache[name + "/f"]
    # Interpolate within individual OBJ triangles to keep the UV seams separate.
    grid = np.array([(i, j, 11 - i - j) for i in range(12) for j in range(12 - i)]) / 11
    pos = (grid @ (v[f] / half)).reshape(-1, 3)
    pos /= np.linalg.norm(pos, axis=-1, keepdims=True).clip(min=1e-8)
    uv = (grid @ cache[name + "/uv"][f]).reshape(-1, 2)
    d = directions()
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    ids = cKDTree(pos).query(d, workers=4)[1]
    with Image.open(root / (name + ".png")) as img:
        tex = np.asarray(img)
    px = (uv[ids, 0] * tex.shape[1]).astype(int).clip(0, tex.shape[1] - 1)
    py = ((1 - uv[ids, 1]) * tex.shape[0]).astype(int).clip(0, tex.shape[0] - 1)
    return tex[py, px], half.astype(np.float32)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("assets", type=Path)
    a = p.parse_args()
    target = Path(__file__).resolve().parents[2] / "src/mjwarp_ascend/tasks/ycb_maps.npz"
    with np.load(a.assets / "meshes.npz", allow_pickle=False) as cache:
        maps, half = zip(*(bake(cache, a.assets, n) for n in NAMES), strict=True)
    np.savez_compressed(target, colors=np.stack(maps), half=np.stack(half))
    print(target, target.stat().st_size)
