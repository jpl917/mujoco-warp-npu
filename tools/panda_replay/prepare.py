"""Build a lossless triangle/UV cache for offline Panda replay from the source OBJ files."""

import argparse
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import trimesh
from PIL import Image

TASKS = Path(__file__).resolve().parents[2] / "src/mjwarp_ascend/tasks"
ITEMS = ("FoamBrick", "GelatinBox", "TomatoSoupCan")


def prepare(sources, out):
    out.mkdir(parents=True, exist_ok=True)
    arm = sources / "menagerie/franka_emika_panda"
    objects = sources / "objects/pybullet_object_models/ycb_objects"
    tree = ET.parse(arm / "panda.xml")
    result = {}
    for body in tree.iter("body"):
        name = body.attrib["name"]
        for g in body.findall("geom[@class='visual']"):
            asset = g.attrib["mesh"]
            mesh = trimesh.load(arm / "assets" / (asset + ".obj"), force="mesh", process=False)
            key = "/".join((name, g.attrib["material"], asset))
            result[key + "/v"] = mesh.vertices.astype(np.float32)
            result[key + "/f"] = mesh.faces.astype(np.int32)
            result[key + "/n"] = mesh.vertex_normals.astype(np.float32)
    for name in ITEMS:
        folder = objects / ("Ycb" + name)
        mesh = trimesh.load(folder / "textured_simple_reoriented.obj", force="mesh", process=False)
        if name == "TomatoSoupCan":
            mesh.apply_translation(-mesh.bounds.mean(0))
        else:
            matrix, _ = trimesh.bounds.oriented_bounds(mesh)
            mesh.apply_transform(matrix)
            mesh.apply_transform(np.eye(4)[[2, 0, 1, 3]])
        uv = np.asarray(mesh.visual.uv, dtype=np.float32)
        if uv.shape != (len(mesh.vertices), 2) or not np.isfinite(uv).all():
            raise ValueError(f"bad texture coordinates for {name}")
        result[name + "/v"] = mesh.vertices.astype(np.float32)
        result[name + "/f"] = mesh.faces.astype(np.int32)
        result[name + "/uv"] = uv
        with Image.open(folder / "texture_map.png") as texture:
            texture.convert("RGB").save(out / (name + ".png"), compress_level=1)
    with np.load(TASKS / "studio.npz", allow_pickle=False) as studio:
        Image.fromarray(studio["bench"].reshape(1024, 1024, 3)).save(out / "bench.png")
    np.savez(out / "meshes.npz", **result)
    print(sum(len(v) for k, v in result.items() if k.endswith("/f")), "triangles")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    prepare(a.sources, a.out)
