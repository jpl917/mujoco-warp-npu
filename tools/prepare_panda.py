"""Convert pinned Menagerie and YCB meshes to per-link, bounded rendering batches."""

import argparse
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import trimesh
from scipy.spatial import cKDTree

COLORS = {"white": 0.85, "off_white": 0.76, "black": 0.043, "green": 0.22, "light_blue": 0.5}
OBJECTS = ("FoamBrick", "GelatinBox", "TomatoSoupCan")
NAMES = [f"link{i}" for i in range(8)] + ["hand", "left_finger", "right_finger", *OBJECTS]


def simplify(m, c, budget):
    # Preserve the CAD material boundaries by sampling from the source surface.
    tree = cKDTree(m.vertices)
    geom = trimesh.Trimesh(m.vertices, m.faces, process=True)
    if len(geom.faces) > budget:
        geom = geom.simplify_quadric_decimation(face_count=budget)
    return geom, c[tree.query(geom.vertices)[1]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path)
    args = parser.parse_args()
    arm = args.sources / "menagerie/franka_emika_panda"
    ycb = args.sources / "objects/pybullet_object_models/ycb_objects"
    out = Path(__file__).resolve().parents[1] / "src/mjwarp_ascend/tasks"
    out.mkdir(exist_ok=True, parents=True)
    model = ET.parse(arm / "panda.xml")
    result = {}
    dims = []
    for i, name in enumerate(NAMES):
        if i < 11:
            meshes = []
            colors = []
            for visual in model.findall(f".//body[@name='{name}']/geom[@class='visual']"):
                m = trimesh.load(
                    arm / "assets" / (visual.get("mesh") + ".obj"), force="mesh", process=False
                )
                val = COLORS[visual.get("material")]
                meshes.append(trimesh.Trimesh(m.vertices, m.faces, process=False))
                colors.append(np.tile([val, val, val, 0.37], (len(m.vertices), 1)))
            m, c = simplify(
                trimesh.util.concatenate(meshes), np.concatenate(colors), 350 if i < 9 else 184
            )
        else:
            f = ycb / ("Ycb" + name) / "textured_simple_reoriented.obj"
            m = trimesh.load(f, force="mesh", process=False)
            rgb = m.visual.to_color().vertex_colors[:, :3] / 255.0
            c = np.column_stack((rgb**2.0, np.full(len(rgb), 0.53)))
            if name == "TomatoSoupCan":
                m.apply_translation(-m.bounds.mean(0))
            else:
                transform, _ = trimesh.bounds.oriented_bounds(m)
                m.apply_transform(transform)
                m.apply_transform(
                    np.array([[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
                )
            dims.append(m.extents)
            m, c = simplify(m, c, 730)
        print(name, len(m.faces), m.extents, flush=True)
        for key, a in [
            ("pos", m.vertices),
            ("normal", m.vertex_normals),
            ("color", c),
            ("face", m.faces),
        ]:
            result[name + "_" + key] = np.asarray(a, np.int32 if key == "face" else np.float32)
    np.savez_compressed(out / "panda.npz", **result)
    print(dims)


if __name__ == "__main__":
    main()
