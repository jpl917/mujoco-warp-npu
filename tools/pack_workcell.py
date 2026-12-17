"""Pack Blender camera plates and axial depth into a shared fixed-view asset."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    out = Path(__file__).resolve().parents[1] / "src/mjwarp_ascend/tasks/workcell.npz"
    out.parent.mkdir(exist_ok=True, parents=True)
    assets = {}
    for name in ("main", "side"):
        with Image.open(args.folder / (name + ".png")) as im:
            rgb = np.asarray(im.convert("RGB"))
        z = np.load(args.folder / (name + ".npy"), allow_pickle=False)
        if (
            z.shape != (640, 640)
            or rgb.shape != (640, 640, 3)
            or not np.isfinite(z).all()
            or z.min() <= 0
        ):
            raise ValueError(f"invalid {name} bake")
        assets[name + "_rgb"] = rgb
        assets[name + "_z"] = z.astype("float32")
    np.savez_compressed(out, **assets)
    print(out, out.stat().st_size)


if __name__ == "__main__":
    main()
