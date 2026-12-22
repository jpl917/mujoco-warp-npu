"""Encode matched Cycles RGB and axial depth. Requires OpenCV built with OpenEXR."""

import argparse
import subprocess
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

CAMERAS = ("main", "wrist")
LIMITS = ((0.70, 1.50), (0.06, 0.48))


def encode(args):
    root = args.frames
    target = args.output
    target.mkdir(parents=True, exist_ok=True)
    fps = round(1 / float(np.load(root / "main-0001.npz")["time_s"]))
    count = len(list(root.glob("main-*.npz")))
    w, h = Image.open(root / "main-0000.png").size
    W, H = w * 2 + 36, h * 2 + 164
    scale = min(1.0, w / 768)
    font = ImageFont.truetype(args.font, max(1, round(28 * scale)))
    sub = ImageFont.truetype(args.font, max(1, round(21 * scale)))
    ink = "#EFF5FA"
    green = "#79E6C6"
    proxy = target / "panda-hq-rgbd.mp4"
    raw = target / "panda-hq-sensors.zip"
    cmd = [
        args.ffmpeg,
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{H}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-vf",
        "scale=out_color_matrix=bt709,format=yuv420p",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-threads",
        "6",
        "-crf",
        "15",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-movflags",
        "+faststart",
        str(proxy),
    ]

    def colormap(depth, low, high):
        i = np.clip((high - depth) * (255 / (high - low)), 0, 255).astype(np.uint8)
        return Image.fromarray(cv2.applyColorMap(i, cv2.COLORMAP_INFERNO)[:, :, ::-1])

    with (
        ZipFile(raw, "x", compression=ZIP_STORED) as archive,
        subprocess.Popen(cmd, stdin=subprocess.PIPE) as pipe,
    ):
        archive.writestr(
            "README.txt",
            f"Blender Cycles, {fps} Hz. Main and wrist cameras. RGB PNG, axial depth 16-bit PNG in units of 0.0001 metres, no palette or range clipping. NPZ stores time_s, K at integer pixel centers and right/up/back camera_to_world in metres.\n",
        )
        for slow in (False, True):
            for i in range(count):
                bg = Image.new("RGB", (W, H), "#0C151F")
                pen = ImageDraw.Draw(bg)
                for j, name in enumerate(CAMERAS):
                    low, high = LIMITS[j]
                    key = f"{name}-{i:04d}"
                    rgb = Image.open(root / (key + ".png")).convert("RGB")
                    depth = cv2.imread(str(root / (key + ".exr")), cv2.IMREAD_UNCHANGED)[..., 0]
                    with np.load(root / (key + ".npz")) as meta:
                        if abs(float(meta["time_s"]) - i / fps) > 1e-5:
                            raise ValueError("RGB-D timeline mismatch")
                    if (
                        not np.isfinite(depth).all()
                        or depth.min() <= 0
                        or depth.max() > 6.5535
                        or depth.shape != (h, w)
                        or rgb.size != (w, h)
                    ):
                        raise ValueError(f"Bad sensor data at {key}")
                    if not slow:
                        for suffix in (".npz", ".png"):
                            archive.write(root / (key + suffix), key + suffix)
                        ok, buf = cv2.imencode(".png", np.rint(depth * 10000).astype(np.uint16))
                        if not ok:
                            raise ValueError("depth encoding failed")
                        archive.writestr(key + "-depth.png", buf.tobytes())
                    x = 12 + j * (w + 12)
                    bg.paste(rgb, (x, 60))
                    bg.paste(colormap(depth, low, high), (x, h + 116))
                    pen.text(
                        (x + 6, 29),
                        "主相机   /   RGB" if j == 0 else "腕部相机   /   RGB",
                        fill=ink,
                        font=font,
                        anchor="lm",
                    )
                    pen.text(
                        (x + w - 6, 29),
                        (
                            "FRANKA   PANDA      /      YCB"
                            if j == 0
                            else f"{'0.5×' if slow else '1.0×'}       {i / fps:.2f} s"
                        ),
                        fill=green,
                        font=sub,
                        anchor="rm",
                    )
                    pen.text(
                        (x + 6, h + 87),
                        "主相机   /   深度" if j == 0 else "腕部相机   /   深度",
                        fill=ink,
                        font=font,
                        anchor="lm",
                    )
                    pen.text(
                        (x + w - round(390 * scale), h + 87),
                        f"近   {low:.2f} m",
                        fill=ink,
                        font=sub,
                        anchor="rm",
                    )
                    grad = colormap(np.linspace(low, high, 245)[None, :], low, high)
                    bg.paste(
                        grad.resize((max(1, round(245 * scale)), 14)),
                        (x + w - round(374 * scale), h + 80),
                    )
                    pen.text(
                        (x + w - 6, h + 87),
                        f"{high:.2f} m   远",
                        fill=ink,
                        font=sub,
                        anchor="rm",
                    )
                pen.text(
                    (18, H - 24),
                    "昇腾仿真    /    Cycles 离线渲染",
                    fill=ink,
                    font=sub,
                    anchor="lm",
                )
                pen.text(
                    (W - 18, H - 24),
                    f"{w} × {h}     /     {fps} Hz",
                    fill=ink,
                    font=sub,
                    anchor="rm",
                )
                pen.line((W // 3, H - 24, 2 * W // 3, H - 24), fill="#344353", width=5)
                pen.line(
                    (W // 3, H - 24, W // 3 + int((W // 3) * (i + 1) / count), H - 24),
                    fill=green,
                    width=5,
                )
                if not slow and i == round(fps * 2.44):
                    bg.save(target / "panda-hq-preview.jpg", quality=96)
                b = bg.tobytes()
                for _ in range((2 if slow else 1) + (fps if slow and i == count - 1 else 0)):
                    pipe.stdin.write(b)
        pipe.stdin.close()
        if pipe.wait():
            raise RuntimeError("ffmpeg failed")
    subprocess.run(
        [args.ffmpeg, "-v", "error", "-xerror", "-i", str(proxy), "-f", "null", "-"],
        check=True,
    )
    print(proxy, proxy.stat().st_size, raw.stat().st_size)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("frames", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--font", required=True, help="CJK TrueType font")
    p.add_argument("--ffmpeg", default="ffmpeg")
    encode(p.parse_args())
