"""Author the original workbench and laboratory surface atlas. Run only at asset build time."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

N = 1024
Y, X = np.mgrid[:N, :N].astype(np.float32)


def noise(rng, sy, sx):
    a = gaussian_filter(rng.standard_normal(X.shape, dtype=np.float32), (sy, sx), mode="wrap")
    return a / a.std()


def panel(base, variation):
    return Image.fromarray(
        np.clip(np.asarray(base) + variation[:, :, None], 0, 255).astype("uint8")
    )


def fastener(draw, x, y, r):
    for radius, color, dy in [(r + 2, "#323337", 1), (r, "#d9dee1", 0), (r - 1, "#89909b", 0)]:
        draw.ellipse((x - radius, y - radius + dy, x + radius, y + radius + dy), color)
    draw.regular_polygon((x, y, r * 0.57), 6, fill="#242932")


def profile(d, left, right):
    d.rectangle((left, 0, right, 1023), "#555356")
    for i, color in enumerate(
        (
            "#252627",
            "#e6e7e3",
            "#a1a4a5",
            "#8c9296",
            "#a3a9af",
            "#b7bdbf",
            "#d0d5d7",
            "#46474c",
            "#151719",
            "#373c42",
            "#20252a",
            "#16191b",
            "#b7b5ad",
            "#d5d7d9",
            "#b3b4b6",
            "#a4a7ac",
            "#e1e8ed",
            "#a5a9ad",
            "#393942",
        )
    ):
        d.line((left + i, 0, left + i, 1023), color)
    for j in range(42, N, 94):
        fastener(d, left + 9, j, 4)


def bench(rng):
    # Quarter-sawn wood with a correlated warp of the fibre direction.
    warp = 3 * noise(rng, 22, 56) + 2 * np.sin(0.021 * X + 0.048 * Y)
    grain = Y + warp
    bands = noise(rng, 1, 45) * 5 + noise(rng, 5, 110) * 4
    grain = bands + 2.8 * np.sin(grain * 1.9) + 1.9 * np.sin(grain * 3.87)
    grain += noise(rng, 0.28, 5) * 4 + noise(rng, 0.2, 0.2) * 3
    for k in range(12, 1024, 78):
        grain[k : k + 78] += rng.uniform(-9, 9)
        grain[k] -= 24
        grain[k + 1] += 6
    im = panel([175, 129, 87], grain)
    d = ImageDraw.Draw(im)
    for _ in (0, 1):
        profile(d, 104, 122)
        profile(d, 901, 919)
        im = im.transpose(Image.Transpose.ROTATE_90)
        d = ImageDraw.Draw(im)
    # Anodised aluminium rule with engraved graduations, recessed T-slots and dowels.
    d.rectangle((126, 866, 897, 897), "#393739")
    d.rectangle((127, 867, 896, 895), "#b6bbc0")
    d.line((127, 868, 896, 868), "#f3f4fa")
    for i in range(151):
        x = 136 + i * 5
        d.line((x, 869, x, 875 + 3 * (i % 5 == 0) + 3 * (i % 10 == 0)), "#3a3d3e")
        if i % 10 == 0:
            d.text((x - 5, 882), str(i // 2), fill="#20262a")
    for x in (150, 874):
        for y in range(156, 855, 88):
            fastener(d, x, y, 6)
    for x in (196, 828):
        for y in (164, 822):
            d.rounded_rectangle((x - 23, y - 23, x + 23, y + 23), 3, "#efece3")
            d.rectangle((x - 19, y - 19, x + 19, y + 19), "#171819")
            for j in range(4):
                for i in range(4):
                    if rng.random() > 0.45:
                        d.rectangle(
                            (x - 12 + i * 6, y - 12 + j * 6, x - 7 + i * 6, y - 7 + j * 6),
                            "#eeeae4",
                        )
    return im


def floor(rng):
    f = (
        noise(rng, 26, 26) * 4
        + noise(rng, 5, 5) * 3
        + noise(rng, 1, 1) * 2
        + noise(rng, 0.1, 0.1) * 6
    )
    im = panel([141, 143, 140], f)
    d = ImageDraw.Draw(im)
    for i in range(0, N, 128):
        for j in range(2):
            d.line((i, 0, i, N) if j else (0, i, N, i), "#575754", 2)
            d.line((i + 2, 0, i + 2, N) if j else (0, i + 2, N, i + 2), "#bebeb5")
    for x in (221, 803):
        d.line((x, 0, x, N), "#e6b443", 10)
        for y in range(0, N, 66):
            d.line(
                (x + (-17 if x < 512 else 17), y, x + (-17 if x < 512 else 17), y + 37),
                "#ede9de",
                4,
            )
    for x in (411, 613):
        for y in (416, 608):
            d.line((x, 512 + (y - 512) * 0.6, x, y, 512 + (x - 512) * 0.6, y), "#f8ca58", 10)
    return im


def wall(rng):
    im = panel([215, 214, 205], noise(rng, 3, 3) * 2)
    d = ImageDraw.Draw(im)
    d.rectangle((0, 739, 1023, 1023), "#698387")
    d.rectangle((0, 706, 1023, 724), "#3f6069")
    d.rectangle((0, 978, 1023, 1023), "#40494c")
    d.line((0, 977, 1023, 977), "#cad0cb", 3)
    for i in range(15, 1024, 124):
        d.line((i, 0, i, 976), "#666c69", 2)
        d.line((i + 2, 0, i + 2, 976), "#eff0e9")
        for j in (90, 687, 954):
            fastener(d, i + 9, j, 4)
    for x in (102, 690):
        d.rectangle((x - 6, 189, x + 236, 653), "#b8b7b0")
        d.rectangle((x, 180, x + 229, 639), "#414949")
        d.rectangle((x + 5, 191, x + 224, 625), "#788789")
        for j in range(2):
            for k in range(2):
                a = x + 9 + j * 108
                b = 199 + k * 211
                d.rectangle((a, b, a + 101, b + 199), "#c8dfe5")
                d.polygon([(a, b + 25), (a + 101, b), (a + 101, b + 102), (a, b + 158)], "#e2eef0")
                for y in range(b, b + 199, 13):
                    d.line((a, y, a + 101, y), "#a6bec4", 2)
        d.rectangle((x - 5, 635, x + 234, 644), "#e1e2db")
    d.rectangle((379, 127, 654, 1023), "#868887")
    d.rectangle((377, 119, 646, 1023), "#383f41")
    d.rectangle((384, 128, 640, 1023), "#adb6b5")
    d.rectangle((392, 142, 632, 1023), "#242c30")
    d.rectangle((396, 150, 628, 1019), "#526c74")
    d.rectangle((402, 884, 622, 1005), "#9ca4a3")
    d.rounded_rectangle((440, 224, 583, 511), 9, "#bac3c3", outline="#232b32", width=4)
    d.rectangle((450, 239, 573, 496), "#425058")
    for y in range(242, 496, 11):
        d.line((450, y, 573, y), "#859094", 2)
    d.rectangle((413, 581, 430, 676), "#252c31")
    d.rectangle((416, 600, 468, 613), "#c4c9c6")
    d.line((416, 600, 468, 600), "#f7f6e9", 3)
    d.rectangle((464, 54, 561, 97), "#1c8263")
    d.polygon(
        [(483, 76), (497, 64), (497, 72), (535, 72), (535, 80), (497, 80), (497, 88)], "#effaf1"
    )
    d.rectangle((665, 539, 683, 598), "#303536")
    d.rectangle((669, 546, 679, 552), "#72ef92")
    return im


def hardware():
    im = Image.new("RGB", (N, N), "#343b43")
    d = ImageDraw.Draw(im)
    for x in range(42, 1000, 55):
        d.rectangle((x, 95, x + 22, 880), "#1e242a")
        d.line((x + 22, 96, x + 22, 880), "#858c93", 5)
    d.rounded_rectangle((244, 119, 780, 900), 36, "#c7cdd1", outline="#141c24", width=15)
    d.rectangle((260, 133, 766, 225), "#297aa4")
    d.rectangle((259, 700, 768, 884), "#a3a9ad")
    for x in (84, 940, 297, 727):
        for y in (242, 762):
            fastener(d, x, y, 36)
    for i in range(4):
        d.rectangle((365 + i * 82, 758, 405 + i * 82, 819), "#353c42")
    for x in (380, 644):
        fastener(d, x, 463, 55)
    d.rounded_rectangle((463, 396, 561, 528), 20, "#33383e")
    d.ellipse((479, 427, 545, 491), "#75f9d1")
    return im


def crate():
    im = Image.new("RGB", (N, N), "#cd8234")
    d = ImageDraw.Draw(im)
    for x in range(28, 950, 158):
        d.rounded_rectangle((x, 196, x + 150, 893), 19, "#9e5223", outline="#f8b54a", width=7)
        d.rounded_rectangle((x + 10, 212, x + 141, 889), 12, "#d98a33")
    for y in (24, 117, 915, 973):
        d.line((0, y, N, y), "#974e23", 23)
        d.line((0, y + 14, N, y + 14), "#ffbd53", 13)
    d.rounded_rectangle((295, 160, 729, 298), 48, "#4f3226", outline="#ffb351", width=13)
    d.rounded_rectangle((307, 186, 717, 289), 40, "#2f2726")
    d.rectangle((588, 510, 912, 782), "#e9e6db")
    for j in range(33):
        x = 612 + 8 * j
        d.line((x, 569, x, 683), "#23272a", 1 + (j * 37) % 6)
    d.line((613, 715, 764, 715), "#444542", 12)
    return im


def main():
    rng = np.random.default_rng(5161)
    assets = {}
    for key, im in [
        ("bench", bench(rng)),
        ("floor", floor(rng)),
        ("wall", wall(rng)),
        ("bridge", hardware()),
        ("crate", crate()),
    ]:
        light = np.ones_like(X)
        if key == "wall":
            light -= 0.35 * np.exp(-(1024 - Y) / 56) + 0.35 * np.exp(-Y / 59)
            light += 0.14 * np.cos(X * 0.012)
        if key == "floor":
            light -= 0.41 * np.exp(-np.abs(np.abs(X - 512) - 358) / 24) + 0.36 * np.exp(
                -np.abs(np.abs(Y - 512) - 475) / 24
            )
        if key == "bench":
            light -= 0.2 * np.exp(-np.abs(np.maximum(abs(X - 512), abs(Y - 512)) - 399) / 13)
        a = np.asarray(im) * light[:, :, None] + rng.normal(0, 2.1, (*X.shape, 1))
        assets[key] = np.clip(a, 0, 255).astype("uint8")
    out = Path(__file__).resolve().parents[1] / "src/mjwarp_ascend/tasks/studio.npz"
    np.savez_compressed(out, **assets)


if __name__ == "__main__":
    main()
