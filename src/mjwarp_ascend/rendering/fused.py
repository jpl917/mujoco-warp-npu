"""One pixel tile per Triton-Ascend program, with an in-register depth buffer.

Only imported when a caller explicitly selects the fused Ascend path.
Input records contain camera-to-geometry transforms with ray origin at the eye.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _slab(o, d, s):
    parallel = tl.abs(d) < 1.0e-8
    inv = 1.0 / tl.where(parallel, 1.0, d)
    a = (-s - o) * inv
    b = (s - o) * inv
    lo = tl.where(parallel, -1.0e20, tl.minimum(a, b))
    hi = tl.where(parallel, tl.where(tl.abs(o) > s, -1.0e20, 1.0e20), tl.maximum(a, b))
    return lo, hi


@triton.jit
def _draw(Records, Rays, Rgb, Depth, Id, pixels, views, count, near, tiles, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    image = pid // tiles
    pixel = (pid % tiles) * BLOCK + tl.arange(0, BLOCK)
    mask = pixel < pixels
    uv = Rays + (image % views) * 2 * pixels
    u = tl.load(uv + pixel, mask, 0.0)
    v = tl.load(uv + pixels + pixel, mask, 0.0)
    depth = tl.full((BLOCK,), 1.0e20, tl.float32)
    selected = tl.full((BLOCK,), -1, tl.int32)
    red = tl.full((BLOCK,), 0.0, tl.float32)
    green = tl.full((BLOCK,), 0.0, tl.float32)
    blue = tl.full((BLOCK,), 0.0, tl.float32)
    for g in range(count):
        row = Records + (image * count + g) * 20
        ax = tl.load(row + 2)
        ay = tl.load(row + 5)
        az = tl.load(row + 8)
        dx = u * tl.load(row) + v * tl.load(row + 1) - ax
        dy = u * tl.load(row + 3) + v * tl.load(row + 4) - ay
        dz = u * tl.load(row + 6) + v * tl.load(row + 7) - az
        ox = tl.load(row + 9)
        oy = tl.load(row + 10)
        oz = tl.load(row + 11)
        sx = tl.load(row + 12)
        sy = tl.load(row + 13)
        sz = tl.load(row + 14)
        kind = tl.load(row + 18)
        if kind == 0.0:
            z = -oz / tl.minimum(dz, -1.0e-8)
            inside = ((sx <= 0.0) | (tl.abs(ox + z * dx) <= sx)) & (
                (sy <= 0.0) | (tl.abs(oy + z * dy) <= sy)
            )
            t = tl.where(inside & (dz < -1.0e-8), z, 1.0e20)
            light = tl.full((BLOCK,), 1.0, tl.float32) * az
        elif kind == 2.0:
            a = dx * dx + dy * dy + dz * dz
            b = dx * ox + dy * oy + dz * oz
            c = ox * ox + oy * oy + oz * oz - sx * sx
            det = b * b - a * c
            r = tl.sqrt(tl.maximum(det, 0.0))
            root = (-b - r) / a
            t = tl.where(det >= 0.0, tl.where(root >= near, root, (-b + r) / a), 1.0e20)
            light = ((ox + t * dx) * ax + (oy + t * dy) * ay + (oz + t * dz) * az) / sx
        else:
            x0, x1 = _slab(ox, dx, sx)
            y0, y1 = _slab(oy, dy, sy)
            z0, z1 = _slab(oz, dz, sz)
            enter = tl.maximum(tl.maximum(x0, y0), z0)
            leave = tl.minimum(tl.minimum(x1, y1), z1)
            t = tl.where(enter <= leave, tl.where(enter >= near, enter, leave), 1.0e20)
            xside = tl.where(ox + t * dx > 0.0, ax, -ax)
            yside = tl.where(oy + t * dy > 0.0, ay, -ay)
            zside = tl.where(oz + t * dz > 0.0, az, -az)
            light = tl.where(
                (t == x0) | (t == x1), xside, tl.where((t == y0) | (t == y1), yside, zside)
            )
        take = (t >= near) & (t <= depth) & (t < 1.0e20)
        depth = tl.where(take, t, depth)
        selected = tl.where(take, tl.load(row + 19).to(tl.int32), selected)
        shade = 0.2 + 0.8 * tl.maximum(0.0, tl.minimum(light, 1.0))
        red = tl.where(take, shade * tl.load(row + 15), red)
        green = tl.where(take, shade * tl.load(row + 16), green)
        blue = tl.where(take, shade * tl.load(row + 17), blue)
    out = image * pixels + pixel
    color = Rgb + image * 3 * pixels + pixel
    tl.store(Depth + out, tl.where(selected >= 0, depth, 0.0), mask)
    tl.store(Id + out, selected, mask)
    tl.store(color, tl.minimum(tl.maximum(255.0 * red + 0.5, 0.0), 255.0).to(tl.uint8), mask)
    tl.store(
        color + pixels, tl.minimum(tl.maximum(255.0 * green + 0.5, 0.0), 255.0).to(tl.uint8), mask
    )
    tl.store(
        color + 2 * pixels,
        tl.minimum(tl.maximum(255.0 * blue + 0.5, 0.0), 255.0).to(tl.uint8),
        mask,
    )


def draw(records, rays, near):
    """Raster buffers in channel-first order for direct policy consumption."""
    worlds, views, count, _ = records.shape
    h, w = rays.shape[-2:]
    n = h * w
    if worlds * views * max(3 * n, count * 20) >= 2**31:
        raise ValueError("split this camera batch to keep fused offsets within int32")
    block = 512
    tiles = triton.cdiv(n, block)
    shape = (worlds, views, h, w)
    rgb = torch.empty((worlds, views, 3, h, w), device=records.device, dtype=torch.uint8)
    depth = torch.empty(shape, device=records.device, dtype=torch.float32)
    ids = torch.empty(shape, device=records.device, dtype=torch.int32)
    with torch.npu.device(records.device):
        _draw[(worlds * views * tiles,)](
            records, rays, rgb, depth, ids, n, views, count, near, tiles, block
        )
    return rgb, depth, ids
