"""Blender 3.5 background baker for the single, empty SpatialRT room probe."""

import math
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

bpy.ops.wm.read_factory_settings(use_empty=True)
s = bpy.context.scene
s.render.engine = "CYCLES"
s.cycles.samples = 9
s.cycles.use_denoising = True
s.render.resolution_percentage = 100
n = 128
s.render.resolution_x = s.render.resolution_y = n
s.world = bpy.data.worlds.new("Room")
s.view_settings.view_transform = "Filmic"
s.view_settings.look = "Medium High Contrast"
s.view_settings.exposure = -0.45
out = Path(__file__).resolve().parents[1] / "src/mjwarp_ascend/tasks"
out.mkdir(exist_ok=True, parents=True)


def material(name, color):
    m = bpy.data.materials.new(name)
    m.diffuse_color = (*color, 1)
    return m


wall = material("Paint", (0.75, 0.75, 0.72))
steel = material("Steel", (0.25, 0.28, 0.30))
black = material("Rubber", (0.026, 0.029, 0.033))
teal = material("Teal", (0.03, 0.19, 0.21))
blue = material("Blue", (0.014, 0.065, 0.16))
white = material("White", (0.86, 0.85, 0.81))
wood = material("Oak", (0.49, 0.31, 0.15))


def box(p, size, m):
    bpy.ops.mesh.primitive_cube_add(size=1, location=p)
    o = bpy.context.object
    o.dimensions = size
    o.data.materials.append(m)


for sign in (-1, 1):
    box((0.48, sign * 2.6, 0.68), (6, 0.08, 3.1), wall)
    box((0.48 + sign * 2.96, 0, 0.68), (0.08, 5.3, 3.1), wall)
    box((0.48, sign * 2.54, -0.33), (6, 0.12, 1), teal)
box((0.48, 0, -0.84), (6, 5.3, 0.08), steel)
box((0.48, 0, 2.18), (6, 5.3, 0.08), wall)
for y in (-2.12, 2.12):
    for x in (-1.4, -0.68, 0.04, 0.76, 1.48, 2.20):
        box((x, y, -0.29), (0.70, 0.64, 1), white)
        for z in (-0.64, -0.38, -0.12, 0.12):
            box((x, y * 0.844, z), (0.67, 0.04, 0.217), steel)
            box((x, y * 0.83, z + 0.055), (0.42, 0.05, 0.037), black)
        box((x, y, 0.22), (0.72, 0.76, 0.05), wood)
        for z in (0.27, 0.74, 1.21):
            box((x, y, z), (0.72, 0.58, 0.04), black)
            for i in range(3):
                box((x + 0.22 * (i - 1), y, z + 0.13), (0.20, 0.45, 0.22), teal if i % 2 else blue)
                box((x + 0.22 * (i - 1), y * 0.89, z + 0.13), (0.11, 0.025, 0.056), white)
for x in (-2.30, 3.25):
    for y in (-1.0, 0.0, 1.0):
        box((x, y, 0.9), (0.1, 0.98, 1.7), steel)
        for i in range(10):
            box((x * 0.967, y, 0.2 + 0.16 * i), (0.07, 0.89, 0.13), white)
for x in (-1.0, 1.8):
    bpy.ops.object.light_add(type="AREA", location=(x, 0, 2))
    lamp = bpy.context.object.data
    lamp.energy = 210
    lamp.shape = "RECTANGLE"
    lamp.size = 0.6
    lamp.size_y = 3.3
bpy.ops.object.camera_add(location=(0.48, 0, 0.65))
s.camera = cam = bpy.context.object
cam.data.angle = math.pi / 2
bpy.context.view_layer.update()
v = []
f = []
for o in s.objects:
    if o.type == "MESH":
        f.extend(tuple(len(v) + i for i in face.vertices) for face in o.data.polygons)
        v.extend(o.matrix_world @ vert.co for vert in o.data.vertices)
tree = BVHTree.FromPolygons(v, f)
rgb = []
z = []
# Reflected X basis: each pair is forward and image right in MuJoCo coordinates.
for forward, right in [
    ((-1, 0, 0), (0, 1, 0)),
    ((1, 0, 0), (0, -1, 0)),
    ((0, 1, 0), (1, 0, 0)),
    ((0, -1, 0), (-1, 0, 0)),
    ((0, 0, 1), (0, 1, 0)),
    ((0, 0, -1), (0, 1, 0)),
]:
    a = Vector(right)
    b = a.cross(Vector(forward))
    rot = Matrix((a, b, -Vector(forward))).transposed()
    cam.rotation_euler = rot.to_euler()
    path = out / f"lab-face-{len(rgb)}.png"
    s.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(str(path))
    image.colorspace_settings.name = "Non-Color"
    rgb.append(
        np.rint(np.asarray(image.pixels[:]).reshape(n, n, 4)[::-1, :, :3] * 255).astype(np.uint8)
    )
    depth = np.empty((n, n), np.float32)
    for i in range(n):
        for j in range(n):
            ray = rot @ Vector(((j + 0.5) * 2 / n - 1, 1 - (i + 0.5) * 2 / n, -1))
            depth[i, j] = 100 * tree.ray_cast(cam.location, ray.normalized())[3]
    z.append(depth)
np.savez_compressed(
    out / "lab.npz",
    rgb=np.stack(rgb),
    radial_cm=np.stack(z),
    origin=np.array([-0.48, 0, 0.65], np.float32) * 100,
)
