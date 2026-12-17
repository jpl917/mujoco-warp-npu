"""Build the original twin-camera workcell with Blender 3.5 Cycles, without dynamic bodies."""

import math
import random
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

args = sys.argv[sys.argv.index("--") + 1 :]
out = Path(args[0]).resolve()
out.mkdir(exist_ok=True, parents=True)
n = int(args[1]) if len(args) > 1 else 640
random.seed(72)
bpy.ops.wm.read_factory_settings(use_empty=True)
s = bpy.context.scene
s.render.engine = "CYCLES"
s.cycles.samples = 32
s.view_settings.exposure = -0.57
s.cycles.use_denoising = True
s.cycles.max_bounces = 4
s.render.resolution_percentage = 100
s.render.resolution_x = s.render.resolution_y = n
s.render.image_settings.file_format = "PNG"
s.render.image_settings.color_mode = "RGB"
s.view_settings.view_transform = "Filmic"
s.view_settings.look = "Medium High Contrast"
s.world = bpy.data.worlds.new("Skylight")
s.world.color = (0.35, 0.39, 0.45)


def mat(name, rgb, metal=0, rough=0.4):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes.get("Principled BSDF")
    b.inputs["Base Color"].default_value = (*rgb, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    return m


def surface(m, lo, hi, scale, stretch):
    tree = m.node_tree

    def node(kind):
        return tree.nodes.new("ShaderNode" + kind)

    coord = node("TexCoord")
    trans = node("VectorMath")
    trans.operation = "MULTIPLY"
    trans.inputs[1].default_value = stretch
    tex = node("TexNoise")
    tex.inputs["Scale"].default_value = scale
    tex.inputs["Detail"].default_value = 8
    tex.inputs["Roughness"].default_value = 0.62
    ramp = node("ValToRGB")
    a, b = ramp.color_ramp.elements
    a.position = 0.25
    b.position = 0.78
    a.color = (*lo, 1)
    b.color = (*hi, 1)
    bump = node("Bump")
    bump.inputs["Strength"].default_value = 0.34
    bump.inputs["Distance"].default_value = 0.00034
    shader = tree.nodes["Principled BSDF"]
    link = tree.links.new
    link(coord.outputs["Generated"], trans.inputs[0])
    link(trans.outputs[0], tex.inputs[0])
    link(tex.outputs[0], ramp.inputs[0])
    link(ramp.outputs[0], shader.inputs["Base Color"])
    link(tex.outputs[0], bump.inputs["Height"])
    link(bump.outputs[0], shader.inputs["Normal"])


def finish(m, r):
    o = bpy.context.object
    o.data.materials.append(m)
    if r:
        mod = o.modifiers.new("Tool radius", "BEVEL")
        mod.width = r
        mod.segments = 3
        mod.harden_normals = True
        o.modifiers.new("Machined normals", "WEIGHTED_NORMAL")
    return o


def box(p, size, m, r=0.001):
    bpy.ops.mesh.primitive_cube_add(size=1, location=p)
    o = bpy.context.object
    for v in o.data.vertices:
        v.co = Vector([a * b for a, b in zip(v.co, size, strict=True)])
    return finish(m, r)


def drum(p, r, h, m, sides=32, rot=(0, 0, 0)):
    bpy.ops.mesh.primitive_cylinder_add(vertices=sides, radius=r, depth=h, location=p, rotation=rot)
    return finish(m, min(h * 0.12, r * 0.1, 0.0008))


def light(p, w, h, power, tint, target=(0, 0, 0)):
    bpy.ops.object.light_add(type="AREA", location=p)
    o = bpy.context.object
    o.rotation_euler = (Vector(target) - o.location).to_track_quat("-Z", "Y").to_euler()
    o.data.shape = "RECTANGLE"
    o.data.size = w
    o.data.size_y = h
    o.data.energy = power
    o.data.color = tint


steel = mat("Brushed aluminum", (0.51, 0.54, 0.57), 0.88, 0.27)
black = mat("Graphite", (0.019, 0.024, 0.03), 0.29, 0.37)
rubber = mat("Rubber", (0.006, 0.008, 0.012), 0, 0.71)
blue = mat("Ultramarine", (0.014, 0.092, 0.21), 0.14, 0.29)
teal = mat("Teal powder coat", (0.032, 0.165, 0.149), 0.15, 0.34)
cream = mat("Ceramic", (0.79, 0.77, 0.67))
orange = mat("Safety orange", (0.92, 0.20, 0.021))
red = mat("Red", (0.53, 0.017, 0.008))
gold = mat("Brass", (0.58, 0.32, 0.09), 0.89, 0.26)
wood = mat("Beech", (1, 1, 1), 0, 0.43)
surface(wood, (0.19, 0.073, 0.026), (0.73, 0.47, 0.24), 5, (1.8, 70, 6))
pad = mat("Anti-static rubber", (0.11, 0.14, 0.18), 0, 0.61)
surface(pad, (0.05, 0.086, 0.095), (0.139, 0.20, 0.205), 243, (1, 1, 1))
box((0, 0, -0.033), (2, 2, 0.060), wood, 0.004)
box((0, 0, -0.0015), (0.593, 0.554, 0.003), pad, 0.003)
for x in (-0.322, 0.322):
    box((x, 0, 0.005), (0.033, 0.93, 0.016), steel)
    for a in (-0.009, 0.009):
        box((x + a, 0, 0.013), (0.005, 0.93, 0.001), black, 0.0002)
    for i in range(-5, 6):
        drum((x, 0.079 * i, 0.014), 0.0057, 0.003, steel)
        drum((x, 0.079 * i, 0.0155), 0.0029, 0.0004, rubber, 6)
for y in (-0.279, 0.28):
    box((0, y, 0.0002), (0.57, 0.005, 0.001), steel)
for x in (-0.267, 0.267):
    for y in (-0.247, 0.247):
        drum((x, y, 0.0004), 0.009, 0.001, black)
        drum((x, y, 0.001), 0.0067, 0.0012, steel)
        drum((x, y, 0.0017), 0.003, 0.0002, black, 6)
# Metrology rule and engraved tick marks.
box((0, -0.312, 0.0001), (0.50, 0.029, 0.005), steel)
for j in range(101):
    h = 0.014 if j % 10 == 0 else 0.009 if j % 5 == 0 else 0.005
    box((-0.245 + j * 0.0049, -0.299 - h / 2, 0.00267), (0.00055, h, 0.00012), black, 0)


# Bins with a low front lip, parts and adhesive label.
def bin_at(x, y, angle, paint):
    def pos(a, b, z):
        return (
            x + a * math.cos(angle) - b * math.sin(angle),
            y + a * math.sin(angle) + b * math.cos(angle),
            z,
        )

    def piece(a, b, z, dims, m):
        box(pos(a, b, z), dims, m, 0.0018).rotation_euler.z = angle

    piece(0, 0, 0, (0.154, 0.123, 0.006), paint)
    for sign in (-1, 1):
        piece(sign * 0.075, 0, 0.034, (0.005, 0.123, 0.072), paint)
    piece(0, 0.059, 0.034, (0.149, 0.005, 0.072), paint)
    piece(0, -0.059, 0.016, (0.151, 0.006, 0.035), paint)
    piece(0, -0.0625, 0.016, (0.079, 0.001, 0.019), cream)
    for i in range(22):
        piece(
            -0.031 + 0.002 * i,
            -0.0632,
            0.016,
            (random.uniform(0.0004, 0.0017), 0.00035, 0.012),
            black,
        )
    for i in range(14):
        a = random.uniform(-0.058, 0.058)
        b = random.uniform(-0.04, 0.04)
        z = 0.008 + 0.007 * (i // 6)
        drum(pos(a, b, z), 0.009, 0.01, steel if i % 2 else gold, 6)
        drum(pos(a, b, z + 0.0051), 0.004, 0.0004, black)


for i, m in enumerate((blue, teal, blue, black)):
    bin_at(-0.298 + i * 0.18, 0.409, 0, m)
for y in (-0.24, 0.20):
    bin_at(-0.431, y, math.pi / 2, blue)
# Mushroom emergency stop, sockets and tool rack.
box((0.401, 0.292, 0.036), (0.105, 0.112, 0.078), orange, 0.008)
drum((0.401, 0.292, 0.085), 0.036, 0.023, black)
drum((0.401, 0.292, 0.103), 0.024, 0.028, red)
drum((0.401, 0.292, 0.121), 0.042, 0.021, red)
for i in range(7):
    x = 0.396
    y = -0.21 + 0.052 * i
    r = 0.012 + i * 0.001
    drum((x, y, 0.017), r, 0.04, steel)
    drum((x, y, 0.0372), r * 0.72, 0.0006, black, 6)
    drum((x, y, 0.015), r + 0.00025, 0.009, black)
for i in range(3):
    x = -0.382 - 0.036 * i
    drum((x, -0.044, 0.014), 0.015, 0.106, black, 32, (math.pi / 2, 0, 0))
    drum((x, 0.055, 0.014), 0.004, 0.11, steel, 24, (math.pi / 2, 0, 0))
    drum((x, -0.081, 0.014), 0.0154, 0.012, (blue, red, orange)[i], 32, (math.pi / 2, 0, 0))
# Backstop and workbench uprights remain well beyond the workspace.
for i in range(8):
    box((0, 0.605, 0.036 + i * 0.081), (1.65, 0.03, 0.078), black, 0.003)
    box((0, 0.585, 0.006 + i * 0.081), (1.65, 0.014, 0.007), steel)
for x in (-0.561, 0.561):
    box((x, 0.54, 0.36), (0.045, 0.045, 0.72), steel)
    box((x, 0.517, 0.36), (0.011, 0.002, 0.72), black)
for i in range(7):
    box((-0.685, 0, 0.022 + i * 0.066), (0.035, 1.5, 0.064), black, 0.002)
    box((-0.665, 0, 0.046 + i * 0.066), (0.014, 1.5, 0.005), steel)
for i in range(9):
    y = -0.40 + i * 0.104
    box((-0.587, y, 0.054), (0.105, 0.098, 0.112), teal if i % 3 == 0 else blue, 0.004)
    box((-0.532, y, 0.065), (0.006, 0.073, 0.031), cream, 0.001)
    box((-0.527, y, 0.091), (0.013, 0.045, 0.008), steel, 0.001)
    for j in range(12):
        box(
            (-0.528, y - 0.024 + 0.0028 * j, 0.065),
            (0.002, 0.0009 + (j % 3) * 0.0005, 0.017),
            black,
            0,
        )
light((-0.64, -0.2, 0.92), 0.31, 0.52, 25, (1, 0.86, 0.72))
light((0.68, 0.12, 0.87), 0.63, 0.29, 13, (0.76, 0.87, 1))
light((0.1, 0.65, 0.79), 0.92, 0.08, 16, (1, 0.94, 0.83))
bpy.ops.object.camera_add()
camera = bpy.context.object
s.camera = camera
bpy.context.view_layer.update()
deps = bpy.context.evaluated_depsgraph_get()
verts = []
faces = []
for obj in list(s.objects):
    if obj.type != "MESH":
        continue
    mesh = obj.evaluated_get(deps).data
    base = len(verts)
    verts.extend(obj.matrix_world @ v.co for v in mesh.vertices)
    faces.extend(tuple(base + i for i in p.vertices) for p in mesh.polygons)
tree = BVHTree.FromPolygons(verts, faces)
for name, eye, forward, fov in [
    ("main", (0, -0.61, 0.65), (0, 1, -1), 48),
    ("side", (0.54, 0, 0.44), (-1.4, 0, -1), 52),
]:
    camera.location = eye
    camera.rotation_euler = Vector(forward).to_track_quat("-Z", "Y").to_euler()
    camera.data.angle = math.radians(fov)
    s.render.filepath = str(out / (name + ".png"))
    bpy.ops.render.render(write_still=True)
    R = camera.rotation_euler.to_matrix()
    step = 2 * math.tan(math.radians(fov / 2)) / n
    z = np.empty((n, n), np.float32)
    for i in range(n):
        for j in range(n):
            ray = R @ Vector(((j + 0.5 - n / 2) * step, (n / 2 - i - 0.5) * step, -1))
            distance = tree.ray_cast(Vector(eye), ray.normalized())[3]
            z[i, j] = distance / ray.length if distance else 10
    np.save(out / (name + ".npy"), z)
    print("BAKED", name, z.min(), z.max(), flush=True)
