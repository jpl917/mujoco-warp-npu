"""Render synchronized Panda RGB-D offline in Blender 3.5 using full poses in SI units."""

import argparse
import math
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

TASKS = Path(__file__).resolve().parents[2] / "src/mjwarp_ascend/tasks"
ITEMS = ("FoamBrick", "GelatinBox", "TomatoSoupCan")


def material(name, c, rough=0.4, metal=0.0, image=None):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    tree = m.node_tree
    bs = tree.nodes["Principled BSDF"]
    bs.inputs["Base Color"].default_value = (*c, 1)
    bs.inputs["Roughness"].default_value = rough
    bs.inputs["Metallic"].default_value = metal
    if image:
        tex = tree.nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.load(str(image.resolve()))
        tree.links.new(tex.outputs["Color"], bs.inputs["Base Color"])
        if name == "bench":
            bump = tree.nodes.new("ShaderNodeBump")
            bump.inputs["Distance"].default_value = 0.0006
            bump.inputs["Strength"].default_value = 0.23
            tree.links.new(tex.outputs["Color"], bump.inputs["Height"])
            tree.links.new(bump.outputs["Normal"], bs.inputs["Normal"])
    return m


def surface(name, v, f, m, uv=None, normals=None):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(v.tolist(), [], f.tolist())
    mesh.update()
    if uv is not None:
        layer = mesh.uv_layers.new()
        layer.data.foreach_set("uv", uv[f.ravel()].ravel())
    mesh.materials.append(m)
    mesh.polygons.foreach_set("use_smooth", np.ones(len(f), bool))
    if normals is not None:
        mesh.use_auto_smooth = True
        mesh.normals_split_custom_set_from_vertices(normals.tolist())
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def build(root):
    materials = {
        "white": material("ceramic", (0.79, 0.81, 0.83), 0.265, 0.08),
        "off_white": material("shell", (0.64, 0.68, 0.69), 0.32, 0.05),
        "black": material("graphite", (0.025, 0.03, 0.038), 0.32, 0.2),
        "green": material("indicator", (0.06, 0.46, 0.28)),
        "light_blue": material("accent", (0.31, 0.68, 0.94)),
    }
    parts = {}
    with np.load(root / "meshes.npz", allow_pickle=False) as cache:
        for k in cache.files:
            if not k.endswith("/v"):
                continue
            prefix = k[:-2]
            name = prefix.split("/")[0]
            if name in ITEMS:
                m = material(
                    name,
                    (1, 1, 1),
                    0.32 if name == ITEMS[2] else 0.62,
                    image=root / (name + ".png"),
                )
                points = cache[k]
                if name == "TomatoSoupCan":
                    # Turn the scanned label toward the cameras around the can's symmetry axis.
                    points = points @ np.array(Matrix.Rotation(math.radians(221), 3, "Z")).T
                obj = surface(name, points, cache[name + "/f"], m, uv=cache[name + "/uv"])
            else:
                m = materials[prefix.split("/")[1]]
                obj = surface(
                    prefix,
                    cache[k],
                    cache[prefix + "/f"],
                    m,
                    normals=cache[prefix + "/n"],
                )
            parts.setdefault(name, []).append(obj)
    return parts


def box(pos, size, m, radius=0.002):
    bpy.ops.mesh.primitive_cube_add(size=1, location=pos)
    obj = bpy.context.object
    obj.dimensions = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    obj.data.materials.append(m)
    if radius:
        mod = obj.modifiers.new("Edge", "BEVEL")
        mod.width = radius
        mod.segments = 4
        obj.data.use_auto_smooth = True
        mod.harden_normals = True
    return obj


def studio(root):
    oak = material("bench", (1, 1, 1), 0.55, image=root / "bench.png")
    steel = material("aluminium", (0.29, 0.34, 0.39), 0.27, 0.68)
    navy = material("powdercoat", (0.035, 0.075, 0.12), 0.55)
    wall = material("plaster", (0.65, 0.68, 0.72), 0.78)
    blue = material("matte vinyl", (0.012, 0.128, 0.46), 0.42)
    box((0.48, 0, -0.031), (1.36, 1.36, 0.06), steel)
    v = np.array([[-0.2, -0.68, 0], [1.16, -0.68, 0], [1.16, 0.68, 0], [-0.2, 0.68, 0]])
    surface(
        "bench",
        v,
        np.array([[0, 1, 2], [0, 2, 3]]),
        oak,
        uv=np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32),
    )
    box((0.625, 0, 0.00006), (0.11, 0.54, 0.00012), blue, 0.00005)
    box((0, 0, -0.86), (8, 8, 0.1), navy)
    box((0, 1.65, 1), (6, 0.1, 4), wall)
    box((-1.55, 0, 1), (0.1, 6, 4), wall)
    for x in (-1.12, -0.44, 0.24, 0.92, 1.60):
        box((x, 1.34, -0.34), (0.677, 0.51, 0.93), navy)
        for z in (-0.64, -0.34, -0.04):
            box((x, 1.075, z), (0.65, 0.04, 0.278), steel)
            box((x, 1.048, z + 0.083), (0.38, 0.025, 0.018), navy)
        box((x, 1.33, 0.14), (0.68, 0.60, 0.04), wall)
    for pos, power, w, h, tint in [
        ((-0.38, -0.74, 1.38), 74.0, 0.46, 0.76, (1, 0.91, 0.82)),
        ((1.61, -0.18, 1.12), 14.0, 1.0, 0.62, (0.76, 0.88, 1.0)),
        ((0.36, 1.12, 1.57), 50.0, 1.2, 0.48, (0.90, 0.96, 1.0)),
    ]:
        bpy.ops.object.light_add(type="AREA", location=pos)
        o = bpy.context.object
        o.rotation_euler = (Vector((0.5, 0, 0.1)) - o.location).to_track_quat("-Z", "Y").to_euler()
        o.data.energy = power
        o.data.shape = "RECTANGLE"
        o.data.size = w
        o.data.size_y = h
        o.data.color = tint


def configure(a):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.render.engine = "CYCLES"
    if a.device != "CPU":
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = a.device
        prefs.refresh_devices()
        for gpu in prefs.devices:
            gpu.use = gpu.type == a.device
        if not any(g.use for g in prefs.devices):
            raise RuntimeError("No selected GPU available, try --device CPU")
        s.cycles.device = "GPU"
    s.cycles.samples = a.samples
    s.cycles.max_bounces = 3
    s.cycles.diffuse_bounces = 2
    s.cycles.glossy_bounces = 2
    s.cycles.use_denoising = True
    s.cycles.denoiser = "OPTIX" if a.device == "OPTIX" else "OPENIMAGEDENOISE"
    s.cycles.use_animated_seed = False
    s.render.use_persistent_data = True
    s.render.resolution_percentage = 100
    # Blender runs without the training package. Preserve legacy 4:3 width overrides.
    s.render.resolution_x = 384 if a.width is None else a.width
    s.render.resolution_y = 384 if a.width is None else a.width * 3 // 4
    s.world = bpy.data.worlds.new("Studio")
    s.world.color = (0.11, 0.13, 0.15)
    s.view_settings.exposure = -0.55
    s.view_settings.view_transform = "Filmic"
    s.view_settings.look = "Medium High Contrast"
    s.render.image_settings.file_format = "PNG"
    s.render.image_settings.color_mode = "RGB"
    s.render.image_settings.compression = 12
    s.view_layers[0].use_pass_z = True
    s.use_nodes = True
    tree = s.node_tree
    tree.nodes.clear()
    layer = tree.nodes.new("CompositorNodeRLayers")
    comp = tree.nodes.new("CompositorNodeComposite")
    tree.links.new(layer.outputs["Image"], comp.inputs["Image"])
    depth = tree.nodes.new("CompositorNodeOutputFile")
    depth.base_path = str(a.out.resolve())
    depth.format.file_format = "OPEN_EXR"
    depth.format.color_depth = "32"
    depth.format.color_mode = "RGB"
    tree.links.new(layer.outputs["Depth"], depth.inputs[0])
    return s, depth


def transform(body, q, parent):
    pos = tuple(map(float, body.get("pos", "0 0 0").split()))
    quat = tuple(map(float, body.get("quat", "1 0 0 0").split()))
    t = (
        parent
        @ Matrix.Translation(Vector(pos))
        @ Quaternion(quat).normalized().to_matrix().to_4x4()
    )
    joint = body.find("joint")
    if joint is not None:
        index = int(joint.get("name")[-1]) - 1
        if joint.get("type") == "slide":
            t = t @ Matrix.Translation((0, q[7 + index], 0))
        else:
            t = t @ Matrix.Rotation(q[index], 4, "Z")
    return t


def place(parts, base, q):
    def visit(body, parent):
        t = transform(body, q, parent)
        for obj in parts[body.get("name")]:
            obj.matrix_world = t
        for child in body.findall("body"):
            visit(child, t)

    visit(base, Matrix.Identity(4))
    for name, state in zip(ITEMS, q[9:].reshape(3, 7), strict=False):
        t = (
            Matrix.Translation(Vector(state[:3]))
            @ Quaternion(state[3:]).normalized().to_matrix().to_4x4()
        )
        parts[name][0].matrix_world = t
    return parts["hand"][0].matrix_world.copy()


def look(eye, at, right):
    z = (Vector(eye) - Vector(at)).normalized()
    y = z.cross(Vector(right)).normalized()
    x = y.cross(z)
    return Matrix.Translation(eye) @ Matrix((x, y, z)).transposed().to_4x4()


def render(a):
    with np.load(a.poses, allow_pickle=False) as data:
        frames = data["qpos"]
        dt = float(data["image_dt_s"] if "image_dt_s" in data else data["dt_s"])
    if frames.ndim != 2 or frames.shape[1] != 30 or not np.isfinite(frames).all() or dt <= 0:
        raise ValueError("Expected Panda qpos [T,30] and a positive time step")
    a.out.mkdir(exist_ok=True, parents=True)
    s, depth = configure(a)
    parts = build(a.assets)
    studio(a.assets)
    base = ET.parse(TASKS / "panda.xml").find(".//body[@name='link0']")
    bpy.ops.object.camera_add()
    s.camera = cam = bpy.context.object
    cam.data.clip_start = 0.005
    cam.data.clip_end = 12
    cam.data.sensor_fit = "HORIZONTAL"
    cam.rotation_mode = "QUATERNION"
    for index in a.frames or range(len(frames)):
        s.frame_set(index)
        hand = place(parts, base, frames[index])
        cameras = {
            "main": (
                look((1.02, -0.77, 0.52), (0.52, -0.070, 0.121), (0.70, 0.5, 0)),
                39.0,
            ),
            "wrist": (hand @ look((0.105, 0, 0.032), (0, 0, 0.148), (0, 1, 0)), 85.0),
        }
        for name, (matrix, angle) in cameras.items():
            token = f"{name}-{index:04d}"
            path = a.out / (token + ".png")
            if (
                a.resume
                and path.exists()
                and (a.out / (token + ".exr")).exists()
                and (a.out / (token + ".npz")).exists()
            ):
                continue
            cam.matrix_world = matrix
            cam.data.angle = math.radians(angle)
            s.render.filepath = str(path.resolve())
            depth.file_slots[0].path = name + "-####"
            bpy.ops.render.render(write_still=True)
            w, h = s.render.resolution_x, s.render.resolution_y
            f = w * 0.5 / math.tan(math.radians(angle) * 0.5)
            k = np.array([[f, 0, (w - 1) * 0.5], [0, f, (h - 1) * 0.5], [0, 0, 1]])
            np.savez(
                a.out / (token + ".npz"),
                K=k,
                camera_to_world=np.array(matrix),
                time_s=index * dt,
            )
            print("Rendered", token, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("assets", type=Path)
    p.add_argument("poses", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--width", type=int, help="Override 384x384 with a 4:3 image of this width")
    p.add_argument("--samples", type=int, default=12)
    p.add_argument("--device", choices=("CPU", "CUDA", "OPTIX"), default="CPU")
    p.add_argument("--frames", nargs="+", type=int)
    p.add_argument("--resume", action="store_true")
    render(p.parse_args(sys.argv[sys.argv.index("--") + 1 :]))
