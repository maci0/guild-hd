"""Orthographic sprite stage. Run in Blender with -- OUT BANK EDGE [FRAME ...]."""

import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

# Shaft angles in the two decoded banks, measured clockwise from the upright head.
ANGLES = {
    "_HAMMER": [82, 74, 68, 60, 52, 43, 35, 27, 19, 10, 4, -1, -7, -8, -9, -7, -1, 8, 20, 34, 48, 60, 70, 82],
    "_SPITZHACKE": [-3, 8, 20, 32, 45, 54, 64, 71, 77, 77, 73, 68, 62, 57, 52, 46, 40, 34, 28, 21, 14, 8, 3, -3],
}


def stage(edge: int):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.render.engine = "BLENDER_EEVEE"
    s.eevee.taa_render_samples = 4
    s.render.resolution_x = s.render.resolution_y = edge
    s.render.resolution_percentage = 100
    s.render.film_transparent = True
    s.render.image_settings.file_format = "PNG"
    s.render.image_settings.color_mode = "RGBA"
    s.render.image_settings.compression = 20
    s.view_settings.view_transform = "Khronos PBR Neutral"
    s.world = bpy.data.worlds.new("Skylight")
    s.world.color = (0.32, 0.34, 0.40)
    bpy.ops.object.camera_add(location=(0, 0, 7))
    s.camera = bpy.context.object
    s.camera.data.type = "ORTHO"
    s.camera.data.ortho_scale = 2.15
    for loc, power, size, colour in [
        ((-2, 3, 4), 170, 3, (1, 0.89, 0.74)),
        ((3, 1, 2), 135, 2, (0.63, 0.78, 1)),
        ((-1, -3, 0.8), 150, 1, (1, 0.65, 0.33)),
    ]:
        bpy.ops.object.light_add(type="AREA", location=loc)
        light = bpy.context.object
        light.rotation_euler = (-Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        light.data.energy = power
        light.data.size = size
        light.data.color = colour
    return s


def surface(name, dark, light, metal, rough, scale, grain=(1, 1, 1)):
    mat = bpy.data.materials.new(name)
    tree = mat.node_tree
    link = tree.links.new
    shader = tree.nodes["Principled BSDF"]
    shader.inputs["Metallic"].default_value = metal
    shader.inputs["Roughness"].default_value = rough

    def node(kind, x, y):
        n = tree.nodes.new("ShaderNode" + kind)
        n.location = (x, y)
        return n

    tex = node("TexCoord", -1170, 150)
    stretch = node("VectorMath", -980, 150)
    stretch.operation = "MULTIPLY"
    stretch.inputs[1].default_value = grain
    link(tex.outputs["Object"], stretch.inputs[0])
    noise = node("TexNoise", -770, 200)
    noise.inputs["Scale"].default_value = scale
    noise.inputs["Detail"].default_value = 5
    noise.inputs["Roughness"].default_value = 0.65
    link(stretch.outputs[0], noise.inputs["Vector"])
    ramp = node("ValToRGB", -485, 350)
    for e, c, t in zip(ramp.color_ramp.elements, (dark, light), (0.25, 0.75)):
        e.color = (*c, 1)
        e.position = t
    link(noise.outputs["Fac"], ramp.inputs[0])
    link(ramp.outputs[0], shader.inputs["Base Color"])
    bump = node("Bump", -385, -80)
    bump.inputs["Strength"].default_value = 0.26
    bump.inputs["Distance"].default_value = 0.0025
    link(noise.outputs["Fac"], bump.inputs["Height"])
    link(bump.outputs[0], shader.inputs["Normal"])
    return mat


def finish(name, mat, bevel=0):
    ob = bpy.context.object
    ob.name = name
    ob.data.materials.append(mat)
    if bevel:
        mod = ob.modifiers.new("Rolled edges", "BEVEL")
        mod.width = bevel
        mod.segments = 5
        ob.modifiers.new("Planar highlights", "WEIGHTED_NORMAL")
    return ob


def bar(name, mat, pos, size, bevel=0.01):
    bpy.ops.mesh.primitive_cube_add(size=1, location=pos)
    ob = bpy.context.object
    ob.dimensions = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    return finish(name, mat, bevel)


def tool(bank):
    pick = bank == "_SPITZHACKE"
    wood = surface("Oiled ash", (0.075, 0.018, 0.005), (0.68, 0.265, 0.055), 0, 0.4, 24, (2, 0.07, 2))
    steel = surface("Forged steel", (0.055, 0.065, 0.086), (0.29, 0.32, 0.37), 0.83, 0.32, 18)
    brass = surface("Chased brass", (0.38, 0.135, 0.023), (0.94, 0.65, 0.2), 0.82, 0.26, 43)
    hide = surface("Oxhide", (0.032, 0.008, 0.003), (0.22, 0.052, 0.011), 0, 0.49, 90)
    ink = surface("Blued steel", (0.012, 0.018, 0.03), (0.064, 0.08, 0.125), 0.72, 0.36, 24)
    bar("Haft", wood, (0, -0.05, 0), (0.158, 1.8, 0.156), 0.052)
    for j in range(8):
        grip = bar("Bound grip", hide, (0, -0.862 + 0.056 * j, 0), (0.179, 0.062, 0.177), 0.021)
        grip.rotation_euler.z = 0.085
    for y in (-0.92, -0.425, 0.435, 0.52):
        bar("Ferrule", brass, (0, y, 0), (0.19, 0.035, 0.19))
    if pick:
        # Tapered curved forging, flattened at the broad end.
        verts = []
        faces = []
        for j in range(65):
            x = j / 32 - 1
            h = 0.105 * (1 - 0.54 * abs(x) - 0.42 * max(0, -x) ** 3)
            z = 0.13 * (1 - 0.88 * abs(x) ** 3)
            for dy, dz in [(-1, -1), (1, -1), (1, 1), (-1, 1)]:
                verts.append((x * 0.91, 0.73 - 0.21 * x * x + h * dy, z * dz))
            if j:
                for k in range(4):
                    a = 4 * (j - 1) + k
                    b = 4 * (j - 1) + (k + 1) % 4
                    faces.append((a, b, b + 4, a + 4))
        faces.extend([(3, 2, 1, 0), (256, 257, 258, 259)])
        mesh = bpy.data.meshes.new("Curved steel")
        mesh.from_pydata(verts, [], faces)
        ob = bpy.data.objects.new("Pick", mesh)
        bpy.context.collection.objects.link(ob)
        bpy.context.view_layer.objects.active = ob
        finish("Pick", steel, 0.009)
        bar("Socket", ink, (0, 0.724, 0), (0.25, 0.28, 0.296), 0.045)
        z = 0.151
    else:
        bar("Head", steel, (0, 0.677, 0), (1.04, 0.408, 0.406), 0.045)
        for sign in (-1, 1):
            bar("Face", steel, (sign * 0.53, 0.677, 0), (0.089, 0.446, 0.445), 0.025)
            bar("Collar", ink, (sign * 0.412, 0.677, 0), (0.074, 0.414, 0.412), 0.013)
            for dx in (-0.03, 0.03):
                bar("Wire inlay", brass, (sign * (0.412 + dx), 0.677, 0), (0.011, 0.419, 0.419), 0.005)
        z = 0.206
    y = 0.724 if pick else 0.677
    for r, metal, dz in [(0.098, brass, 0), (0.077, ink, 0.008), (0.041, brass, 0.015)]:
        bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=r, depth=0.018, location=(0, y, z + dz))
        finish("Stamped boss", metal, 0.005)
    for k in range(8):
        t = k * math.pi / 4
        stud = bar(
            "Star", brass, (0.047 * math.sin(t), y + 0.047 * math.cos(t), z + 0.018), (0.012, 0.036, 0.006), 0.002
        )
        stud.rotation_euler.z = -t
    bpy.ops.object.empty_add(type="PLAIN_AXES")
    root = bpy.context.object
    root.name = bank
    for child in bpy.context.scene.objects:
        if child.type == "MESH":
            child.parent = root
    scene = bpy.context.scene
    scene.frame_end = 24
    for i, angle in enumerate(ANGLES[bank], 1):
        root.rotation_euler = (math.radians(-7), math.radians(11), math.radians(angle))
        root.keyframe_insert(data_path="rotation_euler", frame=i)
    return root


def frame(scene, root):
    bpy.context.view_layer.update()
    graph = bpy.context.evaluated_depsgraph_get()
    points = np.concatenate(
        [
            np.array([tuple(o.matrix_world @ Vector(p))[:2] for p in o.bound_box])
            for child in root.children
            for o in [child.evaluated_get(graph)]
        ]
    )
    lo, hi = points.min(axis=0), points.max(axis=0)
    scene.camera.location.xy = (hi + lo) / 2
    scene.camera.data.ortho_scale = max(hi - lo) * 1.02


def main():
    directory, bank, edge, *indices = sys.argv[sys.argv.index("--") + 1 :]
    out = Path(directory).resolve() / bank
    out.mkdir(exist_ok=True, parents=True)
    s = stage(int(edge))
    root = tool(bank)
    for i in range(24):
        s.frame_set(i + 1)
        frame(s, root)
        s.camera.keyframe_insert(data_path="location")
        s.camera.data.keyframe_insert(data_path="ortho_scale")
    s.frame_set(1)
    s.render.filepath = "//frames/" + bank + "_"
    bpy.ops.wm.save_as_mainfile(filepath=str(out / f"{bank}.blend"))
    for i in list(map(int, indices)) or range(24):
        s.frame_set(i + 1)
        s.render.filepath = str(out / f"{bank}_{i}.png")
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()
