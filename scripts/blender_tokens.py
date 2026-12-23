"""Model the search lens and spinning help token. Placement comes from the decoded cells."""

import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blender_dials import plate
from blender_sprites import finish, stage, surface


def lens(brass, ink):
    wood = surface("Turned rosewood", (0.033, 0.006, 0.001), (0.36, 0.102, 0.015), 0, 0.33, 16, (2, 2, 0.2))
    glass = surface("Blue lens", (0.003, 0.027, 0.094), (0.023, 0.16, 0.42), 0.2, 0.14, 2)
    bsdf = glass.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Coat Weight"].default_value = 0.8
    bsdf.inputs["Coat Roughness"].default_value = 0.09
    c = Vector((-0.36, 0.36, 0))
    axis = Vector((1, -1, 0)).normalized()

    def ring(centre, r, t, mat, rot=(0, 0, 0)):
        bpy.ops.mesh.primitive_torus_add(
            major_segments=144, minor_segments=24, major_radius=r, minor_radius=t, location=centre, rotation=rot
        )
        finish("Fillet", mat)
        bpy.ops.object.shade_smooth()

    rot = axis.to_track_quat("Z", "Y").to_euler()
    for mat, dist, r, length in [
        (wood, 1.145, 0.113, 1.16),
        (brass, 0.697, 0.137, 0.27),
        (ink, 0.729, 0.14, 0.075),
        (brass, 1.669, 0.126, 0.165),
    ]:
        bpy.ops.mesh.primitive_cylinder_add(vertices=96, radius=r, depth=length, location=c + dist * axis, rotation=rot)
        finish("Handle", mat, 0.019)
    for d in [0.62, 0.69, 0.78, 0.84, 0.89, 1.54, 1.59, 1.665, 1.72]:
        ring(c + axis * d, 0.133 if d < 0.83 else 0.118, 0.012, brass, rot)
    for d in range(12):
        ring(c + axis * (0.943 + 0.05 * d), 0.112, 0.005, ink, rot)
    for radius, thickness, z, mat in [
        (0.551, 0.061, 0, brass),
        (0.532, 0.038, 0.036, ink),
        (0.514, 0.019, 0.068, brass),
        (0.584, 0.013, 0.053, brass),
        (0.483, 0.027, 0.042, brass),
    ]:
        ring(c + Vector((0, 0, z)), radius, thickness, mat)
    for k in range(72):
        a = math.tau * k / 72
        bpy.ops.mesh.primitive_ico_sphere_add(
            subdivisions=3, radius=0.0165, location=c + Vector((0.549 * math.cos(a), 0.549 * math.sin(a), 0.059))
        )
        finish("Milled edge", brass)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=160, ring_count=80, radius=0.485, location=c)
    ob = finish("Convex lens", glass)
    ob.scale.z = 0.397
    bpy.ops.object.shade_smooth()
    bpy.ops.object.light_add(type="AREA", location=(-1.55, 1.6, 3.8))
    light = bpy.context.object
    light.rotation_euler = (c - light.location).to_track_quat("-Z", "Y").to_euler()
    light.data.shape = "RECTANGLE"
    light.data.size = 1.43
    light.data.size_y = 0.22
    light.data.energy = 29


def token(brass, ink):
    pts = []

    def arc(a, b, c, d):
        for k in range(48):
            t = k / 48
            pts.append(
                tuple(
                    (1 - t) ** 3 * x + 3 * (1 - t) ** 2 * t * y + 3 * (1 - t) * t * t * z + t**3 * w
                    for x, y, z, w in zip(a, b, c, d)
                )
            )

    arc((-50, 30), (-50, 97), (50, 95), (50, 34))
    arc((50, 34), (50, 0), (12, -1), (9, -26))
    pts.append((9, -26))
    arc((-10, -26), (-14, 8), (20, 6), (20, 35))
    arc((20, 35), (20, 59), (-21, 60), (-21, 32))
    pts.extend([(-21, 32), (-34, 21)])
    diamond = [(0, -40), (-16, -56), (0, -72), (16, -56)]
    for shape in (pts, diamond):
        plate("Core", ink, shape, 0, 25, 2.7)
        for side in (-1, 1):
            plate("Gilded face", brass, shape, side * 15, 5, 2.6)
            plate("Edge wire", brass, shape, side * 6, 1, 3)
    ruby = surface("Garnet", (0.14, 0.001, 0.001), (0.76, 0.026, 0.006), 0.39, 0.23, 12)
    for side in (-1, 1):
        for mat, k, z in [(ink, 0.71, 20), (ruby, 0.5, 21)]:
            plate("Lozenge", mat, [(k * x, k * (y + 56) - 56) for x, y in diamond], z * side, 1, 0.9)
        for j in range(21):
            a = j * math.pi / 20
            bpy.ops.mesh.primitive_uv_sphere_add(
                segments=20,
                ring_count=12,
                radius=0.018,
                location=(0.35 * math.cos(a), 0.34 + 0.309 * math.sin(a), 0.204 * side),
            )
            finish("Beading", brass)
    bpy.ops.object.empty_add()
    root = bpy.context.object
    root.name = "Turntable"
    for obj in bpy.context.scene.objects:
        if obj.type in {"CURVE", "MESH"}:
            obj.parent = root
    for i in range(25):
        root.rotation_euler.y = (i - 1) * math.tau / 24
        root.keyframe_insert(data_path="rotation_euler", frame=i + 1)


if __name__ == "__main__":
    dest, res, *frames = sys.argv[sys.argv.index("--") + 1 :]
    for bank in ("_LUPE", "_FRAGEZEICHEN"):
        out = Path(dest).resolve() / bank
        out.mkdir(exist_ok=True, parents=True)
        scene = stage(int(res))
        scene.eevee.taa_render_samples = 2
        scene.frame_end = 1 if bank == "_LUPE" else 25
        gold = surface("Satin gold", (0.37, 0.124, 0.009), (0.97, 0.66, 0.17), 0.73, 0.3, 61)
        black = surface("Gunmetal", (0.008, 0.007, 0.012), (0.065, 0.038, 0.009), 0.65, 0.35, 144)
        if bank == "_LUPE":
            lens(gold, black)
        else:
            token(gold, black)
            scene.camera.data.ortho_scale = 1.68
        scene.frame_set(1)
        scene.render.filepath = "//frames/" + bank + "_"
        bpy.ops.wm.save_as_mainfile(filepath=str(out / (bank + ".blend")), compress=True)
        for index in list(map(int, frames)) or range(scene.frame_end):
            if index >= scene.frame_end:
                continue
            scene.frame_set(index + 1)
            scene.render.filepath = str(out / f"{bank}_{index}.png")
            bpy.ops.render.render(write_still=True)
