"""Render the three rotating instruments in their variable-size game cells."""

import math
import struct
import sys
from pathlib import Path

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blender_sprites import finish, stage, surface


def plate(name, material, outline, z, thickness, bevel):
    curve = bpy.data.curves.new(name, "CURVE")
    curve.dimensions = "2D"
    curve.fill_mode = "BOTH"
    curve.extrude = thickness / 200
    curve.bevel_depth = bevel / 100
    curve.bevel_resolution = 4
    path = curve.splines.new("POLY")
    path.points.add(len(outline) - 1)
    for point, (x, y) in zip(path.points, outline):
        point.co = (x / 100, y / 100, 0, 1)
    path.use_cyclic_u = True
    ob = bpy.data.objects.new(name, curve)
    bpy.context.collection.objects.link(ob)
    ob.location.z = z / 100
    curve.materials.append(material)


def instrument(bank):
    gold = surface("Chased gold", (0.28, 0.087, 0.012), (1, 0.71, 0.24), 0.78, 0.29, 130)
    silver = surface("Silver", (0.38, 0.4, 0.43), (0.95, 0.91, 0.87), 0.71, 0.28, 120, (2, 0.16, 1))
    ink = surface("Blued steel", (0.004, 0.009, 0.018), (0.034, 0.082, 0.16), 0.56, 0.33, 75)
    red = surface("Ruby enamel", (0.22, 0.001, 0.002), (0.9, 0.046, 0.008), 0.2, 0.19, 32)
    blue = surface("Sapphire", (0.001, 0.009, 0.038), (0.012, 0.15, 0.42), 0.26, 0.17, 40)

    def stud(x, y, z, r, mat):
        bpy.ops.mesh.primitive_uv_sphere_add(
            segments=40, ring_count=20, radius=r / 100, location=(x / 100, y / 100, z / 100)
        )
        ob = finish("Inlay", mat)
        ob.scale.z = 0.53
        bpy.ops.object.shade_smooth()

    def jewel(y, r):
        for radius, z, metal in [(1, 4, ink), (0.91, 5, gold), (0.7, 6, ink), (0.55, 7, gold), (0.43, 8, blue)]:
            bpy.ops.mesh.primitive_cylinder_add(
                vertices=80, radius=radius * r / 100, depth=0.017, location=(0, y / 100, z / 100)
            )
            finish("Bezel", metal, 0.004)
        stud(0, y, 9, 0.375 * r, red)
        for j in range(20):
            angle = j * math.pi / 10
            stud(0.79 * r * math.sin(angle), y + 0.79 * r * math.cos(angle), 6, 0.082 * r, silver)

    if bank == "_PANEL_KOMPASS":
        plate("Needle", ink, [(0, 78), (46, -71), (0, -37), (-46, -71)], 0, 2, 1.35)
        plate("Gilded edge", gold, [(0, 73), (43, -67), (0, -34), (-43, -67)], 2, 1, 0.64)
        for side, metal in [(-1, silver), (1, ink)]:
            plate("Feather", metal, [(0, 68), (40 * side, -62), (0, -31)], 3, 0.6, 0.66)
            for j in range(11):
                x = side * (4 + j * 2.95)
                y = -26 - j * 2.18
                plate(
                    "Index",
                    gold,
                    [
                        (x, y),
                        (x + 0.46 * side, y - 0.34),
                        (x + 0.46 * side, y + 5 + 4 * (j % 5 == 0)),
                        (x, y + 5 + 4 * (j % 5 == 0)),
                    ],
                    4,
                    0.2,
                    0.1,
                )
        plate("North", red, [(0, 74), (-9, 43), (0, 49), (9, 43)], 4, 0.7, 0.67)
        plate("Spine", gold, [(0, 57), (1.4, 0), (0, -32), (-1.4, 0)], 4, 0.5, 0.22)
        jewel(0, 10)
    else:
        length = 169 if bank == "_PANEL_MINUTEN" else 110

        def hand(label, mat, coords, z, r):
            plate(label, mat, [(x, y * length / 170) for x, y in coords], z, 1, r)

        hand(
            "Steel",
            ink,
            [(0, 168), (-11, 112), (-6, 62), (-12, 32), (-5, 0), (5, 0), (12, 32), (6, 62), (11, 112)],
            0,
            1.15,
        )
        hand(
            "Gilt rim",
            gold,
            [(0, 164), (-10, 112), (-5, 62), (-11, 32), (-4, 0), (4, 0), (11, 32), (5, 62), (10, 112)],
            1.9,
            0.81,
        )
        hand("Lancet", ink, [(0, 151), (-6, 112), (0, 47), (6, 112)], 3, 0.45)
        hand("Fillet", silver, [(0, 142), (-1.25, 112), (0, 58), (1.25, 112)], 4, 0.2)
        for side in (-1, 1):
            for j in range(12):
                stud(side * (7.8 - 0.31 * j), (111 - 4.2 * j) * length / 170, 3, 0.72, gold)
        jewel(32 * length / 170, 8.4)
        jewel(0, 6.9)
    bpy.ops.object.empty_add()
    root = bpy.context.object
    root.name = "Spindle"
    for obj in bpy.context.scene.objects:
        if obj.type in {"CURVE", "MESH"}:
            obj.parent = root
    return root


def render(out, bank, edge, frames):
    folder = out / bank
    folder.mkdir(parents=True, exist_ok=True)
    scene = stage(edge)
    scene.eevee.taa_render_samples = 2
    scene.frame_end = 48
    spindle = instrument(bank)
    pivot = 128 if bank == "_PANEL_KOMPASS" else 184
    sizes = []
    for i in range(48):
        src = Path("original/gfx/GILDE_ADD_ON_ENGLISH") / bank / f"{bank}_{i}.png"
        w, h = (v * 8 for v in struct.unpack(">II", src.read_bytes()[16:24]))
        sizes.append((round(w * edge / max(w, h)), round(h * edge / max(w, h))))
        scene.frame_set(i + 1)
        spindle.rotation_euler.z = -i * math.pi / 24
        spindle.keyframe_insert(data_path="rotation_euler")
        scene.camera.location.xy = ((w / 2 - pivot) / 100, (pivot - h / 2) / 100)
        scene.camera.data.ortho_scale = max(w, h) / 100
        scene.camera.keyframe_insert(data_path="location")
        scene.camera.data.keyframe_insert(data_path="ortho_scale")
    scene.frame_set(1)
    scene.render.filepath = "//frames/" + bank + "_"
    scene.render.resolution_x, scene.render.resolution_y = sizes[0]
    bpy.ops.wm.save_as_mainfile(filepath=str(folder / f"{bank}.blend"))
    for i in frames or range(48):
        if (folder / f"{bank}_{i}.png").exists():
            raise FileExistsError(bank)
        scene.frame_set(i + 1)
        scene.render.resolution_x, scene.render.resolution_y = sizes[i]
        scene.render.filepath = str(folder / f"{bank}_{i}.png")
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    dest, res, *indices = sys.argv[sys.argv.index("--") + 1 :]
    for name in ("_PANEL_KOMPASS", "_PANEL_MINUTEN", "_PANEL_STUNDEN"):
        render(Path(dest).resolve(), name, int(res), list(map(int, indices)))
