"""Carved dice in the order and orientation of the seven supplied cells."""

import math
import sys
from pathlib import Path

import bpy
from mathutils import Euler, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blender_sprites import bar, finish, stage, surface


def pips(n):
    if n == 7:
        yield 0, -0.295
        return
    if n % 2:
        yield 0, 0
    if n > 1:
        y = -0.25 if n == 3 else 0.25
        yield 0.25, y
        yield -0.25, -y
    if n > 3:
        yield -0.25, 0.25
        yield 0.25, -0.25
    if n == 6:
        yield 0.25, 0
        yield -0.25, 0


def die(i):
    bone = surface("Polished bone", (0.49, 0.33, 0.157), (0.986, 0.89, 0.64), 0, 0.39, 14, (1.2, 0.35, 1))
    brass = surface("Inlaid brass", (0.15, 0.053, 0.006), (0.87, 0.44, 0.068), 0.75, 0.29, 83)
    ebony = surface("Black lacquer", (0.002, 0.001, 0.001), (0.027, 0.009, 0.003), 0.09, 0.4, 45)
    body = bar("Die", bone, (0, 0, 0), (1, 1, 1), 0.085)
    body.modifiers[0].segments = 12
    body.data.materials.append(ebony)
    cuts = []
    for normal, value in [
        ((0, 0, 1), i + 1),
        ((0, -1, 0), [4, 1, 4, 5, 2, 5, 4][i]),
        ((-1, 0, 0), [2, 4, 1, 1, 1, 3, 2][i]),
    ]:
        rot = Vector((0, 0, 1)).rotation_difference(Vector(normal))

        def point(x, y, z, rot=rot):
            return rot @ Vector((x, y, z))

        def fillet(coords, r, mat, loop=True):
            curve = bpy.data.curves.new("Inlay", "CURVE")
            curve.dimensions = "3D"
            curve.bevel_depth = r
            curve.bevel_resolution = 4
            path = curve.splines.new("POLY")
            path.points.add(len(coords) - 1)
            for v, (x, y) in zip(path.points, coords):
                v.co = (*point(x, y, 0.499), 1)
            path.use_cyclic_u = loop
            obj = bpy.data.objects.new("Inlay", curve)
            bpy.context.collection.objects.link(obj)
            curve.materials.append(mat)

        for width, wire in [(0.389, 0.003), (0.41, 0.004)]:
            points = []
            for j in range(4):
                a = math.pi / 2 * j
                cx = (width - 0.06) * (1 if j in (0, 3) else -1)
                cy = (width - 0.06) * (1 if j < 2 else -1)
                for k in range(17):
                    t = a + math.pi * k / 32
                    points.append((cx + 0.06 * math.cos(t), cy + 0.06 * math.sin(t)))
            fillet(points, wire, brass)
        for sign in (-1, 1):
            for side in (-1, 1):
                fillet(
                    [(x * sign, y * side) for x, y in [(0.32, 0.32), (0.335, 0.37), (0.371, 0.371), (0.37, 0.335)]],
                    0.006,
                    brass,
                )
        for x, y in pips(value):
            bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32, radius=0.107, location=point(x, y, 0.565))
            cutter = finish("Bowl", ebony)
            bpy.ops.object.shade_smooth()
            cuts.append(cutter)
            bpy.ops.mesh.primitive_torus_add(
                major_radius=0.088,
                minor_radius=0.004,
                major_segments=96,
                minor_segments=12,
                location=point(x, y, 0.5),
                rotation=rot.to_euler(),
            )
            finish("Pip rim", brass)
        if value == 7:
            coords = []
            for a, b, c, d in [
                ((-0.146, 0.177), (-0.18, 0.381), (0.164, 0.419), (0.164, 0.178)),
                ((0.164, 0.178), (0.164, 0.064), (0, 0.08), (0, -0.113)),
            ]:
                for k in range(41):
                    t = k / 40
                    coords.append(
                        tuple(
                            (1 - t) ** 3 * x + 3 * (1 - t) ** 2 * t * y + 3 * (1 - t) * t * t * z + t**3 * w
                            for x, y, z, w in zip(a, b, c, d)
                        )
                    )
            fillet(coords, 0.046, ebony, False)
            for x, y in (coords[0], coords[-1]):
                bpy.ops.mesh.primitive_uv_sphere_add(segments=48, radius=0.046, location=point(x, y, 0.499))
                finish("Terminal", ebony)
    bpy.ops.object.select_all(action="DESELECT")
    for ob in cuts:
        ob.select_set(True)
    bpy.context.view_layer.objects.active = cuts[0]
    bpy.ops.object.join()
    cutter = bpy.context.object
    cutter.display_type = "WIRE"
    cutter.hide_render = True
    mod = body.modifiers.new("Recessed pips", "BOOLEAN")
    mod.operation = "DIFFERENCE"
    mod.material_mode = "TRANSFER"
    mod.object = cutter
    cutter.hide_set(True)
    pose = Euler((math.radians(-34), 0, 0)).to_matrix() @ Euler((0, 0, math.radians(23))).to_matrix()
    for ob in bpy.context.scene.objects:
        if ob.type in {"CURVE", "MESH"}:
            ob.matrix_world = pose.to_4x4() @ ob.matrix_world


if __name__ == "__main__":
    dest, res = sys.argv[sys.argv.index("--") + 1 :]
    bank = "_WUERFELSEITE"
    folder = Path(dest).resolve() / bank
    folder.mkdir(exist_ok=True, parents=True)
    for index in range(7):
        scene = stage(int(res))
        for light in scene.objects:
            if light.type == "LIGHT" and light.location.z < 1:
                light.data.energy = 32
        scene.camera.data.ortho_scale = 1.63
        die(index)
        name = f"{bank}_{index}"
        scene.render.filepath = "//frames/" + name
        bpy.ops.wm.save_as_mainfile(filepath=str(folder / (name + ".blend")), compress=True)
        scene.render.filepath = str(folder / (name + ".png"))
        bpy.ops.render.render(write_still=True)
