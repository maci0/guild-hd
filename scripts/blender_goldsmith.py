"""Modeled interface miniatures. Render at 8192, then fit to the game cells with rendered_ui."""

import math
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blender_emblems import button, cut, letter, line, oval, ring
from blender_inlay import TAU, boss, braid, metal, rose, wires
from blender_miniatures import frame, insignia, labour, leaf, room
from blender_sprites import bar, stage, surface


def disc(material, x, y, r, z):
    bpy.ops.mesh.primitive_cylinder_add(vertices=192, radius=r, depth=0.07, location=(x, y, z))
    ob = bpy.context.object
    ob.name = "Turned " + material
    ob.data.materials.append(metal(material))
    bevel = ob.modifiers.new("Rounded lip", "BEVEL")
    bevel.width = 0.014
    bevel.segments = 5
    ob.modifiers.new("Face normals", "WEIGHTED_NORMAL")


def legend(text, x, y, size, z=0.25, material="Gold"):
    ob = letter(text, material, size, z)
    ob.location.x += x
    ob.location.y += y


def exchange(i):
    bar("Bridge", metal("Bronze"), (0, 0, 0.02), (1.73, 0.33, 0.18), 0.055)
    braid((-0.66, 0), (0.66, 0), 0.107, 0.13, 8)
    for s in (-1, 1):
        if i != 1 + (s < 0):
            outline = [
                (s * x, y)
                for x, y in [(0.26, 0.477), (0.409, 0.389), (0.978, 0), (0.389, -0.353), (0.26, -0.477), (0.34, 0)]
            ]
            for mat, k, z in [("Bronze", 1, 0.14), ("Gold", 0.87, 0.21)]:
                cut(mat, [(s * 0.505 + (x - s * 0.505) * k, y * k) for x, y in outline], z, 0.023)
            boss(s * 0.497, 0, 0.272, 0.137, "Garnet")
        else:
            boss(s * 0.746, 0, 0.139, 0.11, "Cobalt")


def rating(i):
    if i < 2:
        button(i)
        return
    if i >= 26:
        bar("Counter", metal("Oxide"), (0, 0, 0), (1.1, 1.94, 0.12), 0.04)
        for y in [-0.83, 0, 0.83]:
            line("Highlight", [(-0.462, y), (0.462, y)], 0.09)
        line("Gold", [(0, -0.91), (0, 0.91)], 0.095)
        boss(0, 0, 0.33, 0.147, "Gold")
        return
    colour = ["Gold", "Garnet", "Jade"][((i - 2) // 2) % 3]
    t = np.arange(10) * TAU / 10
    r = np.tile([0.967, 0.433], 5)
    xy = np.column_stack((r * np.sin(t), r * np.cos(t)))
    cut("Oxide", xy, 0.02, 0.034)
    cut("Gold", xy * 0.965, 0.093, 0.023)
    cut(colour, xy * 0.864, 0.15, 0.021)
    line("Highlight", xy * 0.79, 0.009, 0.209, True)
    if i < 14:
        for k in range(0, 10, 2):
            for side in [-1, 1]:
                tip = xy[k] * 0.765
                flank = xy[(k + side) % 10] * 0.78
                path = [(0, 0, 0.39), (*tip, 0.212), (*flank, 0.212)]
                if side > 0:
                    path.reverse()
                mesh = bpy.data.meshes.new("Facet")
                mesh.from_pydata(path, [], [(0, 1, 2)])
                mesh.materials.append(metal(colour))
                bpy.context.collection.objects.link(bpy.data.objects.new("Facet", mesh))
        boss(0, 0, 0.388, 0.169, colour)
    else:
        rose(0, 0, 0.223, 0.26, 10)
        boss(0, 0, 0.239, 0.126, "Bronze")


def dial(clock):
    disc("Bronze", 0, 0, 0.988, 0)
    disc("Ivory" if clock else "Oxide", 0, 0, 0.921, 0.052)
    for radius, width, material in [
        (0.958, 0.033, "Gold"),
        (0.916, 0.019, "Bronze"),
        (0.868, 0.006, "Gold"),
        (0.617, 0.011, "Bronze"),
    ]:
        ring(material, 0, 0, radius, width, 0.107)
    ticks = []
    for k in range(60 if clock else 64):
        a = k * TAU / (60 if clock else 64)
        major = k % (5 if clock else 8) == 0
        ticks.append([(math.sin(a) * r, math.cos(a) * r, 0.112) for r in (0.86, 0.794 if major else 0.835)])
    wires("Graduations", "Oxide" if clock else "Highlight", ticks, 0.006)
    if clock:
        for k, text in enumerate(["XII", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI"]):
            a = k * TAU / 12
            legend(text, 0.717 * math.sin(a), 0.717 * math.cos(a), 0.133, 0.115, "Oxide")
        rose(0, 0, 0.109, 0.535, 24, 0.61)
        ring("Gold", 0, 0, 0.28, 0.018, 0.109)
    else:
        rose(0, 0, 0.103, 0.855, 32, 0.76)
        for k in range(8):
            a = k * TAU / 8
            length = 0.654 if k % 2 else 0.901
            for s, m in [(-1, "Silver" if k % 2 else "Highlight"), (1, "Bronze")]:
                cut(
                    m,
                    [
                        (x * math.cos(a) + y * math.sin(a), y * math.cos(a) - x * math.sin(a))
                        for x, y in [(0, 0.1), (0.105 * s, 0.224), (0, length)]
                    ],
                    0.162,
                    0.008,
                )
    boss(0, 0, 0.228, 0.196, "Cobalt", 12)


def book():
    hide = surface("Oxblood leather", (0.043, 0.006, 0.001), (0.35, 0.085, 0.029), 0.02, 0.45, 72)
    for x, z, m in [(0.035, -0.1, hide), (0.025, 0, metal("Ivory")), (0, 0.107, hide)]:
        bar("Cover" if m == hide else "Folio", m, (x, 0, z), (1.3, 1.916, 0.105), 0.043)
    bar("Spine", hide, (-0.584, 0, 0.146), (0.166, 1.925, 0.209), 0.068)
    for y in np.linspace(-0.838, 0.838, 5):
        bar("Raised band", metal("Bronze"), (-0.584, y, 0.194), (0.197, 0.069, 0.146), 0.019)
    for x in [-0.41, 0.576]:
        braid((x, -0.846), (x, 0.846), 0.02, 0.18, 26)
        for y in [-0.841, 0.841]:
            boss(x, y, 0.193, 0.059, "Garnet")
    legend("Die", 0.081, 0.488, 0.192, material="Highlight")
    legend("Gilde", 0.081, 0.176, 0.208, material="Highlight")
    rose(0.081, -0.368, 0.186, 0.306, 14)
    boss(0.081, -0.368, 0.195, 0.156)


def purse():
    mat = surface("Tanned hide", (0.056, 0.006, 0.002), (0.607, 0.147, 0.055), 0, 0.53, 116)
    t = np.linspace(0, TAU, 256, endpoint=False)
    v = np.linspace(0, 1, 180)[:, None]
    r = np.interp(
        v,
        [0, 0.04, 0.11, 0.28, 0.4, 0.58, 0.74, 0.84, 0.98, 1],
        [0.08, 0.517, 0.651, 0.675, 0.657, 0.59, 0.363, 0.265, 0.45, 0.396],
    )
    for _ in range(32):
        r[1:-1] = (r[:-2] + 2 * r[1:-1] + r[2:]) / 4
    radius = r * (1 + (0.045 + 0.109 * v**3) * np.sin(13 * t + v * 3) + 0.029 * np.sin(7 * t - 4 * v))
    vertices = np.stack(
        [radius * np.cos(t), 1.907 * v - 0.959 + 0.033 * v**4 * np.cos(7 * t), radius * np.sin(t)], axis=-1
    )
    j = np.arange((len(v) - 1) * len(t))
    k = j + 1 - len(t) * (j % len(t) == len(t) - 1)
    mesh = bpy.data.meshes.new("Gathered leather")
    mesh.from_pydata(vertices.reshape(-1, 3).tolist(), [], np.column_stack((j, j + 256, k + 256, k)).tolist())
    mesh.polygons.foreach_set("use_smooth", np.ones(len(j), bool))
    mesh.materials.append(mat)
    bpy.context.collection.objects.link(bpy.data.objects.new("Purse", mesh))
    for s in [-1, 1]:
        braid((-0.299, 0.64 + 0.037 * s), (0.299, 0.64 + 0.037 * s), 0.047, 0.342, 10)
        wires(
            "Cord",
            "Bronze",
            [[(0, 0.63, 0.36), (s * 0.16, 0.51, 0.498), (s * 0.239, 0.3, 0.644), (s * 0.184, 0.033, 0.731)]],
            0.027,
        )
        boss(s * 0.184, 0.033, 0.751, 0.069, "Gold")
    boss(0, 0.64, 0.387, 0.102, "Garnet")


def render(out, src, edge):
    bank = src.parent.name
    i = int(src.stem.rsplit("_", 1)[1])
    if bank == "_MISC" and i > 1 and i % 2:
        return
    path = out / bank / src.name
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() or path.with_suffix(".blend").exists():
        raise FileExistsError(path)
    scene = stage(edge)
    scene.eevee.taa_render_samples = 3
    if bank == "_EXTRA_SYMBOLS":
        if i == 1:
            for j in range(3):
                legend("Z", -0.55 + 0.503 * j, -0.523 + j * 0.486, 0.446 + j * 0.232)
        elif i == 2:
            oval("Highlight", 0, 0.706, 0.176, 0.213, 0.213, 0.214)
            line("Gold", [(0, 0.51), (0, -0.249)], 0.109)
            line("Gold", [(-0.736, 0.194), (0.736, 0.194)], 0.095)
            line("Gold", [(-0.613, -0.831), (0, -0.207), (0.613, -0.831)], 0.097)
            boss(0, 0.183, 0.343, 0.143, "Garnet")
        elif i == 8:
            leaf(-0.627, -0.516, 1.834, 0.688, 0.254, "Bronze")
        elif i == 10:
            legend("§", 0, 0, 1.8, material="Gold")
        else:
            raise ValueError(src)
        frame(scene)
    elif bank == "_INFOPANEL_BUTTONS" and 14 <= i <= 16:
        if i == 16:
            rating(26)
        elif i == 14:
            from blender_miniatures import rod

            rod((-0.27, 0.066), (-0.73, -0.883), 0.081, 0.02, "Bronze")
            rod((-0.27, 0.066), (0.334, -0.883), 0.081, 0.02, "Gold")
            rod((-0.881, 0.791), (0.764, -0.242), 0.176, 0.219)
            rod((-0.384, 0.49), (0.764, -0.242), 0.223, 0.228, "Highlight")
            boss(0.756, -0.221, 0.462, 0.223, "Cobalt")
            boss(-0.163, 0.251, 0.485, 0.114, "Bronze")
        else:
            cut("Highlight", [(-0.94, 0.94), (-0.556, 0.83), (0.518, -0.291), (0.284, -0.513), (-0.823, 0.559)])
            line("Gold", [(0.342, -0.343), (0.866, -0.864)], 0.123)
            line("Highlight", [(0.025, -0.693), (0.694, -0.025)], 0.086, 0.301)
            boss(0.356, -0.356, 0.369, 0.139, "Gold")
        frame(scene)
    elif bank == "_RAUMICONS":
        room(i)
        frame(scene)
    elif bank == "_KAMMERN":
        insignia([0, 1, 2, 3, 4, 6, 7, 5][i - 8] if 8 <= i < 16 else i)
        frame(scene, 8 <= i < 16)
    elif bank == "_TAETIGKEIT":
        labour(i)
        frame(scene)
    elif bank == "_EXCHANGE":
        exchange(i)
    elif bank == "_MISC":
        rating(i)
    elif bank == "_PANEL_BUTTONS":
        [book, purse, lambda: dial(False), lambda: dial(True)][i]()
    else:
        raise ValueError(bank)
    assert any(ob.type in ("MESH", "CURVE", "FONT") for ob in scene.objects)
    scene.render.filepath = "//frames/" + src.stem
    bpy.ops.wm.save_as_mainfile(filepath=str(path.with_suffix(".blend")), compress=True)
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    outdir, size, *files = sys.argv[sys.argv.index("--") + 1 :]
    for f in files:
        render(Path(outdir).resolve(), Path(f), int(size))
