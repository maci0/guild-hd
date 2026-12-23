"""Model the small interface badges, cut-out controls, seals and map markers."""

import math
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blender_dials import plate
from blender_inlay import TAU, boss, circle, metal, rose, surround, wires
from blender_sprites import bar, finish, stage


def cut(material, outline, z=0.19, bevel=0.018):
    plate(material, metal(material), [(100 * x, 100 * y) for x, y in outline], 100 * z, 6, 100 * bevel)


def line(material, points, r=0.05, z=0.24, loop=False):
    wires("Raised " + material, material, [[(x, y, z) for x, y in points]], r, loop)


def ring(material, x, y, r, width, z=0.23, aspect=1):
    path = circle(x, y, z, r)
    path[:, 1] = y + (path[:, 1] - y) * aspect
    wires("Rim", material, [path], width, True)


def oval(material, x, y, z, w, h, depth):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=128, ring_count=64, location=(x, y, z))
    ob = finish("Polished " + material, metal(material))
    ob.scale = (w, h, depth)
    bpy.ops.object.shade_smooth()


def tile():
    bar("Dark backing", metal("Oxide"), (0, 0, -0.1), (2, 2, 0.21), 0.077)
    bar("Beaded bezel", metal("Gold"), (0, 0, -0.038), (1.945, 1.945, 0.17), 0.064)
    bar("Recess", metal("Oxide"), (0, 0, 0.023), (1.675, 1.675, 0.123), 0.058)
    bar("Enamel", metal("Cobalt"), (0, 0, 0.045), (1.614, 1.614, 0.146), 0.07)
    surround(0.896, 0.896, 0.079)
    for s in [-1, 1]:
        for t in [-1, 1]:
            line("Gold", [(s * 0.56, t * 0.738), (s * 0.738, t * 0.738), (s * 0.738, t * 0.56)], 0.012, 0.126)


def cross(material, x, y, r):
    poly = [
        (-1, 0.17),
        (-0.15, 0.17),
        (-0.15, 0.99),
        (0.15, 0.99),
        (0.15, 0.17),
        (1, 0.17),
        (1, -0.17),
        (0.15, -0.17),
        (0.15, -1),
        (-0.15, -1),
        (-0.15, -0.17),
        (-1, -0.17),
    ]
    cut(material, [(x + r * a, y + r * b) for a, b in poly])
    boss(x, y, 0.242, r * 0.175, "Garnet")


def hand():
    cut(
        "Gold",
        [
            (-0.57, -0.55),
            (-0.57, -0.07),
            (-0.34, 0.12),
            (-0.18, 0.55),
            (-0.08, 0.627),
            (0.035, 0.57),
            (0.038, 0.167),
            (0.43, 0.167),
            (0.5, 0.04),
            (0.39, -0.48),
            (0.24, -0.59),
        ],
    )
    for j in range(4):
        oval("Highlight", 0.245 - j * 0.019, 0.091 - j * 0.161, 0.255, 0.25 - j * 0.014, 0.076, 0.059)
    oval("Highlight", -0.12, 0.294, 0.27, 0.102, 0.296, 0.06)
    bar("Cuff", metal("Bronze"), (-0.5, -0.293, 0.236), (0.233, 0.64, 0.168), 0.046)
    boss(-0.5, -0.33, 0.333, 0.072, "Cobalt")


def letter(text, material, height, z):
    data = bpy.data.curves.new("Gothic type", "FONT")
    font = bpy.data.fonts.load(str(Path("hd/gfx/fonts/_FONT.otf").resolve()))
    font.pack()
    data.font = font
    data.body = text
    data.resolution_u = 26
    data.align_x = "CENTER"
    data.align_y = "CENTER"
    data.extrude = 0.022
    data.bevel_depth = 0.008
    data.bevel_resolution = 4
    obj = bpy.data.objects.new(text, data)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.update()
    scale = height / obj.dimensions.y
    obj.scale = (scale, scale, scale)
    bounds = np.asarray(obj.bound_box)
    obj.location = (*(-0.5 * scale * (bounds.max(0) + bounds.min(0))[:2]), z)
    data.materials.append(metal(material))
    return obj


def info(i):
    tile()
    if i == 0:
        for s in [-1, 1]:
            ring("Gold", s * 0.34, -s * 0.35, 0.167, 0.062, 0.22, 1.18)
        line("Highlight", [(-0.57, -0.6), (0.57, 0.6)], 0.063)
    elif i == 1:
        cut("Bronze", [(-0.61, -0.61), (-0.581, 0.17), (-0.164, 0.36), (0.54, 0.275), (0.606, -0.566)])
        for k in range(4):
            x = -0.45 + 0.266 * k
            oval("Ivory", x, 0.32 + 0.13 * math.sin(k), 0.24, 0.205, 0.212, 0.132)
        ring("Gold", 0, -0.18, 0.324, 0.032)
        rose(0, -0.18, 0.253, 0.255, 8)
    elif i == 2:
        for j in range(4):
            x = -0.65 + 0.31 * j
            cut("Silver" if j % 2 else "Ivory", [(0.22, 0.646), (x, -0.575), (x + 0.289, -0.575)], 0.16, 0.012)
        boss(0.22, 0.6, 0.23, 0.071, "Gold")
    elif i == 3:
        ring("Gold", 0, 0, 0.573, 0.084)
        for s in [-1, 1]:
            line("Gold", [(s * 0.224, 0.253), (s * 0.224, -0.23)], 0.052)
        line("Gold", [(-0.271, 0), (0.276, 0)])
        line("Gold", [(-0.371, -0.309), (0.37, -0.309)])
    elif i == 4:
        oval("Ivory", 0, 0.48, 0.22, 0.154, 0.154, 0.114)
        line("Silver", [(0, 0.34), (0, -0.14), (-0.412, -0.573)], 0.092)
        line("Gold", [(0, -0.14), (0.441, -0.579)], 0.089)
        line("Gold", [(-0.56, 0.174), (0.552, 0.174)], 0.078)
    elif i == 5:
        letter("§", "Gold", 1.28, 0.226)
    elif i == 6:
        cross("Ivory", 0, 0, 0.614)
    elif i == 7:
        line("Gold", [(-0.426, -0.635), (0.185, 0.491)], 0.055)
        cut(
            "Silver",
            [
                (-0.48, 0.479),
                (-0.12, 0.574),
                (0.462, 0.426),
                (0.596, 0.214),
                (0.46, 0.064),
                (0.116, 0.23),
                (-0.45, 0.296),
            ],
        )
        boss(0.127, 0.348, 0.238, 0.088, "Bronze")
    elif i == 8:
        cut("Gold", [(-0.533, 0.583), (0.533, 0.583), (0.47, -0.184), (0, -0.626), (-0.47, -0.184)])
        cut("Highlight", [(-0.429, 0.468), (0, 0.468), (0, -0.488), (-0.37, -0.136)], 0.244, 0.014)
        boss(0, 0.08, 0.305, 0.148)
    elif i == 10:
        oval("Garnet", 0, 0, 0.116, 0.643, 0.643, 0.031)
        ring("Gold", 0, 0, 0.635, 0.047, 0.171)
        cross("Ivory", 0, 0, 0.539)
    else:
        hand()


def button(i):
    if i == 8:
        oval("Cobalt", 0, 0, 0, 0.97, 0.722, 0.16)
        ring("Gold", 0, 0, 0.942, 0.047, 0.093, 0.746)
        ring("Highlight", 0, 0, 0.852, 0.011, 0.143, 0.747)
        ring("Gold", -0.283, 0, 0.233, 0.037, 0.217, 1.34)
        line("Gold", [(0.103, -0.354), (0.2, 0.337)], 0.037)
        line("Gold", [(0.522, 0.346), (0.153, 0.036), (0.554, -0.349)], 0.041)
    elif i in (3, 4):
        arrow(3 if i == 3 else 0, False)
    else:
        tile()
        strokes = {
            0: [[(-0.59, 0.029), (-0.198, -0.433), (0.58, 0.493)]],
            1: [[(-0.48, 0.48), (0.48, -0.48)], [(-0.48, -0.48), (0.48, 0.48)]],
            6: [[(-0.523, 0), (0.523, 0)]],
            7: [[(-0.523, 0), (0.523, 0)], [(0, -0.523), (0, 0.523)]],
        }
        if i in strokes:
            for path in strokes[i]:
                line("Oxide", path, 0.123, 0.169)
                line("Gold", path, 0.098, 0.233)
                line("Highlight", path, 0.03, 0.322)
                for x, y in path:
                    oval("Gold", x, y, 0.233, 0.098, 0.098, 0.098)


def arrow(direction, double, navigation=False):
    angle = (0, -math.pi / 2, math.pi / 2, math.pi)[direction]
    for j in range(2 if double else 1):
        for mat, scale, z in [
            ("Oxide", 1, 0.018),
            ("Gold", 0.919, 0.126),
            ("Highlight" if navigation else "Cobalt", 0.666, 0.224),
        ]:
            points = []
            for x, y in [(-0.94, 0.541), (0, -0.53), (0.94, 0.541), (0, 0.297)]:
                x *= scale
                y = y * scale * (0.87 if double else 1.47) + (0.476 - j * 0.952 if double else 0)
                points.append((math.cos(angle) * x - math.sin(angle) * y, math.cos(angle) * y + math.sin(angle) * x))
            cut(mat, points, z)
        cy = (0.476 - j * 0.952 if double else 0) - 0.09
        boss(-math.sin(angle) * cy, math.cos(angle) * cy, 0.286, 0.079, "Garnet")


def marker(i):
    if i == 8:
        line("Bronze", [(-0.79, -0.94), (-0.93, 0.79)], 0.065, 0.03)
        oval("Gold", -0.942, 0.852, 0.025, 0.094, 0.095, 0.093)
        xs = np.linspace(-0.875, 0.88, 96)
        u, v = np.meshgrid(xs, np.linspace(0, 1, 41))
        y = 0.70 - 1.02 * v + 0.107 * np.sin(4 * u)
        z = 0.07 + 0.13 * np.cos(4 * u) + 0.018 * np.sin(29 * v + 6 * u) * (u + 0.875)
        pts = np.stack([u, y, z], axis=2)
        mesh = bpy.data.meshes.new("Pennant")
        ids = np.arange(u.size).reshape(u.shape)[:-1, :-1].ravel()
        mesh.from_pydata(pts.reshape(-1, 3).tolist(), [], np.column_stack([ids, ids + 96, ids + 97, ids + 1]).tolist())
        mesh.materials.append(metal("Garnet"))
        mesh.polygons.foreach_set("use_smooth", np.ones(len(ids), dtype=bool))
        obj = bpy.data.objects.new("Red silk", mesh)
        bpy.context.collection.objects.link(obj)
        obj.modifiers.new("Hem", "SOLIDIFY").thickness = 0.01
        wires("Gold braid", "Gold", [pts[0], pts[-1], pts[:, -1]], 0.022)
        return
    if i == 9:
        for s in [-1, 1]:
            cut(
                "Silver",
                [
                    (s * x, y)
                    for x, y in [(-0.52, -0.57), (-0.62, -0.456), (0.63, 0.832), (0.94, 0.963), (0.785, 0.632)]
                ],
                0.13 + 0.1 * s,
            )
            line("Bronze", [(-s * 0.916, -0.916), (-s * 0.55, -0.55)], 0.075, 0.189)
            line("Gold", [(-s * 0.829, -0.38), (-s * 0.381, -0.829)], 0.052, 0.321)
            boss(-s * 0.595, -0.595, 0.35, 0.084, "Garnet")
        return
    gem = ["Garnet", "Jade", "Cobalt", "Highlight", "Amethyst", "Ivory", "Oxide", "Turquoise"][i]
    oval(gem, 0, 0, 0, 0.963, 0.963, 0.58)
    ring("Gold", 0, 0, 0.952, 0.031, 0.089)
    ring("Highlight", 0, 0, 0.893, 0.011, 0.22)


def token(i):
    if i == 0:
        ring("Gold", -0.346, 0.318, 0.521, 0.078)
        ring("Gold", 0.346, -0.318, 0.521, 0.078, 0.28)
        for x, y in [(-0.346, 0.318), (0.346, -0.318)]:
            ring("Highlight", x, y, 0.521, 0.012, 0.337 if x > 0 else 0.299)
    elif i == 1:
        cut(
            "Silver",
            [
                (-0.874, 0.484),
                (-0.132, 0.484),
                (-0.132, 0.951),
                (0.132, 0.951),
                (0.132, 0.484),
                (0.874, 0.484),
                (0.874, 0.18),
                (0.132, 0.18),
                (0.132, -0.949),
                (-0.132, -0.949),
                (-0.132, 0.18),
                (-0.874, 0.18),
            ],
        )
        line("Gold", [(0, 0.854), (0, -0.871)], 0.031)
        line("Gold", [(-0.784, 0.332), (0.784, 0.332)], 0.031)
        boss(0, 0.332, 0.259, 0.172, "Cobalt")
    elif i == 2:
        coords = [
            (-0.23, 0.612),
            (-0.52, 0.948),
            (0.52, 0.948),
            (0.23, 0.612),
            (0.925, 0.81),
            (0.925, -0.101),
            (0.24, 0.085),
            (0.47, -0.935),
            (-0.47, -0.935),
            (-0.24, 0.085),
            (-0.925, -0.101),
            (-0.925, 0.81),
        ]
        cut("Gold", coords)
        line("Bronze", [(x * 0.875, 0.34 + (y - 0.34) * 0.86) for x, y in coords], 0.021, 0.235, True)
        boss(0, 0.343, 0.252, 0.325, "Garnet")
    elif i == 3:
        ring("Silver", 0, 0.343, 0.499, 0.116, 0.094)
        bar("Lock", metal("Silver"), (0, -0.322, 0.222), (1.75, 1.218, 0.324), 0.13)
        for s in [-1, 1]:
            for t in [-1, 1]:
                boss(0.704 * s, -0.322 + 0.41 * t, 0.387, 0.078, "Gold", 6)
        oval("Oxide", 0, -0.219, 0.385, 0.225, 0.213, 0.026)
        cut("Oxide", [(-0.08, -0.31), (0.08, -0.31), (0.18, -0.678), (-0.18, -0.678)], 0.391, 0.009)
    elif i == 4:
        t = np.linspace(0, TAU, 150, endpoint=False)
        x = 0.057 * 16 * np.sin(t) ** 3 + 0.055 * np.sin(t)
        y = 0.060 * (13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)) + 0.133
        cut("Garnet", list(zip(x, y)), 0.135, 0.015)
        line("Gold", list(zip(x * 0.946, y * 0.946)), 0.02, 0.183, True)
        boss(0, 0, 0.26, 0.184, "Garnet")
    elif i in (5, 6):
        letter("i", "Gold" if i == 5 else "Silver", 1.8, 0.141)
    elif 7 <= i <= 10:
        wick = 0.355 - 0.253 * (i - 7)
        height = wick + 0.964
        bpy.ops.mesh.primitive_cylinder_add(
            vertices=96, radius=0.277, depth=height, location=(0, wick - height / 2, 0), rotation=(math.pi / 2, 0, 0)
        )
        finish("Wax column", metal("Ivory"), 0.024)
        for x, h in [(-0.19, 0.118), (-0.129, 0.196), (0.12, 0.085), (0.187, 0.16)]:
            oval("Ivory", x, wick - 0.43 * h, 0.21, 0.042, h, 0.065)
        line("Oxide", [(0, wick), (0, wick + 0.181)], 0.019)
        for radius, m, z in [(0.169, "Garnet", 0.11), (0.113, "Gold", 0.196), (0.059, "Ivory", 0.257)]:
            points = [
                (x * radius, wick + 0.304 + y * radius * 1.47)
                for x, y in [
                    (0, 1.07),
                    (0.68, 0.081),
                    (0.69, -0.5),
                    (0.42, -0.84),
                    (0, -0.95),
                    (-0.45, -0.78),
                    (-0.76, -0.41),
                    (-0.68, 0.15),
                ]
            ]
            cut(m, points, z, 0.018)
    elif i == 11:
        oval("Cobalt", 0, 0, 0, 0.952, 0.952, 0.134)
        ring("Silver", 0, 0, 0.938, 0.041)
        for j in [-1, 0, 1]:
            ring("Silver", 0, 0.381 * j, 0.761 if j else 0.915, 0.014, 0.151, 0.192)
        for s in [-1, 1]:
            line("Garnet", [(-0.689, 0.649 * s), (0.689, -0.649 * s)], 0.102, 0.268)


def seal(i):
    # Twin fabric tails, crimped red wax and an embossed face.
    for s in [-1, 1]:
        x = 0.182 * s
        poly = [(x - 0.168, 0.232), (x + 0.168, 0.232), (x + 0.14, -0.938), (x, -0.788), (x - 0.144, -0.954)]
        cut("Ivory", poly, -0.067, 0.007)
        cut("Cobalt" if i else "Garnet", [(x + (u - x) * 0.61, v + 0.011) for u, v in poly], 0.012, 0.006)
        for side in [-1, 1]:
            line("Gold", [(x + side * 0.109, 0), (x + side * 0.087, -0.84)], 0.006, 0.06)
    a = np.arange(224) * TAU / 224
    r = 0.465 + 0.018 * np.sin(13 * a) + 0.009 * np.cos(8 * a)
    cut("Wax", list(zip(r * np.cos(a), 0.447 + r * np.sin(a))), 0.129, 0.022)
    ring("Wax", 0, 0.447, 0.394, 0.052, 0.183)
    ring("Garnet", 0, 0.447, 0.337, 0.012, 0.198)
    for k in range(40):
        t = k * TAU / 40
        oval("Wax", 0.299 * math.cos(t), 0.447 + 0.299 * math.sin(t), 0.2, 0.015, 0.015, 0.016)
    if i:
        for s in [-1, 1]:
            line("Wax", [(s * 0.202, 0.53), (s * 0.131, 0.612), (0, 0.485), (0, 0.238)], 0.029, 0.223)
        line("Wax", [(-0.158, 0.392), (0.158, 0.392)], 0.022, 0.222)
    else:
        for k in range(8):
            t = k * TAU / 8
            ring("Wax", 0.115 * math.cos(t), 0.447 + 0.115 * math.sin(t), 0.086, 0.017, 0.216)
        oval("Wax", 0, 0.447, 0.235, 0.071, 0.071, 0.039)


def render(out, bank, i, edge):
    folder = out / bank
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{bank}_{i}.png"
    if path.exists() or path.with_suffix(".blend").exists():
        raise FileExistsError(path)
    scene = stage(edge)
    scene.eevee.taa_render_samples = 3
    if bank == "_INFOPANEL_SYMBOLE":
        info(i)
    elif bank in ("_SPIELERINFOS", "_INFOZEICHEN"):
        token(i if bank == "_SPIELERINFOS" else 5)
    elif bank == "_SIEGEL":
        seal(i)
    elif bank == "_ANTIPP":
        arrow(i // 2, i % 2 == 0, True)
    elif bank == "_PANEL_KARTE_SYMBOLS":
        marker(i)
    elif bank == "_SYSTEM_ICONS":
        button(i)
    elif bank == "_AUSWAHL":
        button(i + 2)
    else:
        raise ValueError(bank)
    assert scene.camera and any(ob.type in {"MESH", "CURVE", "FONT"} for ob in scene.objects), path
    scene.render.filepath = "//frames/" + path.stem
    bpy.ops.wm.save_as_mainfile(filepath=str(path.with_suffix(".blend")), compress=True)
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    dest, size, *sources = sys.argv[sys.argv.index("--") + 1 :]
    for src in sources:
        file = Path(src)
        render(Path(dest).resolve(), file.parent.name, int(file.stem.split("_")[-1]), int(size))
