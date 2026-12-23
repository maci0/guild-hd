"""Metalwork and binding details in the orthographic camera plane of blender_cast."""

import math

import bpy
import numpy as np
from blender_sprites import surface

TAU = math.tau


def metal(name):
    if mat := bpy.data.materials.get(name):
        return mat
    low, high, metallic, rough = {
        "Jade": ((0.004, 0.069, 0.023), (0.072, 0.67, 0.12), 0.17, 0.22),
        "Amethyst": ((0.057, 0.002, 0.064), (0.73, 0.017, 0.63), 0.24, 0.21),
        "Turquoise": ((0.001, 0.082, 0.079), (0.043, 0.82, 0.69), 0.19, 0.23),
        "Ivory": ((0.59, 0.416, 0.202), (0.99, 0.93, 0.74), 0.02, 0.42),
        "Wax": ((0.16, 0.001, 0.001), (0.62, 0.005, 0.002), 0.02, 0.38),
        "Gold": ((0.29, 0.087, 0.011), (0.99, 0.65, 0.19), 0.76, 0.28),
        "Highlight": ((0.56, 0.28, 0.053), (1, 0.88, 0.46), 0.59, 0.31),
        "Bronze": ((0.061, 0.013, 0.004), (0.36, 0.11, 0.022), 0.67, 0.39),
        "Oxide": ((0.007, 0.004, 0.004), (0.059, 0.018, 0.006), 0.36, 0.54),
        "Cobalt": ((0.001, 0.007, 0.031), (0.013, 0.169, 0.46), 0.27, 0.16),
        "Garnet": ((0.067, 0.001, 0.002), (0.67, 0.01, 0.011), 0.32, 0.18),
        "Silver": ((0.26, 0.239, 0.203), (0.88, 0.84, 0.72), 0.73, 0.29),
    }[name]
    mat = surface(name, low, high, metallic, rough, 86 if metallic > 0.5 else 12)
    tree = mat.node_tree
    tree.nodes["Bump"].inputs["Distance"].default_value = 0.00045
    if name in {"Cobalt", "Garnet"}:
        tree.nodes["Principled BSDF"].inputs["Coat Weight"].default_value = 0.65
    return mat


def wires(name, material, paths, r, loop=False):
    data = bpy.data.curves.new(name, "CURVE")
    data.dimensions = "3D"
    data.bevel_depth = r
    data.bevel_resolution = 3
    data.use_fill_caps = True
    for path in paths:
        pts = np.asarray(path)
        spline = data.splines.new("POLY")
        spline.points.add(len(pts) - 1)
        spline.points.foreach_set("co", np.column_stack([pts, np.ones(len(pts))]).astype(np.float32).ravel())
        spline.use_cyclic_u = loop
    ob = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(ob)
    data.materials.append(metal(material))
    return ob


def circle(x, y, z, r, count=96):
    a = np.arange(count) * TAU / count
    return np.column_stack((x + r * np.cos(a), y + r * np.sin(a), np.full(count, z)))


def boss(x, y, z, r, stone="Cobalt", petals=8):
    # Concentric lathe profiles for a stepped setting, openwork petals and a polished stone.
    rings = [
        (0, -0.06),
        (0.94, -0.06),
        (1, 0),
        (0.987, 0.07),
        (0.92, 0.105),
        (0.88, 0.14),
        (0.83, 0.115),
        (0.8, 0.065),
        (0.55, 0.075),
        (0.53, 0.15),
        (0.49, 0.2),
        (0.416, 0.2),
        (0.395, 0.148),
    ]
    rings.extend((0.398 * math.cos(t), 0.15 + 0.26 * math.sin(t)) for t in np.linspace(0, math.pi / 2, 16))
    n = 96
    vertices = np.concatenate([circle(x, y, z + r * h, r * w, n) for w, h in rings])
    i = np.arange(n * (len(rings) - 1))
    j = i + 1 - (i % n == n - 1) * n
    mesh = bpy.data.meshes.new("Turned socket")
    mesh.from_pydata(vertices.tolist(), [], np.column_stack((i, j, j + n, i + n)).tolist())
    mesh.polygons.foreach_set("use_smooth", np.ones(len(i), dtype=bool))
    for name in ["Oxide", "Bronze", "Gold", "Highlight", stone]:
        mesh.materials.append(metal(name))
    bands = [0, 0, 1, 2, 3, 2, 1, 0, 1, 2, 3, 0, 1] + [4] * 15
    assert len(bands) == len(rings) - 1
    mesh.polygons.foreach_set("material_index", np.repeat(bands, n).astype(np.int32))
    bpy.context.collection.objects.link(bpy.data.objects.new("Cabochon", mesh))
    t = np.arange(28) * TAU / 28
    paths = []
    for k in range(petals):
        a = TAU * k / petals + 0.42 * np.sin(t) * math.pi / petals
        d = r * (0.671 + 0.14 * np.cos(t))
        paths.append(np.column_stack([x + d * np.cos(a), y + d * np.sin(a), z + r * (0.127 + 0.02 * np.cos(t))]))
    wires("Petal settings", "Highlight", paths, 0.032 * r, True)


def rule(x, y, z, width, height, cut):
    return [
        (x + i, y + j, z)
        for i, j in [
            (-width + cut, height),
            (width - cut, height),
            (width, height - cut),
            (width, -height + cut),
            (width - cut, -height),
            (-width + cut, -height),
            (-width, -height + cut),
            (-width, height - cut),
        ]
    ]


def plan(w, h):
    for inset, gauge, material in [(0.013, 0.0046, "Oxide"), (0.014, 0.0023, "Gold"), (0.023, 0.00125, "Bronze")]:
        wires("Mitred binding", material, [rule(0, 0, 0.012, w - inset, h - inset, 0.226 - inset * 0.6)], gauge, True)
    ticks = []
    for s in [-1, 1]:
        for i in range(-28, 29):
            d = 0.012 if i % 5 == 0 else 0.006
            ticks.append([(0.024 * i, s * (h - 0.016), 0.014), (0.024 * i, s * (h - 0.016 - d), 0.014)])
            ticks.append([(s * (w - 0.016), 0.024 * i, 0.014), (s * (w - 0.016 - d), 0.024 * i, 0.014)])
        for t in [-1, 1]:
            x, y = s * (w - 0.148), t * (h - 0.148)
            boss(x, y, 0.014, 0.025, "Bronze")
            wires(
                "Survey marks",
                "Bronze",
                [[(x + 0.032 * s, y - 0.032 * t, 0.012), (x - 0.032 * s, y + 0.032 * t, 0.012)]],
                0.0011,
            )
    wires("Graduations", "Bronze", ticks, 0.00084)


def shape(bank, u, v, rgba, height):
    # Separate depth of the backing, stamped ornament and rolled rim.
    red, green, blue, _ = rgba.transpose(2, 0, 1)
    if bank == "GroundPlans":
        d = np.minimum.reduce([u, 1 - u, v, 1 - v])
        return (
            0.48 * height
            + 0.16 * np.cos(2 * math.pi * u) * np.cos(2 * math.pi * v)
            + 0.64 * np.exp(-(((d - 0.009) / 0.005) ** 2))
        )
    if bank == "_PERGAMENT_ROLLE":
        return height + 2.25 * np.sqrt(np.maximum(0, 1 - ((v - 0.5) * 2.6) ** 2))
    if bank.startswith("_BUCH"):
        return height + 1.5 * np.sin(2 * math.pi * u) ** 2 + 0.38 * np.cos(6 * math.pi * u)
    if bank.startswith("_PERGAMENT"):
        return height + 0.75 * np.cos(2 * math.pi * v)
    if bank == "_POKERKARTEN":
        saturation = np.maximum.reduce((red, green, blue)) - np.minimum.reduce((red, green, blue))
        return 0.52 * height + np.clip((saturation - 0.23) * 2.1, 0, 1) * 0.6 + 0.41 * (1 - red)
    if bank.startswith(("_SLIDER", "_ZUSTANDSBALKEN", "_BUTTON")):
        transverse = v if v.shape[1] >= v.shape[0] else u
        arc = np.maximum(0, 1 - ((transverse - 0.5) * 2.4) ** 2)
        return 0.62 * height + 0.71 * arc + 0.16 * blue
    if bank == "_F_TASTEN":
        rim = np.maximum(abs(u - 0.566) / 0.356, abs(v - 0.554) / 0.36)
        return height * 0.45 + 1.8 * np.clip((1 - rim) * 10, 0, 1)
    if bank == "_BERUFSWAPPEN":
        # Separate the lighter emblems from the planks underneath.
        return 0.72 * height + 1.48 * np.clip((height - 0.24) * 4, 0, 1)
    if bank == "_EVENTBUTTONS":
        return 0.65 * np.clip((height - 0.21) * 4, 0, 1) + 0.55 * (1 - np.square(np.square(2 * u - 1))) * (
            1 - np.square(np.square(2 * v - 1))
        )
    if bank.startswith("_ROUTE"):
        return 0.6 * height + np.clip(1 - ((2 * u - 1) ** 2 + (2 * v - 1) ** 2), 0, 1)
    return height


def decorate(src, w, h):
    bank = src.parent.name
    if bank == "GroundPlans":
        plan(w, h)
    elif bank.startswith(("_BUCH", "_PERGAMENT", "_POKERKARTEN")):
        binding(bank, int(src.stem.split("_")[-1]), w, h)
    else:
        i = int(src.stem.split("_")[-1])
        if bank.startswith(("_SLIDER", "_ZUSTANDSBALKEN")):
            gauge(bank, i, w, h)
        elif bank.startswith("_WIN_BORDER"):
            border(bank, i, w, h)
        elif bank.startswith("_BUTTON_"):
            button(bank, i, w, h)
        elif bank in ("_BERUFSWAPPEN", "_EVENTBUTTONS"):
            badge(bank)
        else:
            fittings(bank, i, w, h)


def braid(start, end, width, z, count, metal_name="Gold"):
    along = np.asarray(end) - start
    side = np.array([-along[1], along[0]]) / np.linalg.norm(along)
    t = np.linspace(0, 1, count * 28 + 1)
    angle = t * TAU * count
    lines = []
    for phase in [0, math.pi]:
        xy = start + t[:, None] * along + width * 0.61 * np.sin(angle + phase)[:, None] * side
        lines.append(np.column_stack((xy, z + width * 0.15 * np.cos(angle + phase))))
    wires("Interlaced wire", metal_name, lines, 0.145 * width)
    straight = []
    for sign in (-1, 1):
        xy = np.array([start, end]) + sign * side * width
        straight.append(np.column_stack((xy, [z, z])))
    wires("Gilt margins", "Highlight", straight, 0.10 * width)


def rose(x, y, z, r, petals=12, inner=0.37):
    t = np.linspace(0, TAU, petals * 48, endpoint=False)
    paths = []
    for phase in [0, math.pi]:
        a = (0.5 * (1 + inner) + (0.46 - 0.5 * inner) * np.cos(t * petals + phase)) * r
        paths.append(
            np.column_stack([x + a * np.cos(t), y + a * np.sin(t), z + 0.015 * r * np.sin(t * petals + phase)])
        )
    wires("Pierced rose", "Gold", paths, 0.013 * r, True)
    wires(
        "Rosette rim",
        "Highlight",
        [circle(x, y, z, r * b, 160) for b in (inner, inner + 0.03, 0.99, 1.035)],
        0.009 * r,
        True,
    )


def card(i, w):
    for s in [-1, 1]:
        braid((s * (w - 0.026), -0.92), (s * (w - 0.026), 0.92), 0.013, 0.012, 44)
        braid((-0.59, s * 0.974), (0.59, s * 0.974), 0.013, 0.012, 28)
        for t in [-1, 1]:
            boss(0.607 * s, 0.94 * t, 0.011, 0.032, "Garnet" if i % 4 in (0, 3) else "Cobalt")
        if i < 24:
            leaves = []
            for j in range(-2, 3):
                y = j * 0.212
                a = np.linspace(0, TAU, 48, endpoint=False)
                for sign in [-1, 1]:
                    leaves.append(
                        np.column_stack(
                            [
                                s * (0.518 + 0.026 * np.cos(a) + 0.022 * sign * np.sin(a)),
                                y + sign * 0.068 + 0.055 * np.sin(a),
                                0.011 + 0.001 * np.cos(a),
                            ]
                        )
                    )
                boss(s * 0.518, y, 0.012, 0.024, "Garnet" if i % 4 in (0, 3) else "Cobalt", 6)
            wires("Vine tendrils", "Gold", leaves, 0.0021, True)
    if i == 24:
        rose(0, 0, 0.014, 0.528, 23)
        boss(0, 0, 0.018, 0.23, "Cobalt", 16)
        for s in [-1, 1]:
            for t in [-1, 1]:
                boss(s * 0.4375, t * 0.771, 0.015, 0.099)
    elif i >= 20:
        rose(0, 0, 0.014, 0.41, 16, 0.713)


def binding(bank, i, w, h):
    if bank == "_POKERKARTEN":
        card(i, w)
    elif bank == "_BUCH":
        for s in [-1, 1]:
            for t in [-1, 1]:
                boss(0.946 * s, 0.704 * t, 0.014, 0.036)
                boss(0.947 * s, 0.242 * t, 0.013, 0.021, "Garnet")
                braid((s * 0.127, t * 0.722), (s * 0.855, t * 0.722), 0.008, 0.012, 24)
    elif bank == "_PERGAMENT_ROLLE":
        for s in [-1, 1]:
            boss(s * 0.931, 0, 0.022, 0.012, "Garnet")
            for k in range(7):
                a = TAU * (i / 12 + k / 7) + 0.13
                if math.cos(a) > 0.28:
                    boss(s * 0.8716, -0.102 * math.sin(a), 0.024, 0.009 * math.cos(a), "Cobalt")
            braid((s * 0.814, -0.048), (s * 0.814, 0.048), 0.004, 0.023, 7)


def track(w, h, x=0, y=0, vertical=False, open_centre=False):
    def point(a, b):
        if vertical:
            return (x + b, y + a)
        return (x + a, y + b)

    for s in (-1, 1):
        start = point(-w, s * h * 0.893)
        end = point(w, s * h * 0.893)
        braid(start, end, 0.068 * h, 0.019, max(3, round(4 * w / h)))
    if open_centre:
        return
    # Two contra-rotating strands along the edges of the enamel channel.
    angle = np.linspace(0, TAU * round(2 * w / h), max(80, round(54 * w / h)))
    for s in (-1, 1):
        dx = np.linspace(-w, w, len(angle))
        dy = s * h * (0.645 + 0.079 * np.sin(angle))
        wires("Etched glass", "Highlight", [np.column_stack([*point(dx, dy), np.full(len(angle), 0.019)])], 0.008 * h)


def gauge(bank, i, w, h):
    if bank.startswith("_ZUSTANDSBALKEN"):
        if i in (0, 3):
            boss(0, 0, 0.044, 0.915, "Cobalt", 16)
        elif w > h:
            track(w, h)
        else:
            width = w * 5 / 6 if i == 1 else w
            track(h, width, w - width, 0, True)
    elif bank == "_SLIDER_INPUT":
        if i in (0, 1):
            x, y = 0.0625 * w, (h - 124 * w / 128) * (1 if i == 0 else -1)
            rose(x, y, 0.028, 0.817 * w, 18, 0.746)
        elif i == 2:
            track(h, w * 6 / 11, w * 5 / 11, 0, True)
        else:
            handle(w, h)
    elif bank == "_SLIDER_GOLD_WAAGERECHT" and i in (0, 5, 6, 7):
        size = {0: 544, 5: 536, 6: 280, 7: 272}[i]
        x, y = ((-1 + 384 / size) if i in (0, 6) else (1 - 368 / size)), h - 152 / size
        rose(x, y, 0.025, 122 / size, 20, 0.802)
        boss((-1 + 108 / size) * (1 if i in (0, 6) else -1), y, 0.022, 24 / size)
    elif i in (1, 2, 4):
        track(w, h, open_centre=i == 1 and bank.endswith("_SMALL"))
    elif bank.endswith(("_SMALL", "_LOADING")):
        boss(0, 0, 0.027, 0.67 * w)
        for s in (-1, 1):
            braid((0, s * 0.36), (0, s * 0.9), 0.18 * w, 0.02, 5)
    elif i == 3:
        if "_PLAYER_" in bank or bank == "_SLIDER_WAAGERECHT_BLACK":
            boss(0, 0, 0.081, 0.957, "Cobalt", 24)
        else:
            handle(w, h)
    else:
        side = 1 if i == 0 else -1
        start = 0.49 if bank == "_SLIDER_WAAGERECHT_BLACK" else 0
        width = w * (1 - start)
        x = side * (w - 0.64 * width)
        for dx in [-0.4, 0.4]:
            braid((x + dx * width, -0.835 * h), (x + dx * width, 0.835 * h), 0.041 * width, 0.027, 10, "Bronze")
        boss(x, 0, 0.039, 0.174 * width)
        for s in (-1, 1):
            boss(x, s * 0.574 * h, 0.027, 0.062 * width, "Garnet")


def handle(w, h):
    for s in (-1, 1):
        boss(s * 0.761 * w, 0, 0.025, h * 0.245)
        braid((-0.665 * w, s * 0.827 * h), (0.665 * w, s * 0.827 * h), 0.065 * h, 0.025, 17)
    for t in [-0.2, -0.1, 0, 0.1, 0.2]:
        wires("Finger grooves", "Gold", [[(t * h * 2, -0.4 * h, 0.024), (t * h * 2, 0.4 * h, 0.024)]], h * 0.014)


def border(bank, i, w, h):
    mat = "Bronze" if bank.endswith("_PERGA") else "Gold"
    if i < 4:
        s, t = 1 if i % 2 else -1, 1 if i < 2 else -1
        x, y = s * 0.671, t * 0.671
        braid((x, y), (-s, y), 0.113, 0.046, 7, mat)
        braid((x, y), (x, -t), 0.113, 0.046, 7, mat)
        boss(x, y, 0.064, 0.25, "Garnet" if mat == "Bronze" else "Cobalt")
    elif i < 9:
        y = 0 if i == 5 else -0.75
        braid((-w, y), (w, y), 0.116, 0.04, 8, mat)
    else:
        x = 0.75 if i == 13 else 0
        braid((x, -h), (x, h), 0.116, 0.04, 8, mat)


def button(bank, i, w, h):
    if i % 3 == 2:
        for s in [-1, 1]:
            braid((-w, s * 0.951 * h), (w, s * 0.951 * h), h * 0.021, 0.018, 32)
    elif bank == "_BUTTON_PULLDOWN" and i % 3 == 1:
        boss(0.12 * w, -0.547 * h, 0.026, 0.081 * h)
        for s in [-1, 1]:
            braid((-0.605 * w, s * 0.673 * h), (0.623 * w, s * 0.673 * h), h * 0.039, 0.021, 11)
    else:
        side = 1 if i % 3 == 1 else -1
        r = 0.13 if bank == "_BUTTON_RED" else 0.12
        x = side * (w - r * 0.83)
        boss(x, 0, 0.029, r * 0.8)
        for s in [-1, 1]:
            braid((x, s * 0.19), (x, s * 0.83), 0.032, 0.026, 6)


def surround(w, h, width, gem="Cobalt", clips=True):
    # Corner bosses are separate from the twisted border on each edge.
    for s in [-1, 1]:
        braid((-w + width, s * h), (w - width, s * h), width * 0.5, 0.052, max(3, round(w / width)))
        braid((s * w, -h + width), (s * w, h - width), width * 0.5, 0.052, max(3, round(h / width)))
        if clips:
            for t in [-1, 1]:
                boss(w * s, h * t, 0.063, width * 0.94, gem)


def fittings(bank, i, w, h):
    if bank == "_F_TASTEN":
        x, y = 19 / 144, 88 / 144
        boss(x, y, 0.09, 0.087, "Cobalt", 12)
        for s in [-1, 1]:
            braid((x + s * 0.145, y), (x + s * 0.425, y), 0.025, 0.076, 5)
            for t in [-1, 1]:
                boss(x + 0.55 * s, 0.119 + 0.56 * t, 0.077, 0.036, "Garnet", 6)
        braid((-0.36, -0.782), (0.62, -0.782), 0.042, 0.055, 12, "Bronze")
    elif bank.startswith("_ROUTE"):
        if bank == "_ROUTE_BLUE":
            rose(0, 0, 0.076, 0.951, 36, 0.834)
        else:
            wires("Silver edge", "Silver", [circle(0, 0, 0.066, 0.953, 160)], 0.013, True)
    elif bank.startswith("_HEADLINE"):
        direction = -1 if i else 1
        boss(-0.5278 * direction, 0, 0.056, 0.085, "Bronze" if "BLACK" in bank else "Garnet")
        boss(0.264 * direction, 0, 0.052, 0.059)
        braid((-0.32 * direction, 0), (0.166 * direction, 0), 0.014, 0.049, 8)
    elif bank == "_ORNAMENTS_BLACK":
        x = 0.64 if i % 2 else -0.64
        y = 0.64 if i < 2 else -0.64
        boss(x, y, 0.055, 0.119, "Bronze")
    elif bank in {"_HOLZ_RAHMEN", "_FORM_RAHMEN"}:
        form = bank == "_FORM_RAHMEN"
        if i < 4 or form and i in (6, 7):
            if form:
                pw, ph, dx, dy = (
                    (84, 29, 16.5, 14.5) if i >= 6 else (87 - 2 * (i % 2), 53 - 2 * (i // 2), 16.5, 21 if i < 2 else 19)
                )
            else:
                pw, ph, dx, dy = 85, 50, 17.5, 25
            x = w * (2 * dx / pw - 1) * (-1 if i % 2 else 1)
            y = h * (1 - 2 * dy / ph) * (-1 if i in (2, 3) else 1)
            boss(x, y, 0.065, 7.7 * w / pw, "Cobalt")
            boss(x + (-1 if i % 2 else 1) * 0.437, y, 0.052, 0.035, "Garnet", 6)
        elif w > h:
            for s in (-1, 1):
                braid((-w, h * 0.793 * s), (w, h * 0.793 * s), 0.044 * h, 0.035, round(5 * w / h))
        else:
            for s in (-1, 1):
                braid((w * 0.681 * s, -h), (w * 0.681 * s, h), 0.047 * w, 0.035, round(5 * h / w))
    elif bank == "_TOOL_TIP_BIG":
        if i == 0:
            braid((-0.81, 0.49), (0.81, 0.49), 0.003, 0.052, 58)
        elif i == 1:
            for dx in (-101, -40, 21, 84):
                boss(dx / 1536, 0, 0.054, h * 0.47, "Gold", 6)
        else:
            boss(-20 / 1536, 0, 0.055, h * 0.48, "Cobalt")
    elif bank == "_WIN_ICONS":
        if i in (8, 9):
            boss(-0.2 * w, 0.138 * h, 0.07, 0.48 * w, "Cobalt")
        elif i in (6, 7):
            for x in [-0.838, 0.84]:
                braid((x, -0.42), (x, 0.42), 0.044, 0.042, 7)
        else:
            surround(w * 0.911, h * 0.91, min(w, h) * 0.08, "Bronze" if i % 2 else "Gold")
    elif bank == "_TECHTREE_RAHMEN":
        surround(0.941, 0.941, 0.041, ["Cobalt", "Gold", "Garnet"][i])
    elif bank in ("_MAIN_MENU_RAHMEN", "_OPTIONS_RAHMEN"):
        width = 0.015 if bank.startswith("_MAIN") else 0.014
        surround(w - width, h - width, width * 0.81)
    else:
        raise ValueError(bank)


def badge(bank):
    if bank == "_BERUFSWAPPEN":
        for s in [-1, 1]:
            for t in [-1, 1]:
                wires(
                    "Chased corner",
                    "Silver",
                    [[(s * 0.963, t * 0.51, 0.068), (s * 0.963, t * 0.958, 0.068), (s * 0.51, t * 0.963, 0.068)]],
                    0.017,
                )
                wires(
                    "Inner moulding",
                    "Bronze",
                    [
                        [
                            (s * 0.91, t * 0.594, 0.062),
                            (s * 0.91, t * 0.84, 0.062),
                            (s * 0.84, t * 0.91, 0.062),
                            (s * 0.594, t * 0.91, 0.062),
                        ]
                    ],
                    0.018,
                )
                boss(0.856 * s, 0.856 * t, 0.080, 0.087, "Bronze", 10)
                for x, y in [(0.944, 0.56), (0.56, 0.944)]:
                    boss(s * x, t * y, 0.073, 0.034, "Gold", 6)
    elif bank == "_EVENTBUTTONS":
        surround(0.963, 0.963, 0.029, "Bronze")


def cornice(bank, w, h, rgba):
    """Find the uninterrupted part of each rail, leaving its interlocking ends free."""
    vertical = h > w
    alpha = rgba[..., 3].T if vertical else rgba[..., 3]
    ny, nx = alpha.shape
    rows = np.all(alpha[:, nx // 7 : -nx // 7] > 0.8, axis=1)
    runs = np.flatnonzero(np.diff(np.r_[False, rows, False])).reshape(-1, 2)
    if not len(runs):
        return
    lo, hi = max(runs, key=lambda pair: pair[1] - pair[0])
    if hi - lo < 6:
        return
    scale = min(w, h)
    centre = (lo + hi - ny) * scale / ny
    r = min(0.077, (hi - lo) * scale / ny)

    def point(x, y):
        return (centre + r * y, x) if vertical else (x, centre + r * y)

    gem = (
        "Jade"
        if bank.endswith(("APOTHEKE", "KNEIPE"))
        else "Garnet" if bank.endswith(("WOHNSITZ", "GELDLEIHE")) else "Cobalt"
    )
    for side in (-1, 1):
        start, end = point(-0.68, 0.72 * side), point(0.68, 0.72 * side)
        braid(start, end, r * 0.094, 0.027, round(1.4 / r))
        wires("Reeded brass", "Bronze", [[(*point(x, 0.54 * side), 0.026) for x in (-0.68, 0.68)]], r * 0.026)
        for x in (-0.68, 0.68):
            boss(*point(x, 0.66 * side), 0.028, r * 0.21, gem)
    if bank.startswith("_RAHMEN_KARTE"):
        return
    # Paired scrolls terminate before the window title.
    t = np.linspace(0, 1, 144)
    angle = t * TAU * 1.65
    scrolls = []
    for side in (-1, 1):
        for sign in (-1, 1):
            for i in range(3):
                x = 0.68 - (i + 1) * 0.88 * r
                scrolls.append(
                    [
                        (*point(side * (x + dx * r), sign * (0.215 + dy)), 0.027)
                        for dx, dy in zip(0.43 * (1 - t) * np.sin(angle), 0.31 * (1 - t) * np.cos(angle))
                    ]
                )
    wires("Engraved volutes", "Gold", scrolls, r * 0.023)
