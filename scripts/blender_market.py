"""Modeled furniture, vessels, stationery and trade goods for inventory scenes."""

import math

import bpy
import numpy as np
from blender_emblems import line, oval, ring
from blender_inlay import boss, metal, rose, rule, wires
from blender_sprites import bar, finish, surface
from blender_workshop import glaze, hoop, material, tablet, tilt, turn


def plinth(mat="Oak", r=1.13, y=-0.96):
    turn(
        "Base",
        material(mat),
        [(0.001, y - 0.13), (0.94 * r, y - 0.13), (r, y - 0.069), (r, y - 0.018), (0.97 * r, y), (0.001, y)],
    )
    hoop("Bronze", r, y - 0.05, 0.012)
    for k in range(-3, 4):
        z = r * k * 0.246
        end = math.sqrt((0.97 * r) ** 2 - z * z)
        wires("Board joint", "Oxide", [[(-end, y + 0.001, z), (end, y + 0.001, z)]], 0.004)


def oak():
    return surface("Quarter sawn oak", (0.023, 0.005, 0.001), (0.38, 0.092, 0.015), 0.039, 0.49, 41, (0.07, 1, 1))


def upright():
    return surface("Upright grain", (0.056, 0.014, 0.004), (0.59, 0.219, 0.052), 0.04, 0.46, 73, (1, 0.041, 1))


def cooper(i):
    closed = i in {163, 215, 299, 305, 336, 601}
    h = 1.81 if closed else 0.87 if i in (120, 597) else 1.37
    r = 0.678 if closed else 0.898 if i in (120, 597) else 0.63
    wood = material("Pewter") if i == 159 else upright()
    if i == 597:
        bar("Trough", wood, (0, -0.153, 0), (1.43, 0.734, 1.31), 0.036)
        bar("Water", glaze("Water", (0.082, 0.211, 0.523)), (0, 0.221, 0), (1.38, 0.015, 1.266), 0.004)
        for y in [-0.436, 0.119]:
            bar("Band", metal("Oxide"), (0, y, 0), (1.486, 0.115, 1.369), 0.011)
        for x in [-0.708, 0.708]:
            bar("Support", wood, (x, 0.342, -0.571), (0.107, 1.676, 0.106), 0.016)
        bar("Spindle", metal("Silver"), (0, 1.071, -0.571), (1.66, 0.083, 0.081), 0.032)
        plinth(y=-0.523)
        tilt(26, -27, 0)
        return
    # Individually jointed staves with a slight belly between the hoops.
    n = 22

    def radius(t):
        return r * (0.866 + 0.134 * math.sin(math.pi * t) if closed else 0.841 + 0.159 * t)

    for j in range(n):
        a = np.linspace(j + 0.014, j + 0.986, 10) * math.tau / n
        t = np.linspace(0, 1, 27)
        profile = [(radius(v), v) for v in t] + [(radius(v) - 0.061, v) for v in t[::-1]]
        cols = len(a)
        pts = [(rr * math.cos(b), v * h - h / 2, -rr * math.sin(b)) for rr, v in profile for b in a]
        faces = []
        for k in range(len(profile)):
            d = k * cols
            e = (k + 1) % len(profile) * cols
            faces.extend((d + m, d + m + 1, e + m + 1, e + m) for m in range(cols - 1))
        mesh = bpy.data.meshes.new("Stave")
        mesh.from_pydata(pts, [], faces)
        mesh.materials.append(wood)
        ob = bpy.data.objects.new("Stave", mesh)
        bpy.context.collection.objects.link(ob)
        bevel = ob.modifiers.new("Eased rims", "BEVEL")
        bevel.width = 0.003
        bevel.segments = 3
    for v in [0.063, 0.264, 0.735, 0.937] if closed else [0.09, 0.91]:
        rr = radius(v)
        y = (v - 0.5) * h
        turn(
            "Iron hoop",
            metal("Oxide"),
            [(rr - 0.015, y - 0.056), (rr + 0.016, y - 0.056), (rr + 0.016, y + 0.056), (rr - 0.015, y + 0.056)],
        )
        for sign in (-1, 1):
            hoop("Bronze", rr + 0.019, y + 0.048 * sign, 0.008)
        for a in np.arange(8) * math.pi / 4:
            oval("Silver", math.cos(a) * (rr + 0.017), y, math.sin(a) * (rr + 0.017), 0.022, 0.022, 0.022)
    if closed:
        cap = radius(1) - 0.055
        turn("Head", oak(), [(cap, h * 0.45), (cap, h * 0.479), (0.001, h * 0.479)])
        for z in np.linspace(-0.75 * cap, 0.75 * cap, 6):
            x = math.sqrt(cap**2 - z * z)
            wires("Joint", "Oxide", [[(-x, h * 0.48, z), (x, h * 0.48, z)]], 0.005)
        if i in (215, 305, 336, 601):
            if i in (215, 601):
                oval("Ivory", 0, 0.019, r, 0.159, 0.178, 0.026)
                for s in (-1, 1):
                    oval("Oxide", 0.061 * s, 0.05, r + 0.03, 0.041, 0.043, 0.016)
                    line("Ivory", [(s * 0.198, -0.329), (-s * 0.198, -0.139)], 0.021, r)
            elif i == 305:
                for x in [-0.235, 0, 0.235]:
                    for s in (-1, 1):
                        line("Ivory", [(x + s * 0.096, 0.169), (x - s * 0.096, -0.184)], 0.023, r)
            else:
                boss(0, 0, r, 0.307, "Garnet")
    else:
        water = glaze("Water", (0.142, 0.496, 0.598) if i != 138 else (0.83, 0.456, 0.123))
        t = 0.62
        turn("Liquid", water, [(radius(t) - 0.045, (t - 0.5) * h), (0.001, (t - 0.5) * h)])
        for rr in [0.16, 0.23, 0.31]:
            hoop("Silver", rr, (t - 0.5) * h, 0.003)
        if i in (159, 138):
            a = np.linspace(0, math.pi, 150)
            wires(
                "Bail",
                "Silver",
                [np.column_stack((r * 1.054 * np.cos(a), h * 0.367 + 0.697 * np.sin(a), 0.158 * np.sin(a)))],
                0.024,
            )
            bar("Grip", wood, (0, h * 0.367 + 0.69, 0.155), (0.349, 0.079, 0.083), 0.037)
    if i in (120, 138, 159, 163, 597):
        plinth(y=-h * 0.5)
    if i == 138:
        bar("Glue brush", material("Oak"), (0.171, 0.531, 0.121), (0.117, 1.251, 0.076), 0.034).rotation_euler.z = (
            -0.283
        )
    if i == 163:
        bar("Spout", material("Oak"), (0, -0.451, 0.971), (0.194, 0.167, 1.034), 0.027)
    if i == 601:
        ring("Gold", 0, -0.041, 0.305, 0.026, r)
        line("Gold", [(-0.123, 0.191), (0, 0.289), (0.133, 0.191)], 0.027, r)
    if i == 299:
        turn(
            "Table top", oak(), [(0.001, h * 0.5), (0.794, h * 0.5), (0.809, h * 0.5 + 0.079), (0.001, h * 0.5 + 0.079)]
        )
        hoop("Gold", 0.804, h * 0.5 + 0.07, 0.015)
    tilt(23 if closed else 31, 6, 0)


def joinery(i):
    mat = oak()
    post = upright()
    if i == 158:
        for s in (-1, 1):
            bar("Stringer", post, (s * 0.432, 0, 0), (0.087, 3.146, 0.118), 0.016)
        for y in np.linspace(-1.31, 1.31, 8):
            bar("Tread", mat, (0, y, 0.022), (0.855, 0.069, 0.092), 0.017)
            for s in (-1, 1):
                oval("Bronze", s * 0.431, y, 0.056, 0.019, 0.019, 0.012)
        tilt(11, -14, -4)
        return
    if i in (89, 184, 304):
        for s in (-1, 1):
            bar("Side", post, (s * 0.972, 0, 0), (0.092, 2.453, 0.497), 0.017)
            for t in (-1, 1):
                bar("Foot", post, (s * 0.938, -1.28, t * 0.156), (0.137, 0.186, 0.161), 0.017)
        bar("Back", post, (0, 0, -0.237), (1.866, 2.421, 0.032), 0.008)
        for j in range(5):
            y = j * 0.593 - 1.181
            bar("Shelf", mat, (0, y, 0), (2.12 if j in (0, 4) else 1.983, 0.079, 0.557), 0.017)
            bar("Dentil", metal("Bronze"), (0, y, 0.278), (1.99, 0.014, 0.019), 0.004)
            if j == 4 or i == 89:
                continue
            if i == 184:
                for k in range(13 - (j % 3) * 2):
                    height = 0.361 + 0.118 * math.cos(k * 51 + j * 71)
                    x = -0.853 + k * 0.141
                    cover = ["Oxide", "Garnet", "Bronze", "Cobalt", "Jade"][(k + j * 3) % 5]
                    bar("Binding", metal(cover), (x, y + 0.04 + height / 2, 0.063), (0.131, height, 0.336), 0.021)
                    for t in [0.086, height - 0.023]:
                        bar("Spine band", metal("Gold"), (x, y + t, 0.234), (0.12, 0.008, 0.011), 0.003)
            else:
                for x in np.linspace(-0.804, 0.804, 6):
                    turn(
                        "Wine",
                        metal("Jade"),
                        [(0.125, 0), (0.125, 0.26), (0.049, 0.327), (0.041, 0.434), (0.001, 0.441)],
                        (x, y + 0.04, 0),
                        48,
                    )
                    bar("Label", material("Paper"), (x, y + 0.164, 0.124), (0.148, 0.101, 0.012), 0.004)
        tilt(8, -21 if i != 304 else 17, 0)
        return
    seat = i in (168, 234, 235, 295, 645, 648)
    bench = i in (234, 235, 645, 648)
    w = 1.978 if bench else 0.849 if seat else 2.65 if i == 292 else 2.179
    depth = 0.698 if seat else 1.004
    height = 0.764 if seat else 0.977
    for s in (-1, 1):
        for t in (-1, 1):
            x, z = (w / 2 - 0.117) * s, (depth / 2 - 0.095) * t
            turn(
                "Turned leg",
                post,
                [
                    (0.053, -height),
                    (0.081, -height + 0.049),
                    (0.044, -height + 0.128),
                    (0.061, -0.31),
                    (0.087, -0.227),
                    (0.052, -0.173),
                    (0.074, 0),
                ],
                (x, 0, z),
                64,
            )
            turn("Collar", metal("Bronze"), [(0.068, -0.316), (0.069, -0.269)], (x, 0, z), 64)
        bar("Skirt", mat, (0, -0.109, (depth / 2 - 0.093) * s), (w - 0.163, 0.155, 0.06), 0.019)
        bar("Apron", mat, ((w / 2 - 0.109) * s, -0.105, 0), (0.092, 0.146, depth - 0.133), 0.015)
    for j in range(5):
        bar("Board", mat, (0, 0.01, (j - 2) * depth / 5), (w, 0.101, depth * 0.195), 0.018)
    if i in (168, 235, 295, 648):
        bar("Leather seat", metal("Garnet"), (0, 0.091, 0), (w - 0.055, 0.135, depth - 0.049), 0.064)
        for x in np.linspace(-w * 0.43, w * 0.43, 12):
            oval("Gold", x, 0.084, depth * 0.5 - 0.024, 0.011, 0.011, 0.011)
    if seat and i not in (168, 645, 648):
        for s in (-1, 1):
            x = (w / 2 - 0.089) * s
            bar("Back post", post, (x, 0.437, -0.318), (0.111, 0.951, 0.098), 0.014)
            oval("Bronze", x, 0.92, -0.318, 0.062, 0.087, 0.062)
        bar("Back", metal("Garnet") if i != 234 else mat, (0, 0.638, -0.31), (w - 0.1, 0.451, 0.098), 0.045)
        wires("Panel", "Gold", [rule(0, 0.638, -0.253, w / 2 - 0.134, 0.171, 0.033)], 0.011, True)
        rose(0, 0.637, -0.248, 0.122, 8)
    if i == 292:
        bar("Stretcher", mat, (0, -0.705, 0), (w - 0.211, 0.097, 0.146), 0.021)
        for s in (-1, 1):
            bar("Trestle", post, (s * (w * 0.5 - 0.11), -0.467, 0), (0.161, 0.886, 0.423), 0.036)
            bar("Foot", mat, (s * (w * 0.5 - 0.11), -0.918, 0), (0.259, 0.147, 1.156), 0.037)
    if i == 645:
        bar("Cover", metal("Garnet"), (0, 0.12, 0), (0.803, 0.147, 0.817), 0.053)
    if i == 642:
        for j in range(7):
            x = 0.473 * math.cos(2 * j)
            z = 0.281 * math.sin(2 * j)
            ob = bar("Card", metal("Ivory"), (x, 0.066, z), (0.182, 0.007, 0.26), 0.002)
            ob.rotation_euler.y = j * 2
            oval("Wax" if j % 2 else "Oxide", x, 0.073, z, 0.034, 0.007, 0.05)
    tilt(29 if not seat else 23, -53 if i in (292, 293) else 23, 0)


def cashbox(i):
    mat = material("Pewter")
    bar("Coffer", mat, (0, 0, 0), (1.366, 1.153, 1.34), 0.057)
    for y in [-0.519, 0.342, 0.407, 0.551]:
        bar("Binding", metal("Oxide"), (0, y, 0), (1.39, 0.043, 1.366), 0.016)
    for s in [-1, 1]:
        for t in [-1, 1]:
            bar("Bracket", metal("Silver"), (0.639 * s, -0.076, 0.636 * t), (0.12, 0.966, 0.124), 0.02)
            for y in (-0.43, 0.25):
                oval("Bronze", s * 0.633, y, t * 0.707, 0.032, 0.032, 0.032)
    for x in [-0.319, 0.319]:
        bar("Hasp", metal("Silver"), (x, 0.687, 0), (0.061, 0.209, 0.064), 0.024)
    bar("Handle", metal("Silver"), (0, 0.788, 0), (0.704, 0.066, 0.082), 0.032)
    tablet(0, 0.171, 0.229, 0.337, 0.698, 0.045, "Bronze")
    ring("Gold", 0, 0.205, 0.06, 0.012, 0.729)
    tablet(0, 0.134, 0.039, 0.119, 0.721, 0.021, "Oxide")
    if i == 328:
        bar("Seam", metal("Oxide"), (0, -0.351, 0), (1.377, 0.012, 1.351), 0.005)
    if i == 328:
        boss(0, -0.228, 0.699, 0.08, "Cobalt")
    tilt(22, 36, 0)


def drinking(i):
    """Wine flutes, bottles, raised rims and liquid menisci."""
    if i == 616:
        mat = glaze("Green glass", (0.237, 0.493, 0.042))
        for j in range(5):
            a = j * math.tau / 5
            x, z = 0.609 * math.cos(a), 0.609 * math.sin(a)
            turn(
                "Bottle",
                mat,
                [
                    (0.001, -0.96),
                    (0.243, -0.96),
                    (0.277, -0.887),
                    (0.277, 0.084),
                    (0.244, 0.157),
                    (0.107, 0.31),
                    (0.092, 0.786),
                    (0.131, 0.81),
                    (0.131, 0.87),
                    (0.001, 0.874),
                ],
                (x, 0, z),
            )
            turn("Cork", material("Oak"), [(0.082, 0.869), (0.082, 0.946), (0.001, 0.946)], (x, 0, z))
        plinth()
        tilt(21, 0, 0)
        return
    if i == 223:
        glass = glaze("Opal", (0.87, 0.939, 0.971))
        glass.surface_render_method = "BLENDED"
        glass.node_tree.nodes["Principled BSDF"].inputs["Alpha"].default_value = 0.36
        turn(
            "Glass",
            glass,
            [
                (0.001, -0.96),
                (0.623, -0.96),
                (0.664, -0.891),
                (0.664, 0.224),
                (0.606, 0.425),
                (0.438, 0.532),
                (0.208, 0.559),
                (0.209, 0.704),
                (0.255, 0.729),
                (0.244, 0.82),
                (0.001, 0.82),
            ],
        )
        turn("Lid", material("Oak"), [(0.199, 0.821), (0.216, 0.953), (0.001, 0.953)])
        hoop("Gold", 0.233, 0.819, 0.024)
        plinth()
        tilt(14, 0, 0)
        return
    ink = i == 709
    colour = {
        698: (0.89, 0.051, 0.192),
        705: (0.014, 0.487, 0.35),
        710: (0.162, 0.89, 0.037),
        709: (0.049, 0.023, 0.102),
    }[i]
    mat = glaze("Elixir", colour)
    glass = glaze("Clear crystal", (0.128, 0.159, 0.153))
    if not ink:
        x = 0.357
        turn(
            "Stem",
            glass,
            [
                (0.001, -1),
                (0.359, -1),
                (0.371, -0.968),
                (0.21, -0.927),
                (0.085, -0.895),
                (0.052, -0.847),
                (0.031, -0.46),
                (0.108, -0.391),
                (0.104, -0.317),
                (0.001, -0.25),
            ],
            (x, 0, 0),
        )
        turn(
            "Bowl",
            mat,
            [(0.001, -0.326), (0.164, -0.293), (0.254, -0.214), (0.312, -0.079), (0.34, 0.254), (0.001, 0.254)],
            (x, 0, 0),
        )
        turn("Crystal rim", glass, [(0.339, 0.245), (0.376, 1.023), (0.351, 1.022), (0.309, 0.25)], (x, 0, 0))
        hoop("Silver", 0.365, 1.021, 0.014, x)
        hoop("Gold", 0.099, -0.372, 0.026, x)
        hoop("Gold", 0.359, -0.977, 0.013, x)
    r = 0.596 if ink else 0.281
    x = 0 if ink else -0.497
    turn(
        "Phial",
        mat,
        [
            (0.001, -1),
            (r * 0.91, -1),
            (r, -0.931),
            (r, -0.693),
            (r * 0.603, -0.494),
            (r * 0.593, -0.391),
            (r * 0.736, -0.347),
            (r * 0.727, -0.261),
            (0.001, -0.261),
        ],
        (x, 0, 0),
    )
    for v in [-0.937, -0.894, -0.311]:
        hoop("Gold" if ink else "Silver", r if v < -0.4 else r * 0.746, v, 0.013, x)
    turn("Stopper", material("Oak"), [(r * 0.47, -0.263), (r * 0.53, -0.15), (0.001, -0.15)], (x, 0, 0))
    if ink:
        plinth(y=-1)
        wires("Quill", "Garnet", [[(-0.891, -0.976, 0.407), (0.709, -0.871, 0.821)]], 0.052)
    tilt(24 if ink else 9, 2, 0)


def pigments(i):
    if i in (249, 250):
        mat = oak()
        bar("Tray", mat, (0, 0, 0), (2.61, 0.091, 1.716), 0.023)
        for j in range(5):
            bar("Cross grain", mat, (-1.266 + j * 0.633, 0.149, 0), (0.069, 0.251, 1.708), 0.01)
        for j in range(4):
            bar("Partition", mat, (0, 0.154, -0.818 + 0.545 * j), (2.6, 0.263, 0.067), 0.012)
        for j, colour in enumerate(
            [
                "Wax",
                "Jade",
                "Gold",
                "Cobalt",
                "Oxide",
                "Ivory",
                "Garnet",
                "Amethyst",
                "Turquoise",
                "Silver",
                "Bronze",
                "Highlight",
            ]
        ):
            pos = (-0.951 + 0.634 * (j % 4), 0.044, -0.547 + 0.547 * (j // 4))
            if i == 249:
                turn("Pot", metal("Ivory"), [(0.193, 0), (0.224, 0.293), (0.191, 0.296), (0.178, 0.244)], pos, 96)
                turn("Colour", metal(colour), [(0.18, 0.249), (0.001, 0.249)], pos, 96)
            else:
                for k in range(3):
                    x, y, z = pos
                    bar(
                        "Type block",
                        material("Pewter"),
                        (x + 0.149 * (k - 1), y + 0.14, z),
                        (0.129, 0.258, 0.243),
                        0.019,
                    )
                    bar("Letter", metal("Oxide"), (x + 0.149 * (k - 1), y + 0.274, z), (0.039, 0.027, 0.168), 0.004)
        plinth(y=-0.05, r=1.661)
        tilt(59 if i == 249 else 42, -27, 0)
        return
    colours = {
        471: ["Highlight"],
        472: ["Cobalt", "Wax"],
        688: ["Cobalt", "Wax", "Ivory"],
        282: ["Paper"],
        233: ["Turquoise"],
        534: ["Ivory"],
        284: ["Silver"],
        638: ["Oxide"],
    }[i]
    for j, c in enumerate(colours):
        material(c)
        x = (j - (len(colours) - 1) * 0.5) * 1.27
        y = -0.59
        z = 0.34 if j == 1 else 0
        if i == 233:
            turn(
                "Pedestal",
                material("Pewter"),
                [(0.001, -1.21), (0.527, -1.21), (0.561, -1.162), (0.271, -0.97), (0.176, -0.63), (0.463, -0.48)],
            )
        stone = material("Pewter") if i in (233, 284, 638) else metal("Ivory")
        turn(
            "Vessel",
            stone,
            [
                (0.001, 0),
                (0.436, 0),
                (0.497, 0.084),
                (0.538, 0.641),
                (0.612, 0.926),
                (0.619, 0.98),
                (0.571, 1.021),
                (0.511, 0.995),
                (0.424, 0.24),
                (0.001, 0.18),
            ],
            (x, y, z),
        )
        for radius, height in [(0.494, 0.111), (0.539, 0.605), (0.608, 0.951)]:
            turn(
                "Trim",
                metal("Bronze"),
                [(radius, height - 0.014), (radius + 0.01, height), (radius, height + 0.015)],
                (x, y, z),
            )
        if i not in (638, 284):
            turn("Pigment", metal(c), [(0.496, 0.851), (0.001, 0.851)], (x, y, z))
    if i in (534, 284):
        material("Oak")
        wires("Pestle", "Oak", [[(-0.197, -0.314, 0), (0.689, 1.26, 0)]], 0.102)
        oval("Oak", 0.689, 1.26, 0, 0.132, 0.141, 0.132)
    if i in (688, 638, 534, 282, 284):
        plinth(y=-0.59, r=2.19 if i == 688 else 1.26)
    if i == 471:
        bar("Stirrer", material("Oak"), (-0.183, 0.468, 0.095), (0.065, 0.737, 0.071), 0.022).rotation_euler.z = 0.39
    tilt(47 if i in (688, 282) else 26, 9, 0)


def minerals(i):
    rng = np.random.default_rng(i)
    colours = {
        445: ["Oxide", "Pewter"],
        446: ["Silver", "Pewter"],
        447: ["Gold", "Highlight"],
        448: ["Cobalt", "Garnet", "Turquoise", "Amethyst", "Gold", "Jade", "Silver"],
        467: ["Amethyst", "Cobalt", "Garnet", "Jade", "Turquoise"],
    }[i]
    count = 5 if i == 467 else 13
    for j in range(count):
        a = j * 2.399
        r = (0.29 if i in (467, 448) else 0.353) * math.sqrt(j)
        centre = (r * math.cos(a), 0.658 - 0.54 * r + 0.073 * math.sin(7 * a), r * math.sin(a))
        mat = material(colours[j % len(colours)])
        if i in (448, 467):
            bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=0.497, location=centre)
            for v in bpy.context.object.data.vertices:
                v.co.z = min(v.co.z, 0.339)
            ob = finish("Crystal", mat, 0.019)
            ob.rotation_euler = (1.17 + 0.3 * math.sin(a), 0.231 * math.cos(a), a)
        else:
            bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=3, radius=0.489, location=centre)
            ob = finish("Ore", mat)
            for vert in ob.data.vertices:
                x, y, z = vert.co
                vert.co *= 1 + 0.098 * math.sin(x * 14 + y * 11) * math.cos(z * 16) + rng.normal(0, 0.071)
        ob.scale = (rng.uniform(0.8, 1.16), rng.uniform(0.9, 1.29), 1)
    tilt(27, 8, 0)


def stationer(i):
    """Raised vellum rolls, wax, ribbon and the penwork of the small deeds."""
    if i in (273, 649):
        for j in range(5 if i == 649 else 1):
            x = 0.066 * math.sin(14 * j)
            y = j * 0.272
            cover = metal(["Garnet", "Oxide", "Bronze", "Cobalt", "Wax"][j])
            bar("Gatherings", material("Paper"), (x, y, 0), (1.249, 0.192, 1.769), 0.026)
            for k in range(7):
                bar("Leaves", metal("Ivory"), (x, y - 0.074 + k * 0.025, 0), (1.254, 0.006, 1.774), 0.002)
            for sign in [-1, 1]:
                bar("Cover", cover, (x, y + sign * 0.111, 0), (1.344, 0.043, 1.841), 0.02)
            bar("Spine", cover, (x - 0.619, y, 0), (0.164, 0.264, 1.838), 0.072)
            for z in [-0.756, -0.528, 0.528, 0.756]:
                bar("Spine binding", metal("Gold"), (x - 0.633, y, z), (0.165, 0.273, 0.062), 0.03)
            bar("Clasp", metal("Bronze"), (x + 0.627, y, 0), (0.104, 0.261, 0.251), 0.018)
        for t in [-1, 1]:
            bar("Gilt", metal("Gold"), (x + t * 0.565, y + 0.137, 0), (0.012, 0.009, 1.742), 0.003)
        if i == 273:
            bar("Cartouche", metal("Gold"), (0, 0.138, -0.254), (0.827, 0.019, 0.311), 0.009)
        tilt(39 if i == 273 else 16, -29 if i == 273 else -59, 0)
        return
    if i == 362:
        turn(
            "Scroll",
            material("Paper"),
            [(0.198, -1.317), (0.216, -1.321), (0.216, 1.321), (0.194, 1.321), (0.191, -1.317)],
        )
        turn("Ribbon", metal("Garnet"), [(0.222, -0.187), (0.222, 0.142)])
        for s in [-1, 1]:
            x = s * 0.25
            bar("Tail", metal("Wax"), (x, -0.488, 0.269), (0.167, 1.105, 0.011), 0.004).rotation_euler.z = s * 0.459
        boss(0, -0.012, 0.255, 0.259, "Wax")
        for y in [-1.324, 1.322]:
            for r in np.linspace(0.079, 0.193, 7):
                hoop("Ivory", r, y, 0.01)
        tilt(21, 0, -44)
        return
    h = 0.982 if i not in (91, 359) else 0.876
    w = 0.736 if i not in (91, 359) else 0.834
    if i in (363, 501, 588):
        tablet(0, 0, w * 2 + 0.168, h * 2 + 0.155, -0.091, 0.127, "Oak")
        for sign in [-1, 1]:
            boss(w * sign, h, 0.08, 0.049, "Gold")
    tablet(0, 0, w * 2, h * 2, 0, 0.035, "Paper")
    wires("Ruled edge", "Bronze", [rule(0, 0, 0.024, w - 0.093, h - 0.089, 0.045)], 0.006, True)
    if i in (91, 359, 109):
        for sign in [-1, 1]:
            x = sign * w
            turn(
                "Curled edge",
                material("Paper"),
                [(0.089, -h), (0.112, -h), (0.112, h), (0.089, h), (0.089, -h)],
                (x, 0, 0.067),
            )
            for y in [-h, h]:
                for r in [0.068, 0.089, 0.108]:
                    turn("Curl", metal("Ivory"), [(r, y - 0.004), (r, y + 0.004)], (x, 0, 0.067))
    if i != 588:
        rng = np.random.default_rng(i)
        for j in range(7 if i == 359 else 11):
            y = h - 0.243 - j * 0.113
            if j == 0:
                for s in (-1, 1):
                    line("Bronze", [(0.105 * s, y), (0.448 * s, y)], 0.011, 0.031)
                rose(0, y, 0.031, 0.082, 7)
                continue
            col = -0.403 if i == 359 else -0.466
            if i == 359 and j == 1:
                rose(0.396, -0.399, 0.038, 0.171, 9)
            if i == 91 and j == 1:
                boss(-0.436, -0.617, 0.039, 0.113, "Jade")
            strokes = []
            while col < 0.318:
                length = rng.uniform(0.068, 0.197)
                t = np.linspace(col, col + length, 42)
                strokes.append(
                    np.column_stack(
                        (t, y + np.sin(206 * t) * 0.013 + rng.uniform(-0.014, 0.014, t.size), t * 0 + 0.035)
                    )
                )
                col += length + 0.061
            wires("Pen flourishes", "Oxide", strokes, 0.006)
    if i == 109:
        for t in [-1, 1]:
            bar(
                "Silk", metal("Garnet"), (0.28 + t * 0.062, -0.917, 0.041), (0.078, 0.468, 0.016), 0.007
            ).rotation_euler.z = (t * 0.331)
        boss(0.28, -0.745, 0.079, 0.167, "Wax")
    tilt(-31 if i in (109, 363, 438) else 4, 9, -9 if i in (438, 363) else 0)


def fabrics(i):
    cloth = surface("Velvet", (0.009, 0.004, 0.04), (0.063, 0.028, 0.625), 0, 0.62, 256, (1, 0.36, 1))
    if i in (318, 679):
        cloth = surface(
            "Broadcloth",
            (0.079, 0.006, 0.002),
            (0.643, 0.032, 0.016) if i == 318 else (0.347, 0.13, 0.057),
            0,
            0.68,
            188,
        )
    cloth.node_tree.nodes["Principled BSDF"].inputs["Sheen Weight"].default_value = 0.49
    if i == 695:
        turn("Brim", cloth, [(0.001, -0.079), (1.093, -0.033), (1.106, 0.013), (0.65, 0.023), (0.002, 0.023)])
        turn(
            "Crown",
            cloth,
            [(0.61, 0), (0.623, 0.067), (0.572, 0.411), (0.596, 0.797), (0.653, 1.161), (0.63, 1.214), (0.001, 1.214)],
        )
        for y, r in [(0, 1.093), (0.083, 0.624), (0.205, 0.61), (1.191, 0.64)]:
            hoop("Gold", r, y, 0.019)
        boss(0, 0.163, 0.625, 0.116, "Cobalt")
        tilt(22, 9, -7)
        return
    if i in (318, 689):
        bar("Cloth", cloth, (0, 0, 0), (1.617, 0.044, 2.317), 0.019)
        bpy.ops.mesh.primitive_cylinder_add(
            vertices=192, depth=1.673, radius=0.327, location=(0, 0.322, -0.976), rotation=(0, math.pi / 2, 0)
        )
        finish("Roll", cloth, 0.007)
        for s in [-1, 1]:
            for a in [0.749, 0.785]:
                bar("Braid", metal("Gold"), (s * a, 0.026, 0), (0.017, 0.015, 2.302), 0.006)
            t = np.linspace(0, 17 * math.pi, 488)
            r = 0.05 + 0.269 * t / t[-1]
            wires(
                "Selvedge",
                "Bronze",
                [np.column_stack((t * 0 + 0.84 * s, 0.322 + r * np.cos(t), r * np.sin(t) - 0.976))],
                0.009,
            )
        tilt(28, 28 if i == 318 else -56, 0)
        return
    axis = np.linspace(0, 1, 288)
    u, v = np.meshgrid(axis, axis)
    x = (u - 0.5) * (1.938 + 0.126 * v)
    y = 0.972 - 2.013 * v + 0.038 * v**3 * np.sin(13 * math.pi * u)
    z = 0.106 * np.cos(14 * math.pi * u + 0.677 * v) + 0.028 * np.sin(28 * math.pi * u - 1.1 * v)
    order = np.arange(u.size).reshape(u.shape)
    q = order[:-1, :-1].ravel()
    faces = np.column_stack((q, q + 288, q + 289, q + 1))
    mesh = bpy.data.meshes.new("Pleats")
    mesh.from_pydata(np.column_stack((x.ravel(), y.ravel(), z.ravel())).tolist(), [], faces.tolist())
    mesh.polygons.foreach_set("use_smooth", np.ones(len(faces), bool))
    mesh.materials.append(cloth)
    bpy.context.collection.objects.link(bpy.data.objects.new("Velvet drape", mesh))
    for j in (-7, -14, 8):
        wires("Brocade", "Gold", [np.column_stack((x[j], y[j], z[j] + 0.009))], 0.009)
    bar("Rail", material("Oak"), (0, 1.037, 0), (2.212, 0.071, 0.07), 0.032)
    for j in np.linspace(-0.959, 0.959, 15):
        ring("Gold", j, 0.988, 0.074, 0.016, 0.024)
    tilt(9, -13, 0)


def desk(i):
    if i in (752, 754):
        if i == 754:
            turn(
                "Inkwell",
                metal("Bronze"),
                [(0.001, -1.349), (0.27, -1.349), (0.26, -1.057), (0.141, -0.931), (0.149, -0.876), (0.001, -0.876)],
            )
            hoop("Gold", 0.269, -1.308, 0.02)
            hoop("Gold", 0.151, -0.911, 0.021)
        line("Gold", [(0, -0.996), (0.088, 0.821)], 0.027, 0.15)
        rng = np.random.default_rng(i)
        for s in [-1, 1]:
            paths = []
            for y in np.linspace(-0.511, 0.822, 173):
                x = 0.05 * y + 0.047
                w = (0.058 + 0.117 * math.sin((y + 0.511) * math.pi / 1.39)) * rng.uniform(0.92, 1)
                paths.append([(x, y, 0.143), (x + s * w * 0.81, y + 0.096, 0.116), (x + s * w, y + 0.182, 0.083)])
            wires("Barbs", "Ivory" if i == 754 else "Bronze", paths, 0.008)
        tilt(6, 10, -11 if i == 752 else 11)
        return
    if i == 685:
        mat = glaze("Silvered glass", (0.698, 0.817, 0.949))
        tree = mat.node_tree
        tex = tree.nodes.new("ShaderNodeTexGradient")
        tex.gradient_type = "LINEAR"
        coords = tree.nodes.new("ShaderNodeTexCoord")
        rotate = tree.nodes.new("ShaderNodeVectorRotate")
        rotate.inputs["Angle"].default_value = -0.57
        tree.links.new(coords.outputs["Generated"], rotate.inputs["Vector"])
        tree.links.new(rotate.outputs[0], tex.inputs["Vector"])
        ramp = tree.nodes["Color Ramp"]
        ramp.color_ramp.elements[0].color = (0.174, 0.297, 0.449, 1)
        ramp.color_ramp.elements.new(0.63).color = (0.819, 0.9, 0.995, 1)
        ramp.color_ramp.elements.new(0.68).color = (0.33, 0.496, 0.682, 1)
        tree.links.new(tex.outputs[0], ramp.inputs[0])
        turn(
            "Stand", metal("Bronze"), [(0.001, -1.44), (0.49, -1.44), (0.469, -1.371), (0.119, -1.285), (0.071, -1.09)]
        )
        bar("Glass", mat, (0, 0, 0), (1.24, 2.17, 0.065), 0.027)
        for j, c in enumerate(["Oxide", "Gold", "Bronze", "Highlight"]):
            wires("Moulding", c, [rule(0, 0, 0.041, 0.597 + j * 0.035, 1.062 + j * 0.035, 0.056)], 0.023, True)
        for s in [-1, 1]:
            for t in [-1, 1]:
                boss(0.642 * s, 1.114 * t, 0.073, 0.078, "Gold")
        tilt(4, -6, 0)
        return
    material("Paper")
    turn(
        "Stem",
        metal("Silver"),
        [(0.001, -1.26), (0.446, -1.26), (0.423, -1.21), (0.074, -1.127), (0.054, -0.097), (0.001, -0.097)],
    )
    for j in range(-2, 3):
        x = j * 0.396
        y = 0.613 - 0.164 * abs(j)
        t = np.linspace(0, 1, 90)
        wires(
            "Arm",
            "Silver",
            [np.column_stack((x * np.sin(t * math.pi / 2), -0.367 + y * t**2 + 0.327 * t, t * 0))],
            0.037,
        )
        turn(
            "Cup", metal("Gold"), [(0.041, y - 0.06), (0.166, y - 0.02), (0.158, y + 0.04), (0.03, y + 0.04)], (x, 0, 0)
        )
        turn("Wax", material("Paper"), [(0.081, y), (0.081, y + 0.421), (0.001, y + 0.421)], (x, 0, 0))
        oval("Highlight", x, y + 0.509, 0, 0.034, 0.087, 0.04)
    tilt(9, -11, 0)


BANKS = {
    stationer: {91, 109, 273, 359, 362, 363, 438, 588, 649},
    fabrics: {209, 318, 679, 689, 695},
    desk: {528, 685, 752, 754},
    pigments: {233, 249, 250, 282, 284, 471, 472, 534, 638, 688},
    drinking: {223, 616, 698, 705, 709, 710},
    minerals: {445, 446, 447, 448, 467},
    cooper: {120, 138, 159, 163, 215, 299, 305, 336, 597, 601},
    joinery: {89, 158, 168, 184, 234, 235, 292, 293, 295, 304, 642, 645, 648},
    cashbox: {327, 328},
}
MARKET = {i: fn for fn, indices in BANKS.items() for i in indices}
