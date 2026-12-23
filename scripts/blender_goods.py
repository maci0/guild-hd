"""Inventory still lifes. All objects use independently editable geometry."""

from math import cos, pi, sin, tau

import bpy
import numpy as np
from blender_diorama import cask, chest, table
from blender_solid import S, ball, bottle, box, cyl, geometry, grid, jewel, mat, plank, ring, rod, turn, wire
from blender_workshop import tilt


def rock(m, x, y, z, r, rng):
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=3, radius=r, location=(x, y, z))
    ob = bpy.context.object
    ob.name = "Weathered stone"
    ob.data.materials.append(mat(m))
    for vert in ob.data.vertices:
        u, v, w = vert.co.normalized()
        vert.co *= 0.94 + 0.114 * sin(8 * u + v) * cos(6 * w) + rng.uniform(-0.051, 0.051)
    ob.scale = (1, rng.uniform(0.693, 1.192), rng.uniform(0.52, 1.139))
    return ob


def foliage(x, y, z, s, material, rng, n=53):
    verts, faces = [], []
    for _ in range(n):
        a, b = rng.uniform(0, tau), rng.uniform(-1.17, 1.17)
        direction = np.array([cos(a) * cos(b), sin(b), sin(a) * cos(b)])
        across = np.array([-sin(a), 0, cos(a)])
        p = np.array([x, y, z]) + s * rng.uniform(0.23, 0.74) * direction
        start = len(verts)
        pts = [
            p,
            p + 0.167 * s * (direction + across),
            p + 0.586 * s * direction,
            p + 0.167 * s * (direction - across),
            p + 0.253 * s * direction + [0, 0.117 * s, 0],
            p + 0.253 * s * direction - [0, 0.054 * s, 0],
        ]
        verts.extend(pts)
        for k in range(4):
            h = (k + 1) % 4
            faces.extend([(start + k, start + h, start + 4), (start + h, start + k, start + 5)])
    geometry("Folded leaves", material, np.asarray(verts).tolist(), faces)


def flowers(x, y, z, s, colour, rng, petals=7):
    for j in range(petals):
        a = tau * j / petals
        v = ball(
            colour,
            x + s * 0.52 * cos(a),
            y + s * 0.52 * sin(a),
            z + s * 0.064 * cos(a * 3),
            s * 0.585,
            s * 0.42,
            s * 0.32,
            n=24,
        )
        v.rotation_euler.z = a
    if colour in ("Wax", "Garnet"):
        for j in range(6):
            a = tau * j / 6 + 0.446
            v = ball(
                "Garnet",
                x + s * 0.251 * cos(a),
                y + s * 0.251 * sin(a),
                z + s * 0.229,
                s * 0.392,
                s * 0.216,
                s * 0.25,
                n=22,
            )
            v.rotation_euler.z = a + 1.15
    ball("Highlight", x, y, z + 0.341 * s, s * 0.221, s * 0.206, s * 0.124)


def stand(i):
    if i in (1, 565, 568, 94):
        if i == 1:
            cyl("Beam", 0, 0.19, 0, 0.574, 0.722).rotation_euler.x = pi / 2
            for z in [-0.13, 0.49]:
                ring("Iron", 0, 0.19, z, 0.577, 0.038)
            cyl("Oxide", 0, 0.19, 0.563, 0.46, 0.02).rotation_euler.x = pi / 2
            for j in range(-2, 3):
                box("Iron", j * 0.149, 0.187, 0.606, 0.035, 0.643, 0.042)
            for j in range(7):
                t = np.linspace(0, 1, 65)
                wire("Lake", np.column_stack((j * 0.034 + t * 0 - 0.11, -0.096 - t * t, 0.54 + 0.459 * t)), 0.035)
            return
        for j in range(4):
            for k in range(17):
                a = tau * (k + 0.5 * (j % 2)) / 17
                box(
                    "Granite" if i != 94 else "Lime",
                    0.695 * cos(a),
                    j * 0.19 + 0.089,
                    0.695 * sin(a),
                    0.243,
                    0.184,
                    0.227,
                    0.014,
                ).rotation_euler.y = (
                    pi / 2 - a
                )
        cyl("Lake", 0, 0.411, 0, 0.656, 0.089)
        if i == 94:
            cyl("Lake", 0, 0.743, 0, 0.587, 0.063)
            for j in S:
                cyl("Lime", 0.686 * j, 1.121, -0.373, 0.084, 0.991)
            box("Lime", 0, 1.581, -0.373, 1.594, 0.129, 0.345)
            ring("Gold", 0, 1.291, -0.348, 0.199, 0.027)
            for j in range(4):
                wire("Lake", [(j * 0.02, 1.311, -0.352), (j * 0.02, 1.266, -0.127), (j * 0.02, 0.768, 0.113)], 0.018)
        if i == 565:
            for s in S:
                box("End", s * 0.82, 0.716, 0, 0.093, 1.412, 0.131)
            cyl("End", 0, 1.353, 0, 0.064, 1.907).rotation_euler.z = pi / 2
            wire("Hide", [(0, 1.351, 0), (0, 0.445, 0)], 0.012)
        if i == 568:
            box("Linen", 0, 0.81, -0.366, 1.287, 0.051, 0.281)
            box("Iron", 0, 0.984, -0.341, 0.733, 0.281, 0.043)
    else:
        turn(
            "Lime",
            (0, 0, 0),
            [
                (0.663, 0),
                (0.676, 0.065),
                (0.213, 0.333),
                (0.147, 0.714),
                (0.517, 0.862),
                (0.759, 1.076),
                (0.796, 1.244),
                (0.727, 1.242),
                (0.634, 1.072),
                (0.071, 0.956),
            ],
        )
        for y, r in [(0.067, 0.669), (0.72, 0.176), (1.172, 0.783)]:
            ring("Gold", 0, y, 0, r, 0.013, "y")
        cyl("Lake", 0, 1.165, 0, 0.681, 0.048)
        for a in np.arange(6) * pi / 3:
            t = np.linspace(0, 1, 35)
            wire("Lake", np.column_stack((cos(a) * t * 0.612, 1.18 + t * (1 - t) * 1.171, t * 0.612 * sin(a))), 0.014)


def garden(i, _):
    rng = np.random.default_rng(i)
    if i in (1, 16, 94, 565, 568):
        stand(i)
        tilt(19 if i != 568 else 39, 22, 0)
        return
    if i in (2, 452, 453, 454, 455, 485, 491, 661, 687):
        for j in range(3):
            x = (j - 1) * 0.525
            y = 1.442 + 0.31 * rng.random()
            t = np.linspace(0, 1, 51)
            wire("Leaf", np.column_stack((x * t + 0.062 * np.sin(7 * t), y * t, 0.081 * np.sin(4 * t))), 0.017)
            for k in range(1, 7):
                a = k / 9
                v = ball(
                    "Jade" if i == 485 else "Leaf", a * x + 0.081 * (-1) ** k, a * y, 0.042, 0.065, 0.19, 0.03, n=24
                )
                v.rotation_euler.z = (-1) ** (k + 1) * 0.743
            if i in (452, 687):
                for k in range(24):
                    angle = k * 2.4
                    ball(
                        "Amethyst" if i == 452 else "Cobalt",
                        x + 0.068 * sin(angle),
                        y + 0.018 * k,
                        0.061 * cos(angle),
                        0.044,
                        0.067,
                        0.054,
                        n=18,
                    )
            elif i == 661:
                for k in range(8):
                    ball(
                        "Wax",
                        x + 0.143 * sin(k * 2.4),
                        y - 0.075 * abs(k - 3),
                        0.03 + 0.076 * cos(k * 2.4),
                        0.088,
                        n=22,
                    )
            elif i == 491:
                for k in range(7):
                    a = k * tau / 7
                    ball("Linen", x * 0.569 + 0.103 * cos(a), 0.163, 0.123 * sin(a), 0.082, 0.19, 0.072, n=28)
            elif i == 2:
                foliage(x, y, 0, 0.228, "Leaf", rng)
            else:
                flowers(x, y, 0, 0.213, {453: "Amethyst", 454: "Wax", 455: "Highlight", 485: "Cobalt"}[i], rng)
        tilt(7, 4, -23 if i in (452, 454, 661) else 0)
        return
    if i in (442, 443, 444, 462, 463, 489, 686):
        if i == 489:
            plank(-0.375)
        if i in (462, 463):
            for j in range(1 if i == 463 else 2):
                box(
                    "Slate" if i == 463 else "Granite",
                    j * 0.866,
                    j * -0.122,
                    0,
                    0.77,
                    1.223 - 0.244 * j,
                    0.14 if i == 463 else 0.558,
                    0.033,
                )
            tilt(24 if i == 463 else 11, -26, 26 if i == 463 else 0)
            return
        for j in range(24 if i == 686 else 12):
            a = j * 2.399
            r = 0.198 * np.sqrt(j)
            colour = {442: "Earth", 443: "Granite", 444: "Slate", 686: "Linen", 489: "Lime"}[i]
            if i == 686:
                ball(colour, r * cos(a), 0.336 - 0.342 * r, r * sin(a), 0.334, 0.243, 0.299)
                for k in range(3):
                    ring(
                        "Ivory", r * cos(a), 0.318 - 0.342 * r, r * sin(a), 0.313, 0.009, "z", 0.78
                    ).rotation_euler.y = (k * 0.461)
            else:
                ob = rock(colour, r * cos(a), 0.321 - 0.524 * r, r * sin(a), 0.38, rng)
                if i == 444:
                    ob.scale.z = 0.164
                    ob.rotation_euler.x = rng.uniform(-0.46, 0.8)
        tilt(22, -28, 0)
        return
    if i == 659:
        for j in range(5):
            wire(
                "Birch",
                [
                    (-0.422 + j * 0.179, -1, 0.071 * cos(j)),
                    (0.112, 0.128, 0.063 * sin(j)),
                    (0.963 - 0.291 * j, 1.032, 0.188 * cos(j)),
                ],
                0.062,
            )
        ring("Hide", 0.093, 0.091, 0, 0.199, 0.024, "y")
        tilt(11, 33, -14)
        return
    if i in (4, 86, 119, 620):
        from blender_hearth import camp

        return camp(i)
    plank(0, 1.06, "Moss" if i in (13, 14, 259, 260) else "Earth")
    if i in (500, 499):
        for k in range(8):
            a = k * pi / 4
            x, z = 0.801 * cos(a), 0.801 * sin(a)
            if i == 499:
                box("Lime", x, 0.215, z, 0.066, 0.428, 0.081)
                box("Lime", x, 0.3, z, 0.243, 0.059, 0.081)
            else:
                rock("Granite", x, 0.102, z, 0.196, rng)
    elif i == 225:
        for k in range(14):
            a = k * 2.399
            x, z = 0.213 * np.sqrt(k) * cos(a), 0.213 * np.sqrt(k) * sin(a)
            turn("Ivory", (x, 0, z), [(0.073, 0), (0.062, 0.172), (0.043, 0.251)])
            turn(
                "Garnet" if k % 2 else "Hide",
                (x, 0.25, z),
                [(0.162, 0), (0.154, 0.069), (0.061, 0.135), (0.004, 0.142)],
            )
    elif i == 222:
        cyl("Lake", 0, 0.021, 0, 0.801, 0.022)
        for a in np.arange(11) * tau / 11:
            rock("Granite", 0.883 * cos(a), 0.065, 0.902 * sin(a), 0.127, rng)
        for r in [0.214, 0.314, 0.381]:
            ring("Turquoise", -0.168, 0.035, 0, r, 0.006, "y")
    elif i in (259, 260, 14, 480, 481, 492, 503):
        for j in range(17):
            a = j * pi / 16
            x = 0.827 * cos(a)
            y = 0.447 if i != 260 else 0.264 + 1.233 * sin(a)
            z = 0.364 * sin(a)
            rod("End", (x, 0.01 if i != 260 else y * 0.81, z), (x, y, z), 0.05)
            foliage(x, y, z, 0.413, "Leaf" if j % 2 else "Moss", rng, 75)
            if i == 481 and j % 2 == 0:
                flowers(x, y + 0.101, z + 0.358, 0.156, "Garnet", rng)
            if i == 480:
                rod("End", (x, y, z), (x + 0.082, 0.982, z + 0.148), 0.013)
        if i == 492:
            skull(0, 0.468, 0.806, 0.497, "Moss")
            for j in range(20):
                ball("Garnet", 0.669 * cos(0.314 * j), 0.691 + 0.373 * sin(0.314 * j), 0.714, 0.067, n=14)
        if i == 259:
            for k in S:
                box("Birch", k * 0.627, 0.063, 0.522, 0.428, 0.111, 0.278)
            wire("Birch", [(-0.537, 0.123, 0.417), (0, 0.126, 0.811), (0.529, 0.129, 0.444)], 0.044)
        if i == 503:
            for k in S:
                box("Granite", k * 0.933, 0.462, 0.308, 0.206, 0.922, 0.229)
                box("Lime", k * 0.933, 0.948, 0.308, 0.296, 0.092, 0.28)
    elif i in (278, 482, 502, 504, 110, 13):
        if i != 13:
            ball("Earth", 0, 0.014, 0, 0.871, 0.41, 0.823)
        if i == 504:
            for k in S:
                for j in range(3):
                    box("Oak", k * 0.721, 0.076 + 0.121 * j, 0, 0.074, 0.117, 1.464)
                    box("Oak", 0, 0.076 + 0.121 * j, k * 0.707, 1.478, 0.117, 0.073)
            for j in range(66):
                ball(
                    "Birch" if j % 3 else "Leaf",
                    rng.uniform(-0.65, 0.65),
                    rng.uniform(0.354, 0.441),
                    rng.uniform(-0.631, 0.632),
                    0.081,
                    0.04,
                    0.047,
                    n=14,
                )
        if i == 502:
            for j in range(6):
                rock("Granite", -0.33 + 0.129 * j, 0.225, -0.52, 0.123, rng)
            box("End", 0, 0.512, -0.49, 0.089, 0.685, 0.063)
            box("Oak", 0, 0.694, -0.49, 0.442, 0.069, 0.057)
        if i == 482:
            for j in range(9):
                box("Oak", 0.185 * (j - 4), 0.311, 0, 0.181, 0.112, 1.298)
            for j in range(29):
                foliage(rng.uniform(-0.647, 0.679), 0.45, rng.uniform(-0.515, 0.531), 0.162, "Moss", rng, 9)
        for n in range(240 if i != 13 else 690):
            a = n * 2.4
            r = np.sqrt(rng.random()) * (0.989 if i == 13 else 0.851)
            x, z = r * cos(a), r * sin(a)
            y = 0 if i == 13 else 0.372 * np.sqrt(max(0, 1 - r**2))
            wire(
                "Leaf" if i == 13 else "Birch" if i == 110 else "Earth",
                [(x, y, z), (x + rng.uniform(-0.088, 0.09), y + rng.uniform(0.053, 0.181), z + 0.049)],
                0.008,
            )
    else:
        raise ValueError(i)
    tilt(35 if i in (13, 500, 499, 222, 482, 110, 278, 504, 502) else 18, -19, 0)


RECIPES = {"garden": garden}


def illumination(source, x, y, z, w, h, uv=(0.14, 0.14, 0.86, 0.86)):
    """Pack the original illustration into the front inset of a solid panel."""
    ob = box("Paper", x, y, z, w, h, 0.024, 0.006, "Illuminated inset")
    pigment = mat("Paper").copy()
    pigment.name = "Ink on vellum"
    tree = pigment.node_tree
    image = tree.nodes.new("ShaderNodeTexImage")
    image.image = bpy.data.images.load(str(source))
    image.image.pack()
    mix = tree.nodes.new("ShaderNodeMixRGB")
    mix.inputs[1].default_value = (0.62, 0.39, 0.17, 1)
    tree.links.new(image.outputs["Alpha"], mix.inputs[0])
    tree.links.new(image.outputs["Color"], mix.inputs[2])
    tree.links.new(mix.outputs[0], tree.nodes["Principled BSDF"].inputs["Base Color"])
    mesh = ob.data
    mesh.materials.append(pigment)
    front = mesh.polygons[5]
    front.material_index = 1
    layer = mesh.uv_layers.new()
    u, v, a, b = uv
    for loop, coord in zip(front.loop_indices, [(u, v), (a, v), (a, b), (u, b)]):
        layer.data[loop].uv = coord


def desk(i, source):
    if i == 27:
        table(0, -0.64, 0, 1.6, 0.94, 1.05)
        for j in range(3):
            box("Oak", 0.479, -0.435 + j * 0.29, 0, 0.521, 0.275, 0.946)
            jewel(0.479, -0.435 + j * 0.29, 0.48, 0.043, "Gold")
        box("Wax", 0, 0.344, 0, 1.356, 0.029, 0.847)
        box("Paper", -0.233, 0.368, 0, 0.477, 0.016, 0.671).rotation_euler.y = 0.21
        bottle(0.587, 0.36, -0.332, 0.246, "Oxide")
        wire("Ivory", [(0.587, 0.575, -0.332), (0.741, 0.946, -0.271)], 0.016)
        tilt(22, -23, 0)
    elif i in (7, 43, 662, 470, 474, 682, 226):
        rng = np.random.default_rng(i)
        if i == 682:
            for j in range(9):
                for k in S:
                    box("Birch" if j % 2 else "Oak", k * 0.321, 0, (j - 4) * 0.26, 0.632, 0.18, 0.252)
            for k in S:
                box("Gold", k * 0.642, 0.073, 0, 0.026, 0.049, 2.34)
                for j in range(7):
                    box("End", k * 0.542, -0.23, (j - 3) * 0.35, 0.114, 0.346, 0.152)
        elif i == 226:
            for j in range(3):
                box("Oak", 0, j * 0.157, 0, 1.8, 0.15, 0.52)
                for k in S:
                    box("Iron", 0.633 * k, j * 0.157, 0, 0.06, 0.163, 0.53)
            rod("Pewter", (-0.23, 0.52, -0.2), (0.32, 0.66, 0.19), 0.056)
        else:
            x, z = np.meshgrid(np.linspace(-0.739, 0.739, 90), np.linspace(-0.76, 0.76, 99))
            y = 0.011 * np.sin(9 * z + 17 * x) + 0.017 * np.cos(4 * x - 5 * z)
            if i == 43:
                table(0, -0.77, 0, 1, 0.71, 1)
                y -= np.maximum(0, np.maximum(abs(z), abs(x)) - 0.49) * 1.6
                y += np.sin(37 * (x + z)) * 0.019
                x = x.clip(-0.524, 0.524) + 0.025 * np.sin(14 * z)
                z = z.clip(-0.524, 0.524) + 0.024 * np.cos(14 * x)
            if i in (470, 474):
                for j in range(12):
                    box("Paper", 0, -0.165 + j * 0.013, 0, 1.481, 0.013, 1.52, 0.003).rotation_euler.y = rng.uniform(
                        -0.027, 0.027
                    )
            if i == 7:
                cyl("Birch", 0, 0.196, -0.61, 0.2, 1.55).rotation_euler.z = pi / 2
                for k in S:
                    a = np.linspace(0, tau * 4, 360)
                    wire(
                        "Earth",
                        [
                            (k * 0.777, 0.196 + (0.195 - t * 0.0069) * sin(t), -0.61 + (0.195 - t * 0.0069) * cos(t))
                            for t in a
                        ],
                        0.006,
                    )
            if i == 470:
                box("Oak", 0, 0.117, 0, 0.849, 0.188, 0.591).rotation_euler.y = 0.21
            grid("Folded sheet", {43: "Earth", 662: "Hide", 7: "Birch"}.get(i, "Paper"), x, y, z, (0, 0.021, 0))
        tilt(31 if i in (43, 226) else 53, -24, 0)
    elif i in (212, 251, 635, 644, 673):
        if i != 251:
            plank(-0.24, 1)
        for k in S if i == 251 else [0]:
            x = 0.454 * k
            m = {635: "Hide", 673: "Jade", 212: "Wax", 644: "Oak"}.get(i, "Garnet")
            for s in S:
                box(m, x, s * 0.145, 0, 0.915, 0.064, 1.32, 0.026)
                for z in S:
                    box("Gold", x + 0.41, 0.037 + s * 0.145, z * 0.547, 0.071, 0.01, 0.184)
            for j in range(16):
                box("Paper", x + 0.004 * sin(j), -0.114 + 0.015 * j, 0, 0.873, 0.014, 1.255, 0.003)
            cyl(m, x - 0.422, 0, 0, 0.154, 1.315).rotation_euler.x = pi / 2
            for z in (-0.571, -0.379, 0.375, 0.571):
                ring("Gold", x - 0.422, 0, z, 0.155, 0.013)
            if i == 251:
                box("Paper", x, 0.189, 0, 0.903, 0.057, 1.253)
                for j in range(14):
                    box("Earth", x, 0.22, (j - 6.5) * 0.071, 0.627 + 0.099 * cos(j * 9), 0.005, 0.009)
            else:
                for s in S:
                    box("Gold", s * 0.346, 0.183, 0, 0.008, 0.01, 1.161)
                    box("Gold", 0, 0.183, s * 0.576, 0.699, 0.01, 0.009)
        if i == 212:
            bottle(0.083, 0.17, -0.14, 0.671, "Iron")
        if i == 644:
            box("Paper", 0, 0.203, 0, 0.833, 0.014, 1.044)
            rod("Coal", (-0.26, 0.224, 0.322), (0.277, 0.251, -0.341), 0.019)
        tilt(50, 0, 13)
    elif i in (111, 228, 498, 669):
        box("Oak", 0, 1, 0, 1.73, 0.13, 0.163)
        for k in S:
            for j in range(6):
                ring("Pewter", 0.648 * k, 0.981 - j * 0.09, 0, 0.061, 0.016, "z" if j % 2 else "x", 1.31)
            box("End", 0.547 * k, -0.134, -0.086, 0.091, 1.33, 0.097)
        for j in range(4):
            box("Oak", 0, 0.324 - j * 0.312, 0, 1.51, 0.307, 0.107)
            for k in S:
                ball("Bronze", k * 0.642, 0.324 - j * 0.312, 0.055, 0.032)
        if i == 228:
            illumination(source, 0, -0.13, 0.074, 1.356, 1.09, (0.18, 0.12, 0.79, 0.647))
        elif i == 498:
            box("Ivory", 0, -0.134, 0.086, 0.131, 1.04, 0.089)
            box("Ivory", 0, 0.066, 0.092, 0.652, 0.121, 0.086)
        elif i == 669:
            for k in S:
                ring("Silver", 0.153 * k, -0.527, 0.087, 0.143, 0.029)
                rod("Pewter", (0.151 * k, -0.39, 0.087), (-0.33 * k, 0.406, 0.094), 0.072)
            jewel(0, -0.136, 0.155, 0.052, "Gold")
        else:
            rod("Silver", (-0.509, -0.439, 0.098), (0.315, 0.215, 0.098), 0.112)
            rod("End", (0.302, 0.204, 0.098), (0.486, 0.362, 0.098), 0.127)
        tilt(8, -23, 5)
    else:
        chalk = i in (330, 356)
        license = i in (289, 290, 291)
        framed = i in (173, 185, 271, 330, 356, 393, 501, 527, 532, 547, 90)
        w, h = (1.56, 1.22) if i in (90, 173, 271, 356, 527, 532) else (1.234, 1.623)
        wood = "Granite" if i in (271, 527) else "Hide" if i in (547, 185) else "Oak"
        box(wood if framed else "Paper", 0, 0, 0, w, h, 0.128 if framed else 0.034, 0.016)
        if framed:
            for k in S:
                for offset, m, t in [(0, wood, 0.095), (0.073, "Bronze", 0.029), (0.096, "Gold", 0.008)]:
                    box(m, k * (w * 0.5 - offset), 0, 0.084, t, h - 2 * offset, 0.122)
                    box(m, 0, k * (h * 0.5 - offset), 0.084, w - 2 * offset, t, 0.121)
                rod("End", (0.392 * k, -h / 2, -0.075), (0.392 * k, h * 0.224, -0.072), 0.083)
                rod("Oak", (0.392 * k, h * 0.224, -0.078), (0.392 * k, -h / 2, -0.47), 0.076)
                wire("Gold", [(0.392 * k, -0.444, -0.111), (0.392 * k, -0.472, -0.424)], 0.009)
        else:
            for k in S:
                cyl("Paper", 0, k * h / 2, 0.065, 0.078, w + 0.038).rotation_euler.z = pi / 2
                for j in S:
                    cyl("Bronze", j * (w / 2 + 0.037), k * h / 2, 0.065, 0.082, 0.042).rotation_euler.z = pi / 2
        illumination(
            source,
            0,
            0,
            0.074 if framed else 0.023,
            w - (0.133 if framed else 0.012),
            h - (0.141 if framed else 0.049),
            (0.08, 0.08, 0.92, 0.92) if not license else (0.415, 0.187, 0.902, 0.877),
        )
        if license or i == 88:
            for k in S:
                box("Cobalt", 0.334 + 0.062 * k, -0.712, 0.115, 0.108, 0.52, 0.031).rotation_euler.z = k * 0.212
            jewel(0.334, -0.535, 0.14, 0.161, "Wax")
            ring("Gold", 0.334, -0.535, 0.227, 0.079, 0.008)
            if license:
                if i == 289:
                    cyl("Birch", -0.459, -0.509, 0.323, 0.185, 0.515)
                    ring("Silver", -0.459, -0.265, 0.323, 0.183, 0.019, "y")
                    ring("Pewter", -0.653, -0.519, 0.33, 0.131, 0.026)
                else:
                    bottle(-0.476, -0.784, 0.277, 0.905, "Garnet" if i == 290 else "Ivory")
        if chalk:
            box("Linen", 0.236, -0.69, 0.152, 0.269, 0.032, 0.038)
        if i in (555, 557, 655):
            ring("Gold", 0, 0, 0.054, 0.397, 0.008)
            for j in range(5):
                t = tau * j / 5 + pi * 0.5
                jewel(0.393 * cos(t), 0.393 * sin(t), 0.067, 0.037, "Garnet" if i == 557 else "Cobalt")
        tilt(18 if i in (90, 271, 527) else 6, (-16 if i % 2 else 13), i % 7 - 3)


RECIPES["desk"] = desk


def bowl(x, y, z, r, m):
    turn(
        m,
        (x, y, z),
        [
            (r * a, r * b)
            for a, b in [
                (0.42, 0),
                (0.517, 0.027),
                (0.51, 0.095),
                (0.787, 0.219),
                (0.987, 0.463),
                (1, 0.564),
                (0.963, 0.607),
                (0.91, 0.592),
                (0.838, 0.411),
                (0.702, 0.292),
                (0.473, 0.184),
                (0.016, 0.178),
            ]
        ],
    )
    ring("Gold" if m in ("Silver", "Cobalt") else "Bronze", x, y + 0.549 * r, z, 0.997 * r, 0.024 * r, "y")


def goblet(x, y, z, m, s=1):
    turn(
        m,
        (x, y, z),
        [
            (s * r, s * h)
            for r, h in [
                (0.136, 0),
                (0.141, 0.019),
                (0.076, 0.043),
                (0.023, 0.079),
                (0.013, 0.277),
                (0.041, 0.289),
                (0.135, 0.367),
                (0.142, 0.567),
                (0.127, 0.566),
                (0.114, 0.388),
                (0.032, 0.322),
            ]
        ],
    )
    ring("Gold", x, y + 0.542 * s, z, 0.141 * s, 0.008 * s, "y")


def sack(x, y, z, s):
    n = 90
    profile = [
        (0.22, 0),
        (0.304, 0.043),
        (0.352, 0.291),
        (0.318, 0.544),
        (0.305, 0.628),
        (0.348, 0.739),
        (0.325, 0.775),
        (0.273, 0.722),
        (0.249, 0.631),
        (0.223, 0.292),
    ]
    bag = turn("Linen", (x, y, z), profile, n)
    bag.scale = (s, s, s)
    for idx, v in enumerate(bag.data.vertices):
        a = tau * (idx % n) / n
        v.co.y += 0.062 * sin(5 * a) * v.co.y**2
        v.co.x *= 1 + 0.091 * cos(7 * a)
        v.co.z *= 1 + 0.074 * sin(7 * a - 1)
    ring("Earth", x, y + 0.595 * s, z, 0.323 * s, 0.016 * s, "y")
    for j in range(2):
        ring("Hide", x, y + 0.567 * s, z + s * 0.322, 0.064 * s, 0.011 * s, "z", 0.622).location.x += (
            (2 * j - 1) * 0.06 * s
        )


def eye(x, y, z, r, m):
    ball("Ivory", x, y, z, r)
    ball(m, x, y, z + r * 0.807, r * 0.608, r * 0.608, r * 0.251)
    ring("Bronze", x, y, z + 0.826 * r, r * 0.56, r * 0.046)
    for j in range(33):
        t = tau * j / 33
        wire(
            "Highlight" if j % 2 else "Earth",
            [
                (x + cos(t) * r * b, y + sin(t) * r * b, z + r * c)
                for b, c in [(0.238, 1.041), (0.409, 0.996), (0.53, 0.936)]
            ],
            0.009 * r,
        )
    ball("Coal", x, y, z + 1.016 * r, 0.284 * r, 0.289 * r, 0.098 * r)
    ball("Linen", x - 0.143 * r, y + 0.186 * r, z + 1.096 * r, 0.064 * r)


def vessel(i, _):
    rng = np.random.default_rng(i)
    if i in (107, 296, 297, 298, 377, 641, 744):
        plank(-0.412, 1.12)
        m = {107: "Jade", 296: "Birch", 297: "Iron", 298: "Silver", 377: "Oak", 744: "Bronze"}.get(i, "Pewter")
        if i in (107, 377):
            bowl(0, -0.41, 0, 0.933, m)
            cyl("Lake" if i == 107 else "Birch", 0, -0.081, 0, 0.741, 0.017)
            if i == 377:
                for j in range(149):
                    a = tau * j / 149 * 57
                    r = 0.688 * (j / 149) ** 0.5
                    ball(
                        "Birch" if j % 3 else "Highlight",
                        r * cos(a),
                        -0.016 - r * 0.064,
                        r * sin(a),
                        0.064,
                        0.038,
                        0.03,
                        n=12,
                    ).rotation_euler.y = j
                rod("Oak", (0.137, -0.021, 0.127), (0.956, 0.376, -0.147), 0.059)
                ball("Birch", 0.161, 0.016, 0.121, 0.225, 0.039, 0.116)
            else:
                for r in (0.126, 0.248, 0.289):
                    ring("Silver", -0.172, -0.064, 0.089, r, 0.004, "y")
        elif i in (641, 744):
            for j in range(3):
                a = tau * j / 3
                x, z = 0.593 * cos(a), 0.557 * sin(a)
                bowl(x, -0.407, z, 0.382, m)
                cyl(
                    ["Garnet", "Cobalt", "Birch"][j] if i == 641 else ["Wax", "Gold", "Earth"][j],
                    x,
                    -0.248,
                    z,
                    0.326,
                    0.015,
                )
            if i == 744:
                bottle(-0.691, -0.405, -0.528, 1.061, "Hide")
        else:
            bowl(0, -0.407, 0.186, 0.627, m)
            for x in (-0.513, -0.128, 0.27):
                goblet(x, -0.41, -0.571, m, 1.3)
            for k in S:
                for a in (0, 0.102):
                    x = k * (0.706 + a)
                    rod(m, (x, -0.373, 0.594), (x, -0.346, -0.222), 0.037)
                    if not a:
                        ball(m, x, -0.349, -0.307, 0.068, 0.027, 0.11)
                    else:
                        for b in range(3):
                            rod(m, (x, -0.35, -0.201), (x + 0.025 * (b - 1), -0.35, -0.466), 0.011)
    elif i in (46, 171, 218):
        if i == 46:
            box("Leaf", 0, 0, 0, 1.24, 1.527, 1.02, 0.078)
            for s in S:
                box("Bronze", 0, 0.736 * s, 0, 1.303, 0.096, 1.097)
                for k in S:
                    box("Gold", k * 0.544, 0, s * 0.526, 0.071, 1.41, 0.042)
                    ball("Iron", k * 0.517, -0.839, s * 0.379, 0.104)
            box("Moss", 0, 0, 0.531, 0.96, 1.26, 0.086, 0.026)
            for r in (0.149, 0.412):
                ring("Gold", 0, 0, 0.587, r, 0.026)
            for j in range(12):
                a = tau * j / 12
                rod("Bronze", (0.151 * cos(a), 0.151 * sin(a), 0.592), (0.423 * cos(a), 0.423 * sin(a), 0.592), 0.026)
            jewel(0, 0, 0.618, 0.174, "Iron")
        elif i == 218:
            chest(0, -0.479, 0, 1.55)
            box("Hide", 0, 1.056, -0.549, 1.55, 1.022, 0.119, 0.027)
            for s in S:
                box("Bronze", 0.543 * s, 1.052, -0.476, 0.093, 1.025, 0.031)
            for j in range(5):
                bottle(
                    (j - 2) * 0.272,
                    0.51,
                    0,
                    0.486 + 0.152 * cos(3 * j),
                    ["Jade", "Garnet", "Amber", "Cobalt", "Ivory"][j],
                )
        else:
            box("Iron", 0, 0, 0, 1.43, 0.632, 1.066, 0.039)
            box("Pewter", 0, 0.346, 0, 1.485, 0.083, 1.088, 0.034)
            wire("Iron", [(-0.369, 0.378, 0), (-0.32, 0.583, 0), (0.32, 0.583, 0), (0.369, 0.378, 0)], 0.051)
            jewel(0, 0.161, 0.544, 0.111, "Gold")
    elif i in (97, 335, 456, 457):
        sack(-0.16, -0.551, 0, 1.467)
        if i == 97:
            sack(0.593, -0.546, -0.188, 0.864)
        m = {97: "Pewter", 335: "Iron", 456: "Birch", 457: "Moss"}[i]
        size = 0.117 if i < 400 else 0.043
        cyl(m, -0.16, 0.429, 0, 0.412, 0.056)
        for j in range(45 if size > 0.1 else 233):
            a = tau * j * 0.618034
            r = rng.uniform(0.044, 0.372)
            x, y, z = -0.16 + r * cos(a), 0.513 - 0.212 * r, r * sin(a)
            if j % 6 == 0:
                x, y, z = 0.49 + r * cos(a), -0.542 + size, r * sin(a) + 0.411
            ball(
                m, x, y, z, size, size, size * (1 if size > 0.1 else 1.611), 20 if size > 0.1 else 12
            ).rotation_euler.y = a
        if i >= 400:
            wire("Earth", [(-0.287, -0.219, 0.501), (-0.041, 0.206, 0.501)], 0.016)
            for j in range(8):
                ball(m, -0.249 + 0.029 * j, -0.117 + 0.046 * j, 0.507, 0.054, 0.089, 0.027, n=16).rotation_euler.z = (
                    0.58 * (-1) ** j
                )
    elif i in (85, 562):
        cask(0, -0.516, 0, 1.42)
        if i == 85:
            cyl("Lake", 0, 0.914, 0, 0.354, 0.014)
            tilt(87, 28, 4)
            for k in S:
                for s in S:
                    rod("Birch", (0.448 * k, -0.75, s * 0.455), (-0.223 * k, -0.287, s * 0.455), 0.099)
            jewel(0.276, -0.071, 0.925, 0.062, "Oak")
            return
        cyl("Lake", 0, 0.909, 0, 0.354, 0.008)
        for j in range(9):
            box("Oak", 0, j * 0.097 - 0.716, -0.528, 1.72, 0.092, 0.073)
        wire("Pewter", [(0.723, 1.572, -0.414), (0.723, 1.146, -0.414), (0.121, 1.081, -0.109)], 0.092)
    elif i in (219, 307):
        from blender_hearth import still

        return still(i)
    elif i in (29, 131, 170, 449, 450, 451, 473, 522, 699):
        plank(-0.561, 1.059)
        if i == 29:
            turn(
                "Bronze",
                (0, -0.559, 0),
                [(0.412, 0), (0.653, 0.091), (0.625, 0.282), (0.416, 0.452), (0.147, 0.563), (0.138, 0.683)],
            )
            ring("Gold", 0, 0.109, 0, 0.138, 0.021, "y")
            ball("Amber", 0, 0.392, 0, 0.12, 0.27, 0.121)
            ring("Bronze", -0.593, -0.154, 0, 0.273, 0.044)
        elif i == 131:
            bowl(0, -0.56, 0, 0.68, "Pewter")
            cyl("Wax", 0, -0.265, 0, 0.581, 0.044)
            rod("End", (0, -0.271, 0), (0.342, 0.88, 0), 0.071)
        elif i == 170:
            bottle(0, -0.56, -0.294, 1.632, "Leaf")
            for k in S:
                goblet(0.51 * k, -0.559, 0.348, "Silver", 1.594)
        elif i == 522:
            for j in S:
                turn(
                    "Slate" if j < 0 else "Pewter",
                    (0.417 * j, -0.559, 0),
                    [
                        (0.213, 0),
                        (0.252, 0.086),
                        (0.178, 0.142),
                        (0.36, 0.771),
                        (0.326, 0.922),
                        (0.241, 1),
                        (0.377, 1.055),
                        (0.278, 1.162),
                        (0.044, 1.244),
                    ],
                )
                for y, r in ((0.49, 0.37), (0.228, 0.361), (-0.411, 0.188)):
                    ring("Gold", j * 0.417, y, 0, r, 0.019, "y")
                ball("Gold", 0.417 * j, 0.717, 0, 0.065)
        else:
            m = {449: "Amber", 450: "Garnet", 451: "Earth", 473: "Moss", 699: "Iron"}[i]
            bottle(0.326, -0.548, 0, 1.535, m)
            if i == 449:
                eye(-0.431, -0.137, 0.146, 0.416, "Highlight")
            elif i == 451:
                ball("Coal", -0.438, 0.028, 0, 0.222, 0.323, 0.25)
                for k in S:
                    for j in range(4):
                        wire(
                            "Iron",
                            [
                                (-0.438, 0.126 - j * 0.092, 0),
                                (-0.438 + k * 0.357, 0.316 - j * 0.147, 0.197),
                                (-0.438 + k * 0.466, 0.126 - j * 0.188, 0.278),
                            ],
                            0.026,
                        )
            elif i == 450:
                for k in S:
                    for j in range(3):
                        ball(
                            "Coal",
                            -0.419 + k * (0.141 + j * 0.123),
                            0.266 + j * 0.089,
                            0,
                            0.149,
                            0.291 - j * 0.038,
                            0.061,
                        ).rotation_euler.z = (
                            -k * 0.36
                        )
                ball("Earth", -0.419, 0.112, 0, 0.136, 0.25, 0.145)
            elif i == 473:
                ball("Ivory", -0.378, 0.27, 0, 0.228, 0.329, 0.212)
                for k in S:
                    ball("Coal", -0.378 + 0.086 * k, 0.316, 0.198, 0.042, 0.057, 0.029)
                wire(
                    "Ivory",
                    [(-0.392, 0.227, 0), (-0.562, -0.182, 0), (-0.431, -0.351, 0.033), (-0.703, -0.524, 0.033)],
                    0.116,
                )
            else:
                ball("Iron", 0.271, -0.004, 0.048, 0.592, 0.585, 0.587)
                for j in range(3):
                    ring("Bronze", 0.271, -0.223 + j * 0.22, 0.048, 0.59 if j == 1 else 0.556, 0.024, "y")
    elif i in (354, 358, 637, 643, 665, 666, 674, 678, 537):
        if i == 354:
            turn(
                "Ivory", (0, 0, 0), [(0.026, -0.694), (0.716, -0.131), (0.745, -0.043), (0.641, 0.073), (0.146, 0.208)]
            )
            ring("Cobalt", 0, 0.044, 0, 0.676, 0.052, "y")
            cyl("End", 0, 0.451, 0, 0.071, 0.656)
        elif i == 358:
            ball("Gold", 0, 0, 0, 0.93, 0.677, 0.371)
            ball("Jade", 0, 0.015, 0.143, 0.842, 0.589, 0.383)
            ring("Gold", 0, 0.029, 0.342, 0.707, 0.027, "z", 0.686)
            jewel(0.054, 0.026, 0.514, 0.218, "Cobalt")
        elif i == 643:
            plank(-0.45, 1)
            for j in range(3):
                a = tau * j / 3 + pi / 2
                x, z = 0.531 * cos(a), 0.531 * sin(a)
                ball(["Jade", "Wax", "Gold"][j], x, -0.079, z, 0.369)
                for k in S:
                    ring("Highlight", x, -0.079, z, 0.368, 0.021).rotation_euler.y = k * 0.851
        elif i in (665, 666):
            turn(
                "Pewter" if i == 665 else "Oak",
                (0, 0, 0),
                [(0.018, -0.741), (0.317, 0.017), (0.296, 0.231), (0.082, 0.327), (0.063, 0.462)],
            )
            for j in range(11):
                ring("Linen" if i == 666 else "Gold", 0, -0.492 + j * 0.047, 0, 0.119 + j * 0.018, 0.016, "y")
            if i == 665:
                for j in range(9):
                    ring("Iron", 0, 0.496 + j * 0.072, 0, 0.058, 0.012, "x" if j % 2 else "z")
            else:
                cyl("End", 0, 0.608, 0, 0.048, 0.712)
        elif i == 674:
            turn(
                "Silver",
                (0, 0, 0),
                [
                    (0.544, -0.689),
                    (0.415, 0.386),
                    (0.351, 0.469),
                    (0.203, 0.543),
                    (0.019, 0.561),
                    (0.022, 0.52),
                    (0.322, 0.409),
                    (0.372, 0.353),
                    (0.483, -0.689),
                ],
                closed=True,
            )
            for j in range(10):
                for a in np.arange(28) * tau / 28 + 0.107 * (j % 2):
                    r = 0.513 - j * 0.01
                    ball("Iron", r * cos(a), -0.502 + 0.085 * j, r * sin(a), 0.024, n=10)
            ring("Gold", 0, -0.588, 0, 0.532, 0.033, "y")
            tilt(-22, -13, -57)
            return
        elif i == 678:
            bowl(0, -0.569, 0, 0.863, "Oak")
            ball("Felt", 0, -0.241, 0, 0.758, 0.618, 0.758)
            for j in range(8):
                t = j * tau / 8
                wire(
                    "Gold",
                    [
                        (0.761 * cos(t) * sin(a), -0.241 + 0.621 * cos(a), 0.761 * sin(t) * sin(a))
                        for a in np.linspace(0, pi * 0.5, 30)
                    ],
                    0.008,
                )
                end = (0.584 * cos(t), rng.uniform(0.532, 0.907), 0.413 * sin(t))
                rod("Silver", (0, -0.124, 0), end, 0.012)
                ball(["Garnet", "Silver", "Jade"][j % 3], *end, 0.043)
        else:
            turn(
                "Oak",
                (0, -0.879, 0),
                [(0.478, 0), (0.48, 0.083), (0.309, 0.164), (0.201, 0.17), (0.172, 0.495), (0.414, 0.566)],
            )
            ring("Gold", 0, -0.733, 0, 0.342, 0.024, "y")
            if i == 637:
                eye(0, 0.435, 0, 0.77, "Jade")
                cyl("Slate", 0, -0.886, 0, 1.059, 0.156)
                ring("Bronze", 0, -0.863, 0, 1.059, 0.021, "y")
                tilt(4, 15, -6)
                return
            else:
                skull(0, 0.364, 0, 0.822, "Granite")
                flowers(0, -0.074, 0.611, 0.242, "Wax", rng)
    elif i == 596:
        turn(
            "Pewter",
            (0, 0, 0),
            [
                (1, -0.47),
                (1, -0.34),
                (0.224, 0.342),
                (0.224, 0.937),
                (0.183, 0.937),
                (0.183, 0.339),
                (0.943, -0.374),
                (0.943, -0.47),
            ],
            4,
            False,
            True,
        ).rotation_euler.y = 0.785
        for y in (0.464, 0.837):
            ring("Iron", 0, y, 0, 0.227, 0.026, "y")
    elif i == 129:
        plank(-0.4, 1)
        for j in range(81):
            wire(
                "Iron",
                [
                    (0.611 * cos(t + j * 0.32), -0.328 + j * 0.006 + 0.042 * sin(8 * t), 0.419 * sin(t + j * 0.32))
                    for t in np.linspace(0, tau, 49)
                ],
                0.037,
                True,
            )
    else:
        m = {599: "Granite", 602: "Iron", 605: "Silver", 606: "Pewter", 609: "Slate", 610: "Lime", 612: "Lake"}[i]
        for j in range(6):
            box("Oak", 0, -0.449, (j - 2.5) * 0.177, 1.21, 0.118, 0.173)
        for k in S:
            box("Oak", 0.594 * k, -0.287, 0, 0.066, 0.346, 1.143)
            box("Oak", 0, -0.287, 0.552 * k, 1.252, 0.346, 0.065)
            for j in S:
                box("Pewter", 0.619 * k, -0.228, 0.572 * j, 0.11, 0.351, 0.096)
        for j in range(6 if i in (599, 605, 606) else 1):
            a = j * tau / 6
            r = 0.337 if i in (599, 605, 606) else 0
            ball(m, r * cos(a), -0.027, r * sin(a), 0.179 if r else 0.421)
        if i in (605, 609):
            sack(0.259, -0.253, -0.271, 0.992)
    tilt(36 if i in (107, 296, 297, 298, 377, 641, 744, 643, 129) else 18, -17, 0)


RECIPES["vessel"] = vessel


def skull(x, y, z, s, m):
    ball(m, x, y + 0.203 * s, z, 0.571 * s, 0.615 * s, 0.577 * s)
    ball(m, x, y - 0.101 * s, z + 0.262 * s, 0.458 * s, 0.396 * s, 0.365 * s)
    ball(m, x, y - 0.514 * s, z + 0.207 * s, 0.398 * s, 0.181 * s, 0.363 * s)
    for k in S:
        ball(
            "Coal", x + k * 0.234 * s, y + 0.071 * s, z + 0.561 * s, 0.18 * s, 0.194 * s, 0.092 * s
        ).rotation_euler.z = (k * 0.236)
        ball(m, x + k * 0.239 * s, y + 0.216 * s, z + 0.51 * s, 0.251 * s, 0.094 * s, 0.135 * s).rotation_euler.z = (
            k * 0.288
        )
        ball(m, x + k * 0.382 * s, y - 0.134 * s, z + 0.37 * s, 0.164 * s, 0.13 * s, 0.199 * s)
        ball(
            "Coal", x + k * 0.043 * s, y - 0.197 * s, z + 0.608 * s, 0.044 * s, 0.091 * s, 0.052 * s
        ).rotation_euler.z = (k * 0.291)
    for j in range(10):
        a = (j - 4.5) * 0.239
        for k in S:
            box(
                "Ivory",
                x + 0.297 * s * sin(a),
                y + s * (-0.419 + k * 0.068),
                z + s * (0.292 + 0.319 * cos(a)),
                0.071 * s,
                0.126 * s,
                0.105 * s,
                0.021 * s,
            ).rotation_euler.y = a


def limb(m, a, b, r):
    from mathutils import Vector

    a, b = Vector(a), Vector(b)
    ob = ball(m, *((a + b) * 0.5), r, (b - a).length * 0.55 + r * 0.45, r * 0.912)
    ob.rotation_euler = (b - a).to_track_quat("Y", "Z").to_euler()


def animal(i):
    cat = i in (494, 496, 591)
    hare = i == 660
    bear = i == 618
    raised = i == 495
    m = {494: "Coal", 496: "Coal", 591: "Hide", 618: "Earth", 660: "Birch"}.get(i, "Oak")
    y = 0.051 if not raised else 0.307
    ball(m, 0, y, 0, 0.683, 0.363 if bear or hare else 0.27, 0.366 if bear else 0.262).rotation_euler.z = (
        0.54 if raised else -0.116
    )
    if raised:
        chest(0.853, -0.764, 0, 0.826)
    limb(m, (0.412, y, 0), (0.591, y + 0.33, 0), 0.215)
    ball(m, 0.629, y + 0.333, 0, 0.256, 0.252, 0.246)
    for k in S:
        z = k * 0.169
        if hare:
            limb(m, (0.548, y + 0.491, z * 0.577), (0.254, y + 1.095, z * 1.54), 0.091)
            limb("Hide", (0.589, y + 0.501, z * 0.604), (0.379, y + 1.016, z * 1.43), 0.051)
        elif bear:
            ball(m, 0.495, y + 0.512, z, 0.084)
        elif cat:
            turn(m, (0.582, y + 0.45, z), [(0.112, 0), (0.109, 0.071), (0.017, 0.216)], 32).rotation_euler.x = k * 0.31
        else:
            limb("Earth", (0.534, y + 0.539, z), (0.416, y + 0.327, z * 1.543), 0.096)
        ball("Highlight" if cat else "Coal", 0.818, y + 0.385, z * 0.813, 0.041)
        ball("Coal", 0.846, y + 0.385, z * 0.839, 0.019, 0.032, 0.024)
        ball("Ivory", 0.862, y + 0.406, z * 0.845, 0.008)
        for rear in (False, True):
            x = -0.416 if rear else 0.412
            h = -0.72 if not raised or rear else -0.208
            ankle = x + 0.21 if raised and not rear else x - 0.057 * k
            knee = (x + (0.103 if rear else -0.021), y - 0.311 if not raised or rear else 0.04, z)
            limb(m, (x, y - (0.278 if raised and rear else 0), z * 0.89), knee, 0.16 if rear or bear else 0.103)
            limb(m, knee, (ankle, h, z), 0.087 if rear or bear else 0.066)
            ball(m, ankle + 0.073, h, z, 0.171 if hare else 0.124, 0.073, 0.086)
            for j in range(3):
                ball("Earth", ankle + 0.161, h - 0.02, z + 0.04 * (j - 1), 0.037, 0.031, 0.023, n=16)
    ball(m, 0.864, y + 0.264, 0, 0.131 if cat or hare else 0.221, 0.119, 0.143)
    ball("Coal", 0.974 if cat or hare else 1.041, y + 0.297, 0, 0.07, 0.055, 0.074)
    if cat or hare:
        for k in S:
            for j in range(4):
                wire("Ivory", [(0.932, y + 0.246, k * 0.109), (0.977, y + 0.208 + j * 0.03, k * 0.409)], 0.003)
    if hare or bear:
        ball("Linen" if hare else m, -0.606, y + 0.076, 0, 0.151)
    else:
        wire(
            m,
            [(-0.532 - 0.472 * sin(t), y + 0.051 + 0.628 * t / 2, 0.091 * cos(t)) for t in np.linspace(0, 2.14, 36)],
            0.043 if cat else 0.065,
        )
    if bear:
        ball("Wax", -0.046, 0.237, 0, 0.413, 0.247, 0.387)
        for k in S:
            wire("Gold", [(0.329 * cos(t), 0.224 + 0.152 * sin(t), k * 0.391) for t in np.linspace(pi, tau, 58)], 0.017)
    elif not (cat or hare):
        ring("Hide", 0.542, y + 0.154, 0, 0.232, 0.032, "y")
        jewel(0.549, y + 0.121, 0.243, 0.037, "Gold")
    if i in (495, 496, 494):
        plank(-0.79, 1.257)
        if i == 496:
            ball("Garnet", 0.593, -0.584, 0.595, 0.209)
        if i == 494:
            cyl("Ivory", 0, 0, -0.619, 1.064, 0.074).rotation_euler.x = pi / 2
    tilt(14, -28 if i in (494, 591, 496) else -19, 0)


def statue(i):
    from blender_diorama import arch

    robed = i in (241, 507)
    stone = {15: "Lime", 241: "Ivory", 355: "Bronze", 507: "Lime"}[i]
    trim = "Gold" if i in (15, 241, 507) else "Pewter"
    # Turned plinth and inlaid edge.
    turn("Granite", (0, 0, 0), [(0.583, -1.141), (0.582, -1.057), (0.487, -1.016), (0.483, -0.973), (0.427, -0.942)])
    ring(trim, 0, -1.054, 0, 0.578, 0.013, "y")
    if i == 241:
        arch(0, -1.031, -0.43, 0.577, 1.621, "Granite")
        for k in S:
            for j in range(9):
                jewel(k * 0.537, -0.891 + j * 0.193, -0.347, 0.031, "Cobalt")
    if robed:
        ring(trim, 0, 0.813, -0.201, 0.26, 0.021)
        for j in range(21):
            a = tau * j / 21
            ball(trim, 0.257 * cos(a), 0.813 + 0.257 * sin(a), -0.18, 0.014, n=16)
        if i == 507:
            for k in S:
                for j in range(15):
                    limb(
                        "Linen", (0.156 * k, 0.353, -0.163), ((0.62 + 0.021 * j) * k, -0.351 + 0.106 * j, -0.184), 0.074
                    )
    if i != 241:
        for k in S:
            hip = (0.119 * k, 0.075, 0)
            knee = (0.152 * k, -0.417, 0.036 if k == 1 else 0.217)
            ankle = (0.171 * k, -0.847, -0.137 if k == 1 else 0.162)
            limb(stone, hip, knee, 0.108)
            limb(stone, knee, ankle, 0.077)
            ball(stone, *knee, 0.083)
            ball(stone, ankle[0], -0.89, ankle[2] + 0.075, 0.078, 0.068, 0.166)
            if i == 355:
                for j in range(4):
                    ring(trim, ankle[0], -0.796 + j * 0.052, ankle[2] + 0.023 * j, 0.081, 0.013, "y")
    bottom = -0.935 if robed else -0.276
    profile = [
        (0.428 if robed else 0.294, bottom),
        (0.421 if robed else 0.287, bottom + 0.047),
        (0.245, 0.005),
        (0.191, 0.199),
        (0.186, 0.25),
        (0.258, 0.399),
        (0.25, 0.513),
        (0.187, 0.56),
        (0.079, 0.608),
        (0.081, 0.699),
    ]
    torso = turn(stone, (0, 0, 0), profile, 128)
    torso.scale.z = 0.739
    for j in range(31):
        a = tau * j / 31
        wire(
            stone,
            [(r * cos(a + y * 0.196), y, r * 0.747 * sin(a + y * 0.196)) for r, y in profile[:4]],
            0.018 + 0.006 * cos(3 * a),
        )
    ring(trim, 0, 0.192, 0, 0.197, 0.022, "y", 0.738)
    jewel(0, 0.193, 0.151, 0.048, "Garnet")
    for j in range(9):
        t = j / 8
        ball(trim, 0.326 * (t - 0.5), 0.576 - 0.094 * sin(pi * t), 0.167, 0.017, n=16)
    ball(stone, 0, 0.779, 0, 0.131, 0.161, 0.137)
    ball(stone, 0, 0.721, 0.048, 0.099, 0.096, 0.102)
    ball(stone, 0, 0.761, 0.141, 0.019, 0.038, 0.029)
    wire("Earth", [(-0.039, 0.709, 0.142), (0, 0.705, 0.151), (0.039, 0.709, 0.142)], 0.004)
    for k in S:
        ball("Earth", k * 0.047, 0.791, 0.132, 0.023, 0.009, 0.008, n=22)
        ball(stone, k * 0.049, 0.812, 0.127, 0.036, 0.012, 0.018)
        ball(stone, k * 0.126, 0.773, 0, 0.022, 0.042, 0.022)
        for j in range(6):
            limb(
                "Birch" if i == 15 else stone,
                (0.048 * k, 0.914, -0.062),
                (0.139 * k, 0.586 + 0.031 * j, -0.124 + 0.04 * j),
                0.033,
            )
        elbow = (k * 0.311, 0.292, 0.114)
        wrist = (k * 0.037, 0.443, 0.286)
        if i == 15:
            elbow = (k * 0.335, 0.727 if k > 0 else 0.213, 0.122)
            wrist = (k * 0.157, 0.921 if k > 0 else 0.063, 0.123)
        if i == 355:
            elbow = (k * 0.285, 0.213, 0.033)
            wrist = (k * 0.373, 0.127, 0.342)
        limb(stone, (k * 0.203, 0.491, 0), elbow, 0.084)
        limb(stone, elbow, wrist, 0.062)
        ball(stone, *wrist, 0.051, 0.075, 0.062)
        for j in range(4):
            ball(stone, wrist[0] + (j - 1.5) * 0.021, wrist[1] + 0.064, wrist[2] + 0.024, 0.012, 0.046, 0.018, n=16)
        if i == 355:
            ball("Pewter", k * 0.241, 0.48, 0.022, 0.106, 0.079, 0.137)
            for j in range(3):
                ring("Gold", k * 0.241, 0.48 + j * 0.019, 0.026, 0.094, 0.009, "y")
    if i == 355:
        cyl("Iron", 0, 0.853, 0, 0.172, 0.037)
        ball("Iron", 0, 0.894, 0, 0.133, 0.096, 0.14)
        jewel(0, 0.904, 0.142, 0.033, "Gold")
    if i == 241:
        ball("Linen", 0, 0.844, -0.091, 0.188, 0.191, 0.121)
        for k in S:
            limb("Linen", (0.107 * k, 0.921, -0.023), (0.219 * k, 0.493, -0.077), 0.064)
    tilt(8, -17 if i != 241 else -7, 0)


def figures(i, source):
    if i in (15, 241, 355, 507):
        return statue(i)
    if i in (493, 494, 495, 496, 591, 618, 660):
        animal(i)
        return
    if i in (508, 550, 554, 636):
        m = "Birch" if i == 636 else "Ivory"
        skull(0, 0, 0, 1, m)
        if i == 554:
            cyl("Linen", 0, 1.049, 0, 0.179, 0.689)
            for j in range(19):
                a = j * tau / 19
                ball(
                    "Linen",
                    0.17 * cos(a),
                    1.211 + 0.051 * sin(6 * a),
                    0.17 * sin(a),
                    0.035,
                    0.167 + 0.114 * cos(j * 2),
                    0.039,
                )
            ball("Amber", 0, 1.539, 0, 0.064, 0.156, 0.061)
        if i == 508:
            for k in S:
                skull(k * 0.773, -0.14, -0.041, 0.568, "Granite")
                rod("End", (k * 0.873, -1.071, -0.183), (k * 0.873, 0.893, -0.183), 0.066)
                ball("Pewter", k * 0.873, 0.934, -0.183, 0.099, 0.211, 0.086)
        if i == 636:
            ring("Gold", 0, 0.364, 0, 0.594, 0.039, "y")
            jewel(0, 0.431, 0.56, 0.131, "Garnet")
    elif i == 654:
        box("Felt", 0, -0.272, 0, 1.602, 0.518, 1.119, 0.161)
        for j in range(14):
            a = (j - 6.5) * pi / 14
            m = "Gold" if j in (5, 10) else "Birch" if j % 3 == 0 else "Ivory"
            box(
                m, 0.651 * sin(a), 0.149, 1.036 * cos(a) - 0.614, 0.146, 0.376 + 0.064 * cos(9 * j), 0.21, 0.052
            ).rotation_euler.y = a
    elif i == 497:
        ball("Birch", 0, 0, 0, 0.344, 0.446, 0.205)
        cyl("Hide", 0, -0.534, 0, 0.277, 0.339)
        ring("Bronze", 0, -0.385, 0, 0.282, 0.042, "y")
        for j in range(4):
            x = (j - 1.5) * 0.158
            top = 1.019 if j == 0 else 0.478 - j * 0.051
            limb("Birch", (x, 0.145, 0), (x, top, 0.074), 0.088)
            if j:
                limb("Birch", (x, top, 0.068), (x, 0.092, 0.278), 0.087)
            else:
                ball("Ivory", x, top - 0.029, 0.155, 0.057, 0.093, 0.016)
        limb("Birch", (-0.233, -0.103, 0), (-0.069, 0.169, 0.314), 0.127)
    elif i == 628:
        plank(-0.842, 0.771, "Slate")
        turn(
            "Granite",
            (0, 0, 0),
            [(0.523, -0.833), (0.552, -0.671), (0.298, 0.526), (0.151, 0.734), (0.039, 1.051)],
            7,
            False,
        )
        for j in range(4):
            ring("Iron", 0, -0.501 + j * 0.166, 0, 0.536 - j * 0.039, 0.025, "y")
        jewel(0, -0.017, 0.421, 0.114, "Oxide")
    elif i == 629:
        ball("Bronze", 0, 0, 0, 0.619, 0.912, 0.424)
        ball("Gold", 0, -0.111, 0.397, 0.102, 0.36, 0.221)
        for k in S:
            ball("Oxide", 0.286 * k, 0.123, 0.357, 0.214, 0.094, 0.09).rotation_euler.z = k * 0.183
            ball("Garnet", 0.286 * k, 0.127, 0.432, 0.073)
            for j in range(4):
                wire(
                    ["Gold", "Wax", "Jade", "Gold"][j],
                    [
                        (0.018 * k, 0.217 + j * 0.111, 0.426),
                        (0.266 * k, 0.443 + j * 0.117, 0.381 - j * 0.049),
                        (0.539 * k, 0.317 + j * 0.096, 0.171),
                    ],
                    0.036,
                )
        ball("Wax", 0, -0.486, 0.352, 0.221, 0.074, 0.061)
    elif i == 749:
        box("Wax", 0, -0.716, 0, 1.35, 0.187, 0.894, 0.093)
        for k in S:
            box("Gold", 0, -0.716, k * 0.444, 1.341, 0.029, 0.016)
        ball("Highlight", 0, -0.485, 0, 0.114)
        wire(
            "Gold",
            [
                (0, -0.197, 0),
                (0, -0.044, 0),
                *[(0.414 * cos(t), 0.427 + 0.471 * sin(t), 0) for t in np.linspace(-pi / 2, pi, 56)],
            ],
            0.109,
        )
    else:
        m = {53: "Birch", 668: "Hide"}[i]
        if i != 668:
            plank(-0.976, 0.633, "Oak" if i == 53 else "Granite")
        if i == 53:
            rod("End", (0, -0.981, -0.153), (0, 0.436, -0.153), 0.089)
        for k in S:
            limb(m, (0.123 * k, -0.166, 0), (0.181 * k, -0.838, 0.068 * k), 0.102)
            ball(m, 0.184 * k, -0.905, 0.077 * k + 0.057, 0.121, 0.086, 0.161)
        ball(m, 0, 0.176, 0, 0.286, 0.431, 0.171)
        ring("Gold" if i != 668 else "Earth", 0, 0.042, 0, 0.235, 0.034, "y", 0.744)
        ball(m, 0, 0.715, 0, 0.211, 0.253, 0.192)
        for k in S:
            ball("Coal", k * 0.079, 0.749, 0.18, 0.021)
            wrist = (
                k * (0.663 if i in (53, 668) else 0.278),
                {53: 0.48, 668: 0.688, 15: 0.781 if k > 0 else -0.149, 355: 0.162}.get(i, 0.22),
                0.182,
            )
            elbow = (k * 0.464, 0.451 if i in (53, 668) else 0.258, 0.108)
            limb(m, (k * 0.187, 0.468, 0), elbow, 0.085)
            limb(m, elbow, wrist, 0.077)
            ball(m, *wrist, 0.085)
        ball(m, 0, 0.684, 0.193, 0.04, 0.064, 0.049)
        if i == 53:
            cyl("Birch", 0, 0.877, 0, 0.321, 0.049)
            cyl("Birch", 0, 0.963, 0, 0.197, 0.188)
            jewel(0, 0.244, 0.162, 0.122, "Wax")
        if i == 668:
            for j in range(7):
                a = tau * j / 7
                end = (0.486 * cos(a), 0.194 + 0.611 * sin(a), 0.404)
                rod("Pewter", (0, 0.171, 0.081), end, 0.011)
                ball(["Garnet", "Cobalt", "Gold"][j % 3], *end, 0.039)
    tilt(25 if i == 654 else 9, -24 if i in (550, 554, 497) else -13, 7 if i == 668 else 0)


RECIPES["figures"] = figures


def textiles(i, _):
    if i in (346, 531, 694):
        m = "Gold" if i == 694 else "Hide"
        for j in range(2 if i == 531 else 1):
            ob = turn(
                m, (0, j * 0.248, 0), [(0.91, -0.114), (0.91, 0.114), (0.869, 0.114), (0.869, -0.114)], 128, True, True
            )
            ob.scale.z = 0.68
            for k in S:
                ring("Gold" if i != 694 else "Garnet", 0, 0.082 * k + j * 0.248, 0, 0.913, 0.009, "y", 0.68)
            for a in np.arange(56) * tau / 56:
                ball("Bronze", 0.911 * cos(a), j * 0.248, 0.619 * sin(a), 0.014, n=12)
            for k in S:
                box("Gold", 0.164 * k, j * 0.248, 0.631, 0.053, 0.306, 0.079)
                box("Gold", 0, j * 0.248 + 0.124 * k, 0.636, 0.343, 0.049, 0.075)
            jewel(0, j * 0.248, 0.661, 0.079, "Wax" if i == 346 else "Gold")
        tilt(22, -18, 19 if i != 694 else -27)
    elif i == 264:
        for k in S:
            a, b = np.meshgrid(np.arange(129) * tau / 128, np.linspace(0, 1, 12))
            x = k * (0.339 + np.cos(a) * (0.223 + 0.156 * b))
            y = np.sin(a) * (0.095 + b * 0.149) + 0.151 * (abs(x) - 0.323)
            z = 0.317 - 0.66 * x * x
            grid("Coal", "Coal", x, y, z, (0, 0, -0.047))
            wire("Gold", list(zip(x[-1], y[-1], z[-1])), 0.008, True)
        wire(
            "Coal",
            [(0.666 * cos(a), 0.02 + 0.063 * cos(2 * a), -0.094 + 0.421 * sin(a)) for a in np.linspace(pi, 2 * pi, 75)],
            0.029,
        )
        tilt(16, -11, 13)
    elif i == 619:
        for j in range(10):
            a = np.linspace(0, tau, 124)
            wire(
                "Linen",
                [(0.328 * cos(t) + 0.024 * j, 0.755 * sin(t), 0.033 * j + 0.055 * cos(2 * t + j)) for t in a],
                0.035,
                True,
            )
        for j in range(9):
            ring("Earth", 0.112, 0.549 + j * 0.029, 0.142, 0.36, 0.018, "y", 0.686)
        tilt(11, -27, 7)
    elif i == 690:
        for k in S:
            x = 0.287 * k
            turn(
                "Linen",
                (x, 0, 0),
                [
                    (0.176, -0.576),
                    (0.218, -0.393),
                    (0.207, 0.312),
                    (0.239, 0.617),
                    (0.243, 0.712),
                    (0.191, 0.712),
                    (0.185, 0.617),
                    (0.164, -0.329),
                ],
            )
            ball("Linen", x, -0.482, 0.256, 0.224, 0.192, 0.466)
            for j in range(3):
                ring("Moss", x, 0.514 + 0.061 * j, 0, 0.243, 0.016, "y")
            for j in range(24):
                t = tau * j / 24
                wire(
                    "Linen",
                    [
                        (x + r * cos(t), y, r * sin(t))
                        for y, r in [(-0.321, 0.216), (0.316, 0.206), (0.624, 0.243), (0.716, 0.246)]
                    ],
                    0.008,
                )
        tilt(16, -48, 0)
    elif i == 552:
        bottle(0, -0.747, 0, 1.147, "Silver")
        for j in range(42):
            y = 0.369 + 0.026 * j
            r = 0.064 + 0.004 * j
            ball("Linen" if j % 3 else "Pewter", 0.16 * sin(y * 7) - 0.084, y, 0.06 * cos(y * 12), r, r, r, n=30)
        tilt(8, -12, 0)
    else:
        cloak = i in (558, 691)
        m = {121: "Linen", 551: "Linen", 558: "Amethyst", 691: "Earth", 692: "Hide", 693: "Oak"}[i]
        profiles = [
            (-0.921, 0.716 if cloak else 0.516),
            (-0.891, 0.716 if cloak else 0.516),
            (-0.282, 0.571 if cloak else 0.386),
            (0.021, 0.444 if cloak else 0.33),
            (0.391, 0.458),
            (0.578, 0.493),
            (0.66, 0.402),
            (0.758, 0.196),
        ]
        a, h = np.meshgrid(
            np.linspace(-pi + 0.457 if cloak else -pi, pi - 0.457 if cloak else pi, 181), np.linspace(-0.921, 0.758, 72)
        )
        radius = np.interp(h, np.array(profiles)[:, 0], np.array(profiles)[:, 1]) * (
            1 + 0.067 * np.cos(a * 17 + h) + 0.024 * np.cos(a * 31 - h * 4)
        )
        x = radius * np.sin(a)
        z = -radius * 0.706 * np.cos(a)
        y = h + 0.027 * np.sin(9 * a) * (1 - h) * 0.5
        grid("Gored garment", m, x, y, z, (0, -0.021, -0.012))
        for j in [0, 2, -1]:
            wire("Gold" if i in (558, 693) else "Birch", list(zip(x[j], y[j], z[j])), 0.01)
        for j in [0, -1]:
            wire("Gold" if cloak else "Earth", list(zip(x[:, j], y[:, j], z[:, j])), 0.013)
        if i in (551, 692, 693):
            for k in S:
                limb(m, (k * 0.392, 0.537, 0), (k * 0.604, -0.363 if i == 551 else 0.192, 0), 0.145)
                ring("Bronze", k * 0.571, -0.283 if i == 551 else 0.221, 0, 0.146, 0.024, "y")
            for j in range(7):
                jewel(0, 0.586 - j * 0.091, 0.333 - 0.012 * j, 0.028, "Bronze")
        if i == 121:
            box("Linen", 0, 0.283, 0.323, 0.6, 0.682, 0.038)
            for k in S:
                wire("Linen", [(0.27 * k, 0.602, 0.335), (0.218 * k, 0.786, -0.085), (0.362 * k, 0.138, -0.153)], 0.046)
        if cloak:
            jewel(0, 0.576, 0.314, 0.089, "Jade")
            wire("Gold", [(-0.169, 0.628, 0.272), (0, 0.576, 0.314), (0.169, 0.628, 0.272)], 0.019)
            ball(m, 0, 0.786, -0.084, 0.31, 0.336, 0.292)
            ball("Oxide", 0, 0.836, 0.128, 0.211, 0.218, 0.092)
        if not cloak and i != 551:
            ring("Hide", 0, -0.032, 0, 0.398, 0.052, "y", 0.741)
            jewel(0, -0.029, 0.333, 0.061, "Gold")
        if i == 693:
            for j in range(26):
                t = tau * j / 26
                rod("Iron", (0.399 * cos(t), -0.273, 0.31 * sin(t)), (0.533 * cos(t), -0.926, 0.423 * sin(t)), 0.084)
        tilt(9, -19, 0)


RECIPES["textiles"] = textiles
