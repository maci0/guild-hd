"""Miniature rooms and exteriors assembled from separate timbers, stone and fittings."""

import math
from math import cos, pi, sin

import numpy as np
from blender_solid import S, ball, bottle, box, cyl, grid, jewel, ring, rod, turn, wire
from blender_workshop import tilt


def table(x, y, z, w=1, h=0.58, d=0.62, cloth=False):
    for s in S:
        for t in S:
            turn(
                "End",
                (x + s * (w / 2 - 0.061), y, z + t * (d / 2 - 0.064)),
                [(0.044, 0), (0.057, 0.042), (0.033, 0.084), (0.042, 0.71 * h), (0.055, 0.76 * h), (0.042, h)],
                32,
            )
        box("Oak", x, y + h - 0.067, z + s * (d / 2 - 0.065), w - 0.08, 0.098, 0.05)
    for j in range(6):
        box("Birch", x, y + h, z + (j - 2.5) * d / 6, w, 0.064, d / 6 - 0.003, 0.008)
    if cloth:
        box("Felt", x, y + h + 0.043, z, w * 0.44, 0.028, d + 0.016)
        box("Felt", x, y + h - 0.082, z + d * 0.5, w * 0.44, 0.256, 0.029)
        box("Gold", x, y + h - 0.177, z + d * 0.5 + 0.017, w * 0.44, 0.009, 0.006)


def chest(x, y, z, w=0.67):
    box("Oak", x, y + 0.316 * w, z, w, 0.636 * w, 0.661 * w, 0.034)
    for v in (-0.239, 0.239):
        box("Iron", x + v * w, y + 0.321 * w, z, 0.068 * w, 0.663 * w, 0.675 * w, 0.009)
        for h in [0.114, 0.462]:
            ball("Gold", x + v * w, y + h * w, z + 0.338 * w, 0.011)
    box("Oxide", x, y + 0.473 * w, z + 0.332 * w, w, 0.022, 0.014)
    box("Bronze", x, y + 0.446 * w, z + 0.349 * w, 0.16 * w, 0.222 * w, 0.037)
    jewel(x, y + 0.443 * w, z + 0.368 * w, 0.036 * w, "Oxide")


def window(x, y, z, w, h, i):
    box("Oxide", x, y, z, w + 0.087, h + 0.098, 0.094)
    box("Amber" if i % 3 == 0 else "Lake", x, y, z + 0.054, w, h, 0.027)
    for s in S:
        box("End", x + s * w / 2, y, z + 0.101, 0.059, h, 0.082)
        box("Oak", x, y + s * h / 2, z + 0.094, w + 0.136, 0.057, 0.156)
    for j in range(1, 4):
        box("Iron", x + w * (j / 4 - 0.5), y, z + 0.084, 0.02, h, 0.026)
        box("Iron", x, y + h * (j / 4 - 0.5), z + 0.083, w, 0.019, 0.027)
    for j in [-1, 1]:
        wire("Gold", [(x + j * w * 0.486, y - h * 0.47, z + 0.09), (x - j * w * 0.486, y + h * 0.47, z + 0.09)], 0.005)


def shelf(x, y, z, w, h, i):
    rng = np.random.default_rng(i)
    for s in S:
        box("End", x + s * w / 2, y + h / 2, z, 0.069, h, 0.347)
        box("Oak", x, y + h * (s + 1) / 2, z, w + 0.146, 0.087, 0.38)
    box("Beam", x, y + h / 2, z - 0.166, w, h, 0.041)
    for k in range(4):
        level = y + h * k / 4
        box("Oak", x, level, z, w, 0.063, 0.355)
        box("Bronze", x, level, z + 0.18, w, 0.012, 0.014)
        if i in (172, 331, 333, 542):
            continue
        if i in (207, 208, 214, 280, 288, 587, 684):
            for j in range(6):
                bottle(
                    x + w * (j - 2.5) / 6,
                    level + 0.032,
                    z,
                    h * rng.uniform(0.129, 0.204),
                    ["Jade", "Garnet", "Cobalt", "Lake", "Ivory"][(i + k + j) % 5],
                )
        else:
            for j in range(9):
                v = rng.uniform(0.12, 0.197) * h
                a = x + w * (j - 4) / 9
                if (j * 7 + k + i) % 13 == 0:
                    continue
                box(
                    ["Hide", "Garnet", "Oxide", "Jade", "Oak", "Cobalt"][(j + i + k * 5) % 6],
                    a,
                    level + 0.03 + v / 2,
                    z,
                    w * 0.1,
                    v,
                    0.254,
                    0.012,
                )
                for f in (0.16, 0.81):
                    box("Gold", a, level + 0.03 + v * f, z + 0.128, w * 0.093, 0.007, 0.009, 0.002)


def arch(x, y, z, r, h, m="Granite", bars=False):
    for s in S:
        for k in range(6):
            box(m, x + s * r, y + h * (k + 0.5) / 6, z, 0.15, h / 6 - 0.006, 0.242)
    for j in range(15):
        t = pi * (j + 0.5) / 15
        box(m, x + r * cos(t), y + h + r * sin(t), z, 0.161, r * pi / 15, 0.248).rotation_euler.z = t
    if bars:
        for j in range(-4, 5):
            a = j * 0.2 * r
            stop = h + math.sqrt(r * r - a * a)
            cyl("Iron", x + a, y + stop / 2, z, 0.022, stop, 28)
        for k in [0.23, 0.87]:
            box("Iron", x, y + k * h, z + 0.031, r * 2.04, 0.067, 0.045)
    else:
        for j in range(-7, 8):
            a = j * r / 7.5
            length = h + math.sqrt(r * r - a * a)
            box("End", x + a, y + length / 2, z, r / 7.5 - 0.004, length, 0.106, 0.004)
        for k in [0.14, 0.82]:
            box("Iron", x, y + h * k, z + 0.08, 2 * r, 0.068, 0.04)
            for j in [-0.8, -0.4, 0, 0.4, 0.8]:
                ball("Bronze", x + j * r, y + h * k, z + 0.106, 0.019, n=20)
        ring("Bronze", x + r * 0.49, y + 0.506 * h, z + 0.14, 0.07, 0.016)


def hearth(x, y, z):
    box("Coal", x, y + 0.46, z, 0.77, 0.927, 0.32)
    for s in S:
        for j in range(5):
            box("Granite", x + s * 0.381, y + 0.091 + 0.181 * j, z + 0.112, 0.153, 0.178, 0.424)
    for j in range(8):
        ball(
            "Amber",
            x + 0.202 * sin(j * 3),
            y + 0.151,
            z + 0.214 + 0.071 * cos(j * 3),
            0.065,
            0.081 + 0.123 * abs(cos(j)),
            0.055,
            n=28,
        )
    box("Slate", x, y + 0.879, z, 0.947, 0.221, 0.61)
    box("Oak", x, y + 1.016, z, 1.029, 0.073, 0.687)
    box("Brick", x, y + 1.343, z, 0.564, 0.581, 0.403)


def cask(x, y, z, s):
    turn(
        "End",
        (x, y, z),
        [(s * r, s * h) for r, h in [(0.277, 0), (0.333, 0.176), (0.372, 0.497), (0.324, 0.861), (0.282, 1)]],
        32,
        False,
    )
    for h, r in [(0.097, 0.316), (0.281, 0.354), (0.745, 0.35), (0.941, 0.317)]:
        ring("Iron", x, y + h * s, z, r * s, 0.026 * s, "y")
    cyl("Oak", x, y + s, z, 0.261 * s, 0.013)


def lectern(x, y, z):
    table(x, y, z, 0.741, 0.661, 0.442)
    for s in S:
        box("Paper", x + s * 0.119, y + 0.734, z, 0.237, 0.059, 0.328, 0.012).rotation_euler.z = s * 0.103
    cyl("Bronze", x - 0.314, y + 0.739, z, 0.048, 0.079)
    wire("Ivory", [(x - 0.314, y + 0.77, z), (x - 0.19, y + 1.014, z)], 0.012)


def room(i, source):
    # Individual cutaway floor plans. The back wall and returns have finished outer faces.
    stone = i in (22, 77, 84, 92, 96, 116, 155, 183, 186, 187, 221, 229, 240, 242, 243, 302, 332, 587)
    grand = i in (23, 24, 165, 270, 276, 311, 312, 313, 614)
    wall = "Granite" if stone else "Lime" if i % 2 or grand else "Oak"
    for j in range(12):
        box("Slate" if stone else "Oak", 0, -0.059, (j - 5.5) * 0.16, 2.403, 0.125, 0.158, 0.009)
    box(wall, 0, 0.863, -0.906, 2.373, 1.762, 0.127)
    for s in S:
        length = 1.006 if s > 0 else 1.558
        box(wall, 1.152 * s, 0.862, -0.922 + length / 2, 0.117, 1.746, length)
        for z in [-0.847, -0.948 + length]:
            box("End", s * 1.078, 0.887, z, 0.124, 1.792, 0.14)
        for y in [0.068, 0.588, 1.687]:
            box("Beam", s * 1.103, y, -0.904 + length / 2, 0.131, 0.087, length + 0.083)
        if grand:
            for k in range(4):
                box("Garnet", s * 1.073, 1.091, -0.786 + k * 0.211, 0.051, 0.94, 0.213, 0.021)
    for y in [0.062, 0.575, 1.693]:
        box("Oak", 0, y, -0.917, 2.481, 0.103, 0.246)
    if stone:
        for row in range(7):
            for col in range(6):
                box(
                    "Granite" if (row + col) % 3 else "Slate",
                    0.344 * (col - 2.5),
                    0.13 + 0.23 * row,
                    -0.843,
                    0.337,
                    0.22,
                    0.054,
                )
    else:
        for j in [-1, 0, 1]:
            box("End", 0.72 * j, 0.867, -0.926, 0.084, 1.714, 0.268)
    if i in (11, 77, 186, 187, 221, 229, 242, 243, 270, 311, 325):
        arch(0, 0, -0.693, 0.416, 0.998, "Slate" if stone else "End", i in (186, 187))
    else:
        window(0.39 if i % 2 else -0.39, 1.137, -0.728, 0.709, 0.731, i)
    if grand or i in (18, 19, 20, 21, 247, 288):
        box("Felt", 0, 0.012, 0.18, 1.38, 0.017, 1.28)
        for s in S:
            box("Gold", s * 0.606, 0.024, 0.18, 0.026, 0.005, 1.167)
            box("Gold", 0, 0.024, 0.18 + s * 0.558, 1.244, 0.005, 0.018)
    if i in (19, 21, 92, 207, 214, 247, 272, 280, 288, 312, 587, 614, 670):
        shelf(-0.631 if i % 2 else 0.631, 0.041, -0.482, 0.818, 1.474, i)
        lectern(0.431 if i % 2 else -0.431, 0, 0.398)
        if i in (214, 207, 587, 280):
            for n in range(4):
                bottle(-0.8 + 0.149 * n, 0, 0.347, 0.336 + 0.096 * cos(n), ["Jade", "Gold", "Cobalt", "Garnet"][n])
    elif i in (22, 31, 77, 84, 221, 302, 332):
        for k in range(3):
            cask(-0.798, 0, -0.498 + 0.551 * k, 0.818 if i in (22, 302) else 0.602)
        chest(0.645, 0, 0.245, 0.761)
        if i in (31, 92, 332):
            chest(0.587, 0.481, 0.245, 0.538)
    elif i in (116, 133, 155, 183, 187, 325, 326):
        hearth(-0.552, 0, -0.529)
        table(0.44, 0, 0.142, 0.996, 0.591, 0.754)
        for k in range(4):
            box("Pewter" if stone else "Birch", 0.214 + 0.131 * k, 0.672, 0.128, 0.12, 0.061, 0.491)
    elif i == 11:
        for s in S:
            for k in range(3):
                box("End", s * 0.948, 0.648, -0.413 + k * 0.418, 0.133, 1.313, 0.134)
                box("Bronze", s * 0.948, 1.309, -0.413 + k * 0.418, 0.183, 0.087, 0.196)
        box("Felt", 0, 0.028, 0.117, 0.712, 0.038, 1.65)
    elif i in (18, 20, 186):
        table(-0.338, 0, 0.013, 1.358, 0.294, 0.827)
        box("Linen", -0.331, 0.389, 0.013, 1.316, 0.18, 0.791, 0.074)
        box("Garnet" if not stone else "Hide", -0.025, 0.48, 0.013, 0.717, 0.058, 0.842, 0.021)
        box("Linen", -0.816, 0.519, 0.014, 0.351, 0.134, 0.692, 0.059)
        chest(0.741, 0, 0.489, 0.541)
    elif i in (229, 240, 242, 243):
        for s in S:
            cyl("Lime", s * 0.798, 0.786, -0.355, 0.094, 1.571)
            cyl("Gold", s * 0.798, 1.536, -0.355, 0.152, 0.154)
        if i == 243:
            turn("Bronze", (0, 0.981, 0.122), [(0.39, 0), (0.299, 0.116), (0.197, 0.433), (0.101, 0.479)])
            box("Oak", 0, 1.522, 0.122, 1.366, 0.117, 0.144)
        else:
            table(0, 0, 0.152, 1.329, 0.594, 0.598, True)
            box("Gold", 0, 1.02, 0.114, 0.053, 0.73, 0.054)
            box("Gold", 0, 1.177, 0.114, 0.397, 0.055, 0.054)
    elif i in (23, 24, 96, 270, 311):
        for s in S:
            table(s * 0.72, 0, 0.177, 0.501, 0.34, 0.51, True)
            box("End", s * 0.72, 0.559, -0.108, 0.501, 0.523, 0.066)
        if i == 24:
            for j in range(12):
                cyl("Pewter", -0.499 + 0.093 * j, 0.74, -0.535, 0.041, 0.527 + 0.72 * abs(cos(j * 0.261)))
        if i == 96:
            for k in range(5):
                cyl("End", 0, 0.216, -0.356 + 0.284 * k, 0.084, 0.418)
    else:
        table(0, 0, 0.071, 1.659, 0.56, 0.805, grand or i in (145, 313))
        for j in [-1, 0, 1]:
            table(j * 0.566, 0, 0.704, 0.381, 0.331, 0.346)
            if i in (276, 313, 165):
                box("End", j * 0.566, 0.536, 0.895, 0.377, 0.446, 0.051)
            bottle(j * 0.436, 0.594, 0.06, 0.334, "Jade" if j else "Amber")
    furnishings(i, source)
    tilt(13 + i % 6, (-1 if i % 2 else 1) * (8 + i % 9), 0)


def gable(i):
    tent = i in (17, 265)
    for s in S:
        box("Linen" if tent else "Slate", s * 0.437, 1.51, 0, 1.136, 0.091, 1.871, 0.015).rotation_euler.z = -0.58 * s
        if not tent:
            for k in range(7):
                for j in range(8):
                    box(
                        "Slate" if (j + k) % 4 else "Granite",
                        s * (0.056 + 0.139 * k),
                        1.859 - 0.09 * k,
                        (j - 3.5) * 0.232,
                        0.187,
                        0.041,
                        0.228,
                    ).rotation_euler.z = (
                        -0.58 * s
                    )
        box("Beam", s * 0.849, 1.191, 0, 0.094, 0.137, 1.94)
        for t in S:
            rod("End", (0, 1.841, t * 0.882), (0.942 * s, 1.192, t * 0.882), 0.091)
            box("End", s * 0.727, 0.635, t * 0.726, 0.111, 1.281, 0.11)
    box("Beam", 0, 1.842, 0, 0.088, 0.098, 1.968)
    box("Oak", 0, 0.05, 0, 1.648, 0.121, 1.692)
    if i == 17:
        for s in S:
            for x in np.linspace(-0.632, 0.632, 10):
                cyl("End", s * 0.731, 0.313, x, 0.016, 0.433, 20)
            box("Beam", s * 0.73, 0.536, 0, 0.057, 0.069, 1.522)
        for s in S:
            ball("Gold", 0, 1.92, s * 0.916, 0.069)
        return
    walls = "Hide" if tent else "Lime"
    for s in S:
        box(walls, s * 0.704, 0.638, 0, 0.06, 1.126, 1.416)
        rod("End", (s * 0.743, 0.109, -0.641), (s * 0.743, 1.179, 0.641), 0.073)
    box(walls, 0, 0.623, -0.727, 1.434, 1.137, 0.086)
    box("Oak", 0, 1.212, 0.722, 1.541, 0.106, 0.102)
    for j in range(-8, 9):
        h = 0.54 - 0.06 * abs(j)
        box("End", j * 0.083, 1.241 + h / 2, 0.719, 0.081, h, 0.067)
    for s in S:
        box(walls, s * 0.548, 0.617, 0.722, 0.378, 1.136, 0.077)
    if i not in (265, 622):
        for j in range(7):
            box("End", (j - 3) * 0.093, 0.616, 0.726, 0.091, 1.077, 0.061)
        for h in [0.25, 0.881]:
            box("Iron", 0, h, 0.764, 0.62, 0.047, 0.016)
        ring("Bronze", -0.209, 0.568, 0.812, 0.054)
        window(0.545, 0.728, 0.762, 0.312, 0.36, i)
        box("Brick", 0.505, 1.712, -0.512, 0.202, 0.712, 0.24)
    if i == 563:
        box("Felt", 0, 1.193, 0.925, 1.482, 0.059, 0.371).rotation_euler.x = 0.31


def masonry(i):
    for row in range(8):
        count = 5 + row % 2
        for k in range(count):
            box(
                "Granite" if (row + k + i) % 5 else "Slate",
                1.92 * ((k + 0.5) / count - 0.5),
                0.103 + 0.207 * row,
                0,
                1.92 / count - 0.007,
                0.201,
                0.343,
                0.013,
            )
    if i in (79, 80, 82):
        for s in S:
            box("End", s * 0.955, 0.862, 0.173, 0.149, 1.733, 0.137)
        box("Oak", 0, 1.681, 0.16, 2.07, 0.159, 0.163)
        if i == 80:
            ring("Bronze", 0, 0.914, 0.216, 0.24, 0.055)
        if i == 82:
            for j in range(-5, 6):
                box("Iron", 0.147 * j, 0.893, 0.206, 0.035, 1.422, 0.059)
    if i in (564, 567, 569, 570):
        for j in range(3):
            box("Iron" if i == 564 else "Oak", 0, 0.335 + 0.519 * j, 0.19, 2.044, 0.113, 0.08)
            for x in [-0.81, -0.42, 0, 0.42, 0.81]:
                ball("Pewter", x, 0.335 + 0.519 * j, 0.236, 0.029)
        if i == 569:
            for s in S:
                box("Beam", s * 0.742, 1.567, 0.59, 0.203, 0.189, 1.421)
            for j in range(7):
                box("Oak", 0, 1.74, 0.164 * j, 2.07, 0.112, 0.16)
        if i == 570:
            for j in range(6):
                box("Slate", 0.34 * (j - 2.5), 1.797, 0, 0.214, 0.302, 0.392)


def cage(i):
    w = 0.784
    for j in range(-5, 6):
        x = j * 0.148
        cyl("Iron", x, 0.88, 0, 0.023, 1.77, 24)
        if i in (101, 57):
            cyl("Iron", x, 0.88, -1.258, 0.024, 1.77, 24)
            if abs(j) < 5:
                for s in S:
                    cyl("Iron", s * 0.747, 0.88, -0.628 + 0.13 * j, 0.021, 1.77, 24)
    for y in [0.031, 0.713, 1.687]:
        box("Iron", 0, y, 0, 1.65, 0.084, 0.101)
        for j in range(-5, 6):
            ball("Pewter", 0.148 * j, y, 0.056, 0.017, n=14)
        if i in (101, 57):
            box("Oak", 0, y, -1.252, 1.63, 0.099, 0.117)
            for s in S:
                box("Beam", s * w, y, -0.625, 0.101, 0.094, 1.252)
    if i in (101, 57):
        box("Oak", 0, 0, -0.626, 1.654, 0.086, 1.388)
        box("Bronze", 0.411, 0.847, 0.059, 0.154, 0.214, 0.067)
    if i in (166, 339):
        for s in S:
            box("End", s * 0.843, 0.882, 0, 0.166, 1.913, 0.266)
            box("Oak", 0, 0.865 + s * 0.914, 0, 1.863, 0.137, 0.258)
        box("Lake", 0, 0.852, -0.102, 1.53, 1.723, 0.081)


def scaffold(i):
    if i in (12, 56, 78):
        for s in S:
            box("End", s * 0.819, 0.749, 0, 0.153, 1.593, 0.163)
            rod("End", (s * 0.806, 0.786, 0), (s * 0.337, 1.462, 0), 0.104)
        box("Oak", 0, 1.526, 0, 1.956, 0.145, 0.202)
        if i == 12:
            box("Oak", 0, 0.639, 0, 1.803, 0.158, 0.132)
            for k in range(8):
                box("End", 0.19 * (k - 3.5), 0.668, 0.073, 0.112, 1.289, 0.077)
            box("Moss", 0, -0.032, 0, 2.473, 0.16, 1.211, 0.072)
        return
    for s in S:
        for z in [-0.462, 0.462]:
            box("End", s * 0.701, 0.93, z, 0.088, 1.882, 0.092)
            for y in [0.815, 1.719]:
                box("Oak", 0, y, z, 1.582, 0.091, 0.121)
                ball("Iron", s * 0.701, y, z * 1.14, 0.034)
        rod("End", (s * 0.715, 0.052, -0.469), (s * 0.715, 1.699, 0.469), 0.07)
    for y in [0.867, 1.788]:
        for j in range(7):
            box("Oak", 0, y, (j - 3) * 0.153, 1.726, 0.065, 0.149)
    if i in (48, 258, 262):
        for s in S:
            rod("End", (0.267 * s - 0.192, 0, 0.969), (0.267 * s - 0.192, 1.89, 0.564), 0.058)
        for k in range(10):
            box("Birch", -0.192, 0.119 + 0.181 * k, 0.937 - 0.039 * k, 0.539, 0.046, 0.069)
    if i in (258, 262):
        box("Slate", 0, 0, -0.663, 1.956, 2.202, 0.461)


def building(i, _):
    if i in (10, 17, 44, 45, 265, 559, 563, 622):
        gable(i)
    elif i in (79, 80, 82, 564, 567, 569, 570):
        masonry(i)
    elif i in (101, 104, 166, 57, 339):
        cage(i)
    elif i in (12, 48, 56, 78, 258, 262):
        scaffold(i)
    elif i in (3, 8, 55, 108, 167, 220, 224, 479, 484, 560, 566):
        arch(0, 0, 0, 0.78, 1.11, "Granite" if i in (3, 8, 55, 224, 560) else "Oak", i in (55, 224))
        if i in (3, 560, 484, 566):
            for j in range(-4, 5):
                box("Pewter" if i == 3 else "Iron", j * 0.149, 0.991, 0.072, 0.142, 1.271 - 0.044 * abs(j), 0.021)
            for j in range(2):
                box("Iron", 0, 0.473 + j * 0.766, 0.116, 1.413, 0.091, 0.074)
            if i in (484, 566):
                box("Pewter", 0.281, 0.81, 0.154, 1.122, 0.082, 0.103)
                box("Iron", 0.17, 0.856, 0.226, 0.055, 0.294, 0.064)
        if i in (479, 167):
            for s in S:
                a = np.linspace(0, 1, 65)
                u, v = np.meshgrid(a, a)
                grid(
                    "Cobalt" if i == 167 else "End",
                    "Cobalt" if i == 167 else "End",
                    0.433 * s + 0.458 * (u - 0.5),
                    1.743 * v,
                    0.193 + 0.055 * np.cos(21 * u),
                    (0, 0, -0.041),
                )
        if i in (8, 55, 224):
            box("Slate", 0, -0.041, 0, 2.481, 0.152, 1.481)
    elif i in (5, 128, 217):
        from blender_hearth import furnace

        return furnace(i)
    elif i in (172, 208, 331, 333, 277, 542, 684):
        shelf(0, 0, 0, 1.626, 1.672, i)
        if i in (172, 277):
            for s in S:
                box("Iron", s * 0.831, 0.853, 0.282, 0.047, 1.819, 0.701)
                if i == 277:
                    box("Pewter", 0.418 * s, 0.844, 0.226, 0.817, 1.699, 0.099)
            if i == 277:
                jewel(0.203, 0.892, 0.301, 0.088)
        if i == 333:
            for n in range(-3, 4):
                cyl("Iron", n * 0.188, 0.867, 0.197, 0.023, 1.56, 32)
    elif i == 237:
        box("Granite", 0, 0.358, 0, 1.765, 0.716, 0.592)
        box("Slate", 0, 0.741, 0, 1.909, 0.114, 0.714)
        for x in np.linspace(-0.758, 0.758, 9):
            ring("Bronze", x, 0.372, 0.307, 0.073, 0.011, ratio=2.21)
        cyl("Bronze", 0, 0.822, 0, 0.169, 0.05)
        box("Gold", 0, 1.288, 0, 0.07, 0.913, 0.07)
        box("Gold", 0, 1.473, 0, 0.492, 0.083, 0.073)
    elif i == 238:
        box("Oak", 0, 0.577, 0, 1.756, 1.154, 0.455)
        for j in range(23):
            h = 0.643 + 0.493 * abs(cos(j * 0.288))
            x = (j - 11) * 0.072
            cyl("Pewter", x, 0.981 + h / 2, 0, 0.034, h, 32)
            box("Ivory", x, 0.816, 0.31, 0.064, 0.087, 0.222)
            if j % 7 not in (0, 4):
                box("Oxide", x + 0.034, 0.854, 0.292, 0.029, 0.057, 0.118)
        for s in S:
            box("End", s * 0.907, 1.06, 0, 0.131, 2.12, 0.521)
        for y in [0.102, 0.704, 1.08]:
            box("Bronze", 0, y, 0.211, 1.828, 0.071, 0.067)
    elif i == 319:
        for x in [-0.727, 0, 0.727]:
            turn(
                "Lime",
                (x, 0, 0),
                [
                    (0.28, 0),
                    (0.28, 0.092),
                    (0.213, 0.124),
                    (0.144, 0.191),
                    (0.147, 1.51),
                    (0.215, 1.606),
                    (0.227, 1.722),
                ],
            )
            for y in [0.187, 1.535]:
                ring("Gold", x, y, 0, 0.166, 0.017, "y")
    elif i == 268:
        for x in S:
            box("End", x * 0.377, 0.964, 0, 0.065, 1.998, 0.099)
        for y in np.linspace(0.121, 1.821, 9):
            box("Oak", 0, y, 0, 0.782, 0.086, 0.103)
    elif i == 598:
        cyl("Granite", 0, 0.671, 0, 0.685, 1.342, 32)
        for j in range(12):
            a = j * pi / 6
            box("Slate", 0.621 * cos(a), 1.416, 0.621 * sin(a), 0.224, 0.224, 0.261).rotation_euler.y = -a
        for y in [0.15, 0.766, 1.295]:
            ring("Slate", 0, y, 0, 0.69, 0.041, "y")
        arch(0, 0, 0.687, 0.179, 0.342, "Slate")
    elif i == 6:
        for j in range(13):
            box("End", (j - 6) * 0.138, 0.81, 0, 0.135, 1.61, 0.122)
        for y in [0.071, 0.727, 1.542]:
            box("Oak", 0, y, 0, 1.882, 0.105, 0.194)
        box("Felt", 0, 1.154, 0.066, 1.721, 0.752, 0.041)
    elif i == 239:
        for j in [-1, 0, 1]:
            window(0.632 * j, 0.884, 0, 0.576, 1.287, i)
        for j in range(4):
            box("Lime", 0.632 * (j - 1.5), 0.871, 0.093, 0.076, 1.76, 0.278)
        box("Felt", 0, 0.634, 0.246, 1.992, 0.326, 0.074)
    else:
        raise ValueError(i)
    fittings(i)
    tilt(13 if i not in (12, 17, 48, 268) else 22, -15 if i % 2 else 22, 0)


def furnishings(i, source):
    """Fit the visible trade to the room, leaving space for an open front."""
    from blender_goods import bowl, foliage, goblet

    rng = np.random.default_rng(i)
    if i in (18, 20):
        if i == 20:
            for k in S:
                box("End", -0.326 + 0.639 * k, 1.025, -0.424, 0.076, 1.31, 0.086)
                box("Felt", -0.326 + 0.566 * k, 1.064, -0.403, 0.191, 1.199, 0.096)
            box("Wax", -0.33, 1.62, -0.091, 1.431, 0.094, 0.846)
        else:
            for j in range(5):
                box("End", -0.934, 0.558, -0.311 + j * 0.15, 0.093, 0.491, 0.064)
            box("Oak", -0.934, 0.798, -0.012, 0.096, 0.079, 0.746)
            cyl("Linen", 0.702, 0.528, 0.456, 0.041, 0.352)
            ball("Amber", 0.702, 0.757, 0.456, 0.037, 0.074, 0.034)
    if i in (19, 21, 92, 207, 214, 247, 272, 280, 288, 312, 587, 614, 670):
        x = 0.631 if i % 2 else -0.631
        if i == 19:
            table(x, 0, -0.317, 0.824, 0.657, 0.413)
            ball("Lake", x, 0.981, -0.273, 0.271)
            ring("Gold", x, 0.981, -0.273, 0.289, 0.016).rotation_euler.z = 0.367
            ring("Bronze", x, 0.981, -0.273, 0.268, 0.012, "y")
        if i == 21:
            shelf(0.615, 0.041, -0.482, 0.869, 1.483, i)
            for j in S:
                rod("End", (-0.313 + j * 0.181, 0, 0.406), (0.177 + j * 0.181, 1.478, -0.276), 0.044)
            for j in range(8):
                box("Birch", -0.288 + 0.056 * j, 0.136 + 0.179 * j, 0.338 - 0.084 * j, 0.377, 0.033, 0.046)
        if i == 92:
            for j in range(3):
                chest(-0.478 + 0.084 * j, 0.361 * j, -0.311, 0.594)
        if i == 207:
            for j in range(4):
                bowl(-0.856 + 0.25 * j, 0.023, 0.672, 0.121, "Hide")
                foliage(-0.856 + 0.25 * j, 0.116, 0.672, 0.141, "Leaf", rng, 17)
        if i == 214:
            table(-0.652, 0, -0.429, 0.786, 0.633, 0.433)
            for k in S:
                ball("Garnet" if k < 0 else "Jade", -0.659 + 0.168 * k, 0.806, -0.318, 0.146)
                cyl("Pewter", -0.659 + 0.168 * k, 1.055, -0.318, 0.042, 0.327)
            wire(
                "Bronze",
                [(-0.827, 1.218, -0.318), (-0.827, 1.313, -0.318), (-0.491, 1.313, -0.318), (-0.491, 1.218, -0.318)],
                0.019,
            )
        if i in (247, 272, 312, 614):
            table(x, 0, -0.345, 0.792, 0.609, 0.481, i in (312, 614))
            for j in range(8):
                box("Paper", x, 0.682 + 0.023 * j, -0.331, 0.446, 0.021, 0.361).rotation_euler.y = rng.uniform(
                    -0.186, 0.182
                )
            for j in range(2 if i == 247 else 1):
                cyl("Linen", x + 0.32 * (1 - 2 * j), 0.826, -0.179, 0.033, 0.38)
                ball("Amber", x + 0.32 * (1 - 2 * j), 1.087, -0.179, 0.032, 0.082, 0.036)
            if i == 614:
                box("Earth", 0, 0.013, 0.344, 1.89, 0.026, 0.841)
                for j in range(5):
                    ring("Gold", 0.178 + j * 0.149, 0.039, 0.524, 0.069, 0.011, "y")
            if i in (272, 312):
                jewel(x, 0.517, -0.082, 0.082, "Jade" if i == 272 else "Cobalt")
                for j in range(6):
                    cyl("Paper", -0.792 + j * 0.066, 0.113, 0.792, 0.035, 0.265).rotation_euler.x = 1.25
        if i == 280:
            for j in range(3):
                x = -0.871 + j * 0.33
                ball(["Jade", "Garnet", "Amethyst"][j], x, 0.15, 0.702, 0.126, 0.164, 0.113)
                cyl("Gold", x, 0.344, 0.702, 0.036, 0.103)
        if i == 288:
            for j in range(2):
                cask(-0.669, 0, -0.474 + 0.498 * j, 0.744)
            table(0.098, 0, 0.682, 1.844, 0.713, 0.423)
            for j in range(5):
                goblet(0.674 - 0.292 * j, 0.756, 0.683, "Pewter", 0.531)
        if i == 587:
            bowl(0.442, 0.711, 0.357, 0.287, "Iron")
            for j in range(3):
                ring("Jade", 0.439, 1.003 + j * 0.092, 0.367, 0.129 - j * 0.022, 0.017, "y")
        if i == 670:
            for j in range(6):
                cyl(
                    ["Felt", "Cobalt", "Gold", "Linen", "Jade", "Hide"][j],
                    0.342 + 0.119 * j,
                    0.48 + 0.09 * cos(j),
                    0.188,
                    0.075,
                    0.958 + 0.18 * cos(j),
                ).rotation_euler.z = 0.119
                ring("Gold", 0.355 + 0.119 * j, 0.584, 0.188, 0.079, 0.011, "y")
    if i in (22, 31, 77, 84, 221, 302, 332):
        if i == 22:
            for j in range(5):
                bottle(0.354 + 0.128 * j, 0.503, 0.212, 0.297 + 0.053 * sin(j), "Garnet")
        elif i == 31:
            for j in range(8):
                box("Birch", 0.25, 0.061 + j * 0.095, 0.724, 1.454, 0.082, 0.117)
        elif i == 77:
            box("Oxide", 0, 0.019, 0, 0.838, 0.036, 1.67)
            for j in range(9):
                box("Granite", 0, 0.044, -0.666 + 0.186 * j, 0.774, 0.038, 0.161)
        elif i == 84:
            table(0, 0, 0.544, 1.59, 0.622, 0.79, True)
            for x in (-0.521, 0.262, 0.641):
                goblet(x, 0.694, 0.524, "Gold", 0.517)
        elif i == 221:
            for j in range(5):
                ball("Moss", 0.053 * j, 0.032, 0.167 * j, 0.345, 0.049, 0.171)
            foliage(0.768, 0.792, -0.457, 0.372, "Moss", rng)
        elif i == 302:
            for j in range(3):
                cask(0.141 + 0.335 * j, 0, -0.443, 0.497)
            cask(0.615, 0.489, -0.443, 0.486)
        else:
            for j in range(7):
                box("Iron", -0.029 + 0.138 * j, 0.924, -0.364, 0.074, 1.493, 0.052)
            for j in range(3):
                box("End", 0.368, 0.216 + 0.537 * j, -0.305, 1.066, 0.087, 0.078)
    if i in (116, 133, 155, 183, 187, 325, 326):
        if i == 116:
            for j in range(4):
                box("Iron", 0.421, 0.764 + j * 0.092, 0.146, [0.443, 0.281, 0.39, 0.689][j], 0.101, 0.279)
            for j in range(4):
                ring("Pewter", -0.734 + j * 0.137, 1.318, -0.141, 0.074, 0.013)
        if i == 133:
            for j in range(5):
                box("Birch", -0.111, 0.736 + j * 0.064, 0.292, 1.688, 0.058, 0.199).rotation_euler.y = -0.16
            for j in S:
                rod("End", (0.891 * j, 0.03, 0.754), (0.822 * j, 1.241, 0.548), 0.104)
        if i == 155:
            for j in range(3):
                box("Lime", 0.491, 0.778 + j * 0.171, 0.061, 0.573 - j * 0.081, 0.161, 0.386)
            for j in range(5):
                box("Granite", -0.787 + 0.341 * j, 0.079, 0.746, 0.331, 0.158, 0.381)
        if i == 183:
            for j in range(4):
                for k in range(8):
                    ring("Iron", -0.969 + j * 0.129, 1.677 - 0.073 * k, 0.035, 0.054, 0.011, "z" if k % 2 else "x")
            box("Iron", 0.47, 0.794, 0.191, 0.581, 0.146, 0.403, 0.029)
        if i == 187:
            for j in range(3):
                ring("Iron", 0.27 + j * 0.24, 0.786, 0.122, 0.106, 0.026)
            for j in S:
                rod("End", (0.518 + 0.383 * j, 0.652, 0.308), (0.518 + 0.383 * j, 1.437, 0.308), 0.061)
            box("End", 0.518, 1.436, 0.308, 0.871, 0.082, 0.09)
        if i == 325:
            for j in range(3):
                box("Felt", -0.733 + 0.726 * j, 0.195, 0.712, 0.673, 0.307, 0.374, 0.066)
                box("Linen", -0.891 + 0.726 * j, 0.38, 0.712, 0.197, 0.094, 0.306, 0.042)
        if i == 326:
            box("Paper", 0.429, 0.721, 0.123, 0.744, 0.017, 0.472)
            ring("Gold", 0.294, 0.744, 0.127, 0.103, 0.009, "y")
            chest(-0.38, 0, 0.652, 0.609)
    if i in (229, 240, 242):
        if i == 229:
            lectern(-0.679, 0, 0.561)
        if i == 240:
            for k in S:
                for j in range(3):
                    x = k * (0.378 + 0.105 * j)
                    cyl("Linen", x, 0.888, 0.323, 0.027, 0.436 - 0.074 * j)
                    ball("Amber", x, 1.181 - 0.037 * j, 0.323, 0.027, 0.069, 0.032)
            box("Linen", 0, 0.416, 0.461, 0.417, 0.569, 0.044)
        if i == 242:
            for k in S:
                box("End", 0.644 * k, 0.767, 0.389, 0.126, 1.526, 0.343)
            box("Oak", 0, 1.504, 0.436, 1.433, 0.133, 0.356)
            x, y = np.meshgrid(np.linspace(-0.574, 0.574, 70), np.linspace(0.084, 1.45, 45))
            grid("Confessional curtain", "Felt", x, y, 0.579 + 0.054 * np.cos(38 * x), (0, 0, -0.044))
    if i in (23, 96, 270, 311):
        if i == 23:
            table(0, 0, 0.313, 0.742, 0.364, 0.631)
            bowl(0, 0.401, 0.266, 0.254, "Gold")
        if i == 96:
            cyl("Birch", 0, 1.113, -0.522, 0.424, 0.084).rotation_euler.x = pi / 2
            for j in range(4):
                ring("Wax", 0, 1.113, -0.46, 0.091 * (j + 1), 0.017)
            jewel(0, 1.113, -0.426, 0.071)
        if i in (270, 311):
            for k in S:
                turn(
                    "Lime",
                    (0.831 * k, 0, 0.731),
                    [(0.164, 0), (0.172, 0.123), (0.087, 0.236), (0.086, 1.39), (0.157, 1.432), (0.182, 1.558)],
                )
                for y in (0.131, 1.426):
                    ring("Bronze", 0.831 * k, y, 0.731, 0.144, 0.022, "y")
                if i == 311:
                    box("Cobalt", 0.766 * k, 1.151, -0.682, 0.398, 1.013, 0.049)
                    jewel(0.766 * k, 1.202, -0.632, 0.129, "Gold")
    if i in (145, 165, 276, 300, 313, 675):
        if i == 145:
            for j in range(11):
                box(
                    "Felt" if j % 2 else "Linen", 0.172 * (j - 5), 1.536, 0.314, 0.171, 0.068, 1.004
                ).rotation_euler.x = 0.28
            for k in S:
                rod("End", (0.886 * k, 0, 0.762), (0.886 * k, 1.431, 0.762), 0.072)
        if i == 165:
            for j in range(13):
                cyl(
                    "Gold",
                    rng.uniform(-0.686, 0.682),
                    0.667,
                    rng.uniform(0.118, 0.35),
                    0.057,
                    rng.uniform(0.066, 0.151),
                )
        if i in (276, 313):
            for k in S:
                for j in range(2):
                    box("End", (0.366 + 0.381 * j) * k, 0.576, -0.527, 0.352, 1.191, 0.082)
                    box(
                        "Felt" if i == 276 else "Cobalt",
                        (0.366 + 0.381 * j) * k,
                        0.881,
                        -0.478,
                        0.286,
                        0.467,
                        0.062,
                        0.028,
                    )
            if i == 313:
                box("Paper", 0, 0.688, 0.216, 0.665, 0.015, 0.367)
                jewel(0, 1.404, -0.476, 0.197, "Cobalt")
        if i == 300:
            for j in range(4):
                box("Beam", -0.653 + 0.417 * j, 0.875, 0.333, 0.074, 1.752, 0.088)
            box("Hide", -0.388, 1.532, 0.318, 1.536, 0.097, 0.121)
        if i == 675:
            box("Felt", 0, 0.422, 0.672, 1.501, 0.147, 0.369, 0.073)
            box("Garnet", 0, 0.782, 0.876, 1.52, 0.663, 0.136, 0.06)
            for j in S:
                box("Oak", 0.741 * j, 0.67, 0.698, 0.123, 0.39, 0.514)


def fittings(i):
    if i in (10, 44, 45, 559, 563, 622):
        if i == 10:
            for k in S:
                for j in range(3):
                    box("Lake", k * 0.775, 0.723, 0.474 * (j - 1), 0.043, 0.862, 0.454)
                    for y in (0.367, 0.643, 0.923, 1.108):
                        box("End", k * 0.797, y, 0.474 * (j - 1), 0.051, 0.033, 0.463)
            for k in S:
                window(k * 0.411, 0.712, 0.837, 0.641, 0.671, i)
        if i == 44:
            chest(-0.642, 0.033, 1.018, 0.531)
            for j in range(5):
                box("Birch", 0.692, 0.077 + j * 0.088, 1.011, 0.576, 0.085, 0.241)
        if i == 45:
            for j in S:
                rod("End", (0.822 * j, 0.037, 1.193), (0.822 * j, 1.236, 1.193), 0.092)
            box("Hide", 0, 1.213, 1.029, 1.824, 0.082, 0.674).rotation_euler.x = 0.183
            box("Oak", 0, 0.032, 1.023, 1.764, 0.099, 0.648)
        if i == 559:
            for j in range(8):
                box("End", (j - 3.5) * 0.184, 0.409, 1.043, 0.171, 0.726, 0.075)
            box("Birch", 0, 0.73, 1.099, 1.666, 0.118, 0.111)
            ball("Hide", -0.133, 1.017, 1.116, 0.242, 0.422, 0.201).rotation_euler.z = 0.334
            ball("Oak", -0.358, 0.951, 1.157, 0.242, 0.211, 0.203)
            for k in S:
                ball("Earth", -0.267, 1.364, 1.121 + k * 0.086, 0.049, 0.125, 0.048)
                ball("Coal", -0.31, 1.124, 1.121 + k * 0.179, 0.031)
            ring("Hide", -0.328, 1.006, 1.139, 0.214, 0.021, "x")
        if i == 563:
            for j in range(7):
                box(
                    "Linen" if j % 2 else "Felt", (j - 3) * 0.201, 0.655, 0.872, 0.197, 0.971, 0.083
                ).rotation_euler.z = 0.1
        if i == 622:
            from blender_goods import bowl

            bowl(-0.439, 0.014, 1.087, 0.261, "Birch")
            box("Felt", 0, 0.196, 0.27, 0.683, 0.163, 1, 0.069)
    if i in (55, 56, 78, 108, 224):
        if i in (55, 108):
            for k in S:
                rod("Oak", (0.951 * k, 0.046, 0.448), (0.951 * k, 1.714, 0.448), 0.153)
                rod("End", (0.919 * k, 1.147, 0.448), (0.434 * k, 1.705, 0.448), 0.099)
            box("End", 0, 1.741, 0.448, 2.166, 0.198, 0.18)
            if i == 55:
                for k in S:
                    box("Iron", 0.391 * k, 0.066, 0.661, 0.046, 0.089, 1.146)
            else:
                box("Felt", 0, 0.347, 0.157, 1.355, 0.078, 0.064)
        if i == 78:
            for j in range(6):
                box("Brick", 0, 1.666, 0.126 * j, 2.193, 0.133, 0.119)
            for k in S:
                box("Iron", 0.819 * k, 0.066, 0, 0.229, 0.196, 0.232)
        if i == 224:
            for j in range(11):
                wire(
                    "Lake",
                    [
                        (j * 0.081 - 0.413, 0.044, 0.169),
                        (j * 0.085 - 0.421, 0.046, 0.789),
                        (j * 0.084 - 0.414, -0.374, 0.927),
                    ],
                    0.044,
                )
    if i in (57, 101):
        if i == 57:
            for j in range(7):
                box("Oak", 0, 1.769, -0.19 * j, 1.691, 0.093, 0.182)
            for k in S:
                for z in (-0.242, -1.026):
                    cyl("Iron", 0.782 * k, 0, z, 0.241, 0.162).rotation_euler.z = pi / 2
        else:
            table(-0.168, 0.033, -0.642, 0.926, 0.473, 0.557)
            box("Linen", -0.168, 0.591, -0.642, 0.933, 0.131, 0.584, 0.066)
    if i in (166, 339):
        if i == 166:
            for j in range(-3, 4):
                box("Pewter", 0, 0.866 + j * 0.241, 0.032, 1.64, 0.042, 0.041)
        else:
            box("Amber", 0, 0.875, -0.035, 1.566, 1.647, 0.024)
            box("Oak", 0, -0.036, 0.076, 1.947, 0.112, 0.573)
    if i in (258, 262):
        if i == 258:
            for k in S:
                rod("Oak", (k * 0.564, 0.721, 0.532), (k * 0.564, 1.647, 0.108), 0.131)
        else:
            for j in range(10):
                box("Iron", -0.189, 0.125 + 0.178 * j, 0.979 - 0.039 * j, 0.568, 0.034, 0.041)
            for j in range(4):
                box("Birch", 0, 1.913 + 0.074 * j, -0.421, 1.623, 0.067, 0.078)
    if i == 560:
        for s in S:
            rod("Silver", (0.594 * s, 0.387, 0.18), (-0.594 * s, 1.411, 0.18), 0.092)
            for j in range(4):
                ball("Gold", s * 0.624, 0.384 + 0.347 * j, 0.212, 0.037)
    if i == 566:
        jewel(0, 0.749, 0.243, 0.16, "Pewter")
    if i in (172, 331, 333, 542):
        for j in range(4):
            if i == 172:
                box("Iron", 0, 0.209 + j * 0.413, 0.254, 1.628, 0.402, 0.094)
                box("Pewter", 0, 0.197 + j * 0.413, 0.333, 0.553, 0.059, 0.106)
            if i == 331:
                for k in range(7):
                    bottle((k - 3) * 0.226, 0.033 + j * 0.415, 0.144, 0.371, "Silver" if j % 2 else "Leaf")
            if i == 542:
                for k in range(4):
                    turn(
                        "Ivory" if (j + k) % 2 else "Bronze",
                        (0.402 * (k - 1.5), 0.039 + j * 0.418, 0.158),
                        [
                            (0.074, 0),
                            (0.101, 0.034),
                            (0.071, 0.059),
                            (0.128, 0.212),
                            (0.114, 0.261),
                            (0.087, 0.277),
                            (0.115, 0.294),
                            (0.043, 0.336),
                            (0.017, 0.363),
                        ],
                        36,
                    )
            if i == 333:
                box("End", 0, 0.206 + j * 0.41, 0.244, 1.521, 0.066, 0.073)
