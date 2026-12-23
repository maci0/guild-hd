"""Workshop scenes with articulated tools, carts and woven assemblies."""

from math import cos, pi, sin, tau

import numpy as np
from blender_diorama import chest, table
from blender_goods import bowl, rock, sack
from blender_solid import S, ball, bottle, box, cyl, grid, jewel, plank, ring, rod, turn, wire
from blender_workshop import tilt


def wheel(x, y, z, r):
    ring("Oak", x, y, z, r, 0.113 * r, "x")
    ring("Iron", x, y, z, 1.109 * r, 0.039 * r, "x")
    cyl("End", x, y, z, 0.21 * r, 0.518 * r).rotation_euler.z = pi / 2
    for j in range(12):
        a = j * tau / 12
        rod("Birch", (x, y, z), (x, y + r * cos(a), z + r * sin(a)), 0.073 * r)
        ball("Bronze", x + 0.082 * r, y + r * cos(a), z + r * sin(a), 0.04 * r, n=16)


def cart(i):
    single = i in (47, 160)
    m = "Iron" if i == 58 else "Oak"
    for j in range(6):
        box(m, 0, -0.122, (j - 2.5) * 0.23, 0.856, 0.118, 0.227)
    for k in S:
        for j in range(3):
            h = 0.173 * j
            box(m, (0.436 + 0.029 * j) * k, h, 0, 0.069, 0.169, 1.42).rotation_euler.z = -0.17 * k
            box(m, 0, h, (0.694 + 0.029 * j) * k, 0.92 + 0.057 * j, 0.165, 0.071).rotation_euler.x = 0.17 * k
        for t in S:
            box("Iron" if i != 58 else "Bronze", k * 0.551, 0.132, t * 0.576, 0.074, 0.617, 0.071).rotation_euler.z = (
                -0.173 * k
            )
            for y in (0.043, 0.36):
                ball("Gold", 0.585 * k, y, 0.576 * t, 0.024, n=18)
    if single:
        wheel(0, -0.349, -0.911, 0.316)
        for k in S:
            rod("End", (0.119 * k, -0.342, -1.066), (0.521 * k, -0.111, 1.586), 0.102)
            rod("Oak", (0.411 * k, -0.148, 0.532), (0.442 * k, -0.711, 0.693), 0.096)
    else:
        for h in [-0.453, 0.447] if i == 58 else [0]:
            cyl("Iron", 0, -0.271, h, 0.044, 1.504).rotation_euler.z = pi / 2
            for k in S:
                wheel(0.688 * k, -0.271, h, 0.251 if i == 58 else 0.512)
        if i != 58:
            for k in S:
                rod("End", (0.376 * k, -0.176, 0.442), (0.311 * k, -0.494, 2.173), 0.095)
            if i in (36, 37):
                for j in range(1 if i == 36 else 2):
                    rod("Birch", (-0.857, -0.45, 2.074 - j * 0.442), (0.857, -0.45, 2.074 - j * 0.442), 0.089)
                    for k in S:
                        ring("Hide", k * 0.718, -0.651, 2.074 - j * 0.442, 0.189, 0.022)
    if i in (47, 58):
        rng = np.random.default_rng(i)
        for j in range(24):
            rock(
                "Coal" if i == 58 else "Granite",
                rng.uniform(-0.326, 0.326),
                rng.uniform(0.242, 0.543),
                rng.uniform(-0.568, 0.568),
                0.165,
                rng,
            )
    if i == 308:
        for a in np.linspace(-0.734, 0.734, 8):
            wire("End", [(0.546 * cos(t), 0.404 + 0.493 * sin(t), a) for t in np.linspace(0, pi, 26)], 0.024)
        a, z = np.meshgrid(np.linspace(0, pi, 73), np.linspace(-0.774, 0.774, 85))
        r = 0.561 + 0.009 * np.cos(29 * z)
        grid("Canvas hood", "Linen", r * np.cos(a), 0.403 + r * np.sin(a), z, (0, 0.017, 0))
        sack(0, 0.051, 0.746, 0.723)
    tilt(24, 58 if single else -53, 0)


def apparatus(i):
    rng = np.random.default_rng(i)
    if i == 32:
        rod("Oak", (-0.766, 0.823, 0), (0.766, 0.823, 0), 0.184)
        wire("Bronze", [(0, 0.8, 0), (0, 0.396, 0)], 0.073)
        for y in (0.33, -0.713):
            cyl("Oak", 0, y, 0, 0.216, 0.163).rotation_euler.x = pi / 2
            ring("Iron", 0, y, 0, 0.207, 0.029)
            jewel(0, y, 0.093, 0.076, "Pewter")
        for k in S:
            rod("Birch", (0.224 * k, 0.336, 0), (0.224 * k, -0.722, 0), 0.028)
        wire("Iron", [(0, -0.899, 0), (0, -1.141, 0), (0.146, -1.196, 0), (0.249, -1.083, 0)], 0.035)
    elif i == 49:
        plank(-0.83, 0.852)
        cyl("Oak", 0, 0.016, 0, 0.204, 1.713)
        for k in S:
            rod("End", (0.073 * k, 0.171, 0), (0.672 * k, 0.809, 0), 0.131)
        rod("Oak", (-0.939, 0.848, 0), (1.245, 0.848, 0), 0.151)
        for j in range(14):
            ring("Iron", 1.077, 0.823 - 0.089 * j, 0, 0.064, 0.013, "x" if j % 2 else "z")
        for k in S:
            wire("Iron", [(1.077, -0.391, 0), (1.077 + k * 0.269, -0.681, 0)], 0.023)
        chest(1.077, -0.843, 0, 0.573)
    elif i == 52:
        for k in S:
            rod("End", (0.256 * k, -0.3, -0.13), (0.476 * k, -1.082, -0.305), 0.094)
        cyl("Birch", 0, 0, 0, 0.811, 0.202).rotation_euler.x = pi / 2
        for j in range(23):
            ring(["Earth", "Hide", "Oak", "Birch"][j // 6], 0, 0, 0.123, 0.795 - 0.034 * j, 0.019)
        jewel(0, 0, 0.157, 0.124, "Wax")
    elif i in (38, 152, 216, 680, 144):
        for k in S:
            for z in S:
                rod("End", (0.632 * k, -0.89, 0.458 * z), (0.632 * k, 0.784, 0), 0.091)
            box("Oak", 0, 0.668 * k, 0, 1.602, 0.14, 0.167)
            ball("Pewter", 0.629 * k, 0.65, 0.113, 0.044)
        if i == 38:
            for j in range(5):
                x = (j - 2) * 0.25
                rod("Birch", (x, -0.704, 0.19), (x, 0.936, 0.122), 0.076)
                box("Iron", x - 0.031, 0.871, 0.125, 0.197, 0.16, 0.116, 0.027)
                box("Silver", x - 0.109, 0.862, 0.125, 0.061, 0.261, 0.143, 0.021)
                ring("Bronze", x, 0.734, 0.126, 0.058, 0.014, "y")
        elif i == 152:
            for j in range(8):
                box("Oak", (j - 3.5) * 0.145, 0, 0, 0.141, 1.291, 0.092)
            for j in range(4):
                x, y = 0.249 * (-1) ** j, 0.25 * (-1) ** (j // 2)
                box("Paper", x, y, 0.071, 0.418, 0.449, 0.018).rotation_euler.z = rng.uniform(-0.118, 0.118)
                ball("Gold", x, y + 0.186, 0.091, 0.033)
                for k in range(5):
                    box("Earth", x, y + 0.082 - k * 0.054, 0.082, 0.284 + 0.046 * sin(k + j), 0.009, 0.006)
        elif i == 216:
            table(0, -0.892, 0, 1.762, 0.656, 1.016)
            cyl("Iron", 0, 0.484, 0, 0.079, 1.292)
            wire(
                "Bronze",
                [(0.093 * cos(t), -0.113 + 0.0141 * t, 0.093 * sin(t)) for t in np.linspace(0, tau * 14, 511)],
                0.019,
            )
            rod("Oak", (-0.482, 1.004, 0), (0.482, 1.004, 0), 0.08)
            box("Iron", 0, -0.091, 0, 0.986, 0.161, 0.696)
            for j in range(6):
                box("Paper", 0, -0.185 + j * 0.009, 0, 0.744, 0.009, 0.581)
        elif i == 680:
            for j in range(47):
                x = (j - 23) * 0.024
                wire("Linen", [(x, -0.67, 0.094), (x, 0.69, 0.094)], 0.006)
            for j in range(68):
                wire(
                    ["Felt", "Gold", "Jade", "Cobalt"][j // 17],
                    [
                        (x, -0.651 + 0.012 * j, 0.096 + 0.011 * cos(131 * x + pi * j))
                        for x in np.linspace(-0.553, 0.553, 137)
                    ],
                    0.008,
                )
            rod("Birch", (-0.589, 0.256, 0.116), (0.589, 0.256, 0.116), 0.059)
        else:
            table(0, -0.884, 0, 1.713, 0.714, 0.804)
            cyl("Pewter", 0, 0.036, 0.193, 0.447, 0.041).rotation_euler.x = pi / 2
            jewel(0, 0.036, 0.221, 0.088, "Bronze")
            for j in range(36):
                a = j * tau / 36
                box("Iron", 0.446 * cos(a), 0.036 + 0.446 * sin(a), 0.193, 0.08, 0.036, 0.033).rotation_euler.z = (
                    a + 0.5
                )
    elif i == 256:
        plank(-0.66, 1.067)
        for k in S:
            rod("Iron", (0.67 * k, -0.689, 0), (0.67 * k, 0.641, 0), 0.058)
        rod("Iron", (-0.857, 0.643, 0), (0.857, 0.643, 0), 0.059)
        ring("Iron", 0, 0.269, 0, 0.402, 0.029)
        bowl(0, -0.251, 0, 0.613, "Iron")
        for j in range(17):
            a = j * tau / 17
            rock("Slate", 0.621 * cos(a), -0.57, 0.621 * sin(a), 0.156, rng)
            ball("Amber", 0.356 * cos(a), -0.426, 0.356 * sin(a), 0.124, rng.uniform(0.111, 0.269), 0.106)
    elif i == 269:
        for k in S:
            box("Oak", k * 0.396, 0, 0, 0.099, 0.314, 2.22).rotation_euler.x = 0.63
            rod("End", (0.413 * k, 0.599, -0.787), (0.413 * k, -0.748, -0.787), 0.148)
        for j in range(6):
            box("Birch", (j - 2.5) * 0.114, -0.066, 0, 0.111, 0.093, 2.227).rotation_euler.x = 0.63
    elif i in (530, 536, 593):
        table(0, -0.857, 0, 1.692, 0.821, 0.984, True)
        if i == 530:
            for j in range(5):
                bottle(
                    0.309 * (j - 2),
                    0.052,
                    -0.272,
                    0.553 + 0.224 * cos(j * 7),
                    ["Amber", "Jade", "Garnet", "Silver", "Cobalt"][j],
                )
            bowl(-0.221, 0.056, 0.216, 0.297, "Pewter")
            cyl("Linen", 0.573, 0.328, 0.251, 0.067, 0.546)
            ball("Amber", 0.573, 0.706, 0.251, 0.041, 0.123, 0.038)
        elif i == 536:
            for k in S:
                cyl("Bronze", k * 0.356, 0.441, 0, 0.286, 0.796).rotation_euler.x = pi / 2
                for z in (-0.341, 0.333):
                    ring("Gold", k * 0.356, 0.441, z, 0.287, 0.027)
                ball("Lake", k * 0.356, 0.441, 0.394, 0.25, 0.25, 0.071)
                box("End", k * 0.356, 0.162, 0, 0.12, 0.259, 0.423)
            box("Pewter", 0, 0.511, 0, 0.345, 0.086, 0.442)
        else:
            cyl("Iron", 0, 0.624, 0, 0.427, 1.249)
            for h in (0.172, 0.691, 1.043):
                ring("Pewter", 0, h, 0, 0.428, 0.044, "y")
            wire("Bronze", [(0, 1.233, 0), (0, 1.442, 0), (-0.682, 1.442, 0), (-0.682, 0.092, 0)], 0.077)
            ring("Wax", 0, 0.551, 0.551, 0.292, 0.047)
            for j in range(6):
                rod("Iron", (0, 0.551, 0.553), (0.285 * cos(j * pi / 3), 0.551 + 0.285 * sin(j * pi / 3), 0.553), 0.038)
            jewel(0, 0.551, 0.582, 0.078, "Gold")
    elif i == 624:
        plank(-0.714, 1.382, "Lime")
        for k in S:
            for z in S:
                rod("End", (0.977 * k, -0.714, 0.371 * z), (0.977 * k, 0.731, 0), 0.079)
        wire("Hide", [(x, 0.637 + 0.078 * x * x, 0) for x in np.linspace(-0.981, 0.981, 80)], 0.022)
    elif i == 640:
        for j in range(10):
            box("Oak", 0, -0.58, (j - 4.5) * 0.157, 2, 0.139, 0.154)
        for k in S:
            for z in S:
                rod("End", (0.929 * k, -0.52, 0.693 * z), (0.929 * k, 0.783, 0.693 * z), 0.086)
            a, b = np.meshgrid(np.linspace(-0.21, 0.21, 51), np.linspace(-0.502, 0.841, 26))
            grid(
                "Gathered velour",
                "Felt",
                k * 0.811 + a * (1 + b * 0.21),
                b,
                0.735 + 0.044 * np.sin(a * 59),
                (0, 0, -0.03),
            )
        box("Cobalt", 0, -0.498, 0, 1.838, 0.043, 1.247)
        for j in range(12):
            box("Felt" if j % 2 else "Birch", (j - 5.5) * 0.177, 0.838, 0, 0.18, 0.098, 1.699)
            ball("Gold", (j - 5.5) * 0.177, 0.756, 0.829, 0.08, 0.12, 0.051, n=18)
    else:
        raise ValueError(i)
    tilt(22 if i not in (38, 52, 152, 680, 536) else 12, -22, 0)


def trinket(i):
    if i in (33, 34, 347, 351, 663, 664):
        if i == 33:
            wire(
                "Hide",
                [(0.435 * cos(a), -0.391 + 0.014 * a, 0.435 * sin(a)) for a in np.linspace(0, 6 * pi, 280)],
                0.032,
            )
            rod("End", (0.431, -0.4, 0), (-0.626, 0.526, 0.214), 0.084)
        elif i == 34:
            wire("Oak", [(-0.825, -0.713, 0), (-0.816, 0.903, 0), (0.563, 0.903, 0)], 0.041)
            wire("Linen", [(0.551, 0.91, 0), (0.507, 0.086, 0)], 0.007)
            turn("Brick", (0.507, 0, 0), [(0.01, -0.463), (0.131, -0.067), (0.127, 0.046), (0.078, 0.093)])
            for k in S:
                rod("Leaf", (0.513, 0.04, 0), (0.512 + k * 0.083, 0.19, 0), 0.026)
        elif i in (347, 351):
            cyl("Slate" if i == 347 else "Hide", 0, 0, -0.177, 0.922, 0.116, 128).rotation_euler.x = pi / 2
            ring("Bronze", 0, 0, -0.117, 0.864, 0.012)
            for h in (-0.633, 0.336):
                box("Oak", 0, h, -0.088, 0.223, 0.076, 0.092)
                ring("Pewter", 0, h, 0, 0.063, 0.017, "y")
            turn("End", (0, 0, 0), [(0.037, -1), (0.057, 0.563), (0.086, 0.678), (0.052, 0.792)])
            if i == 347:
                wire(
                    "Hide",
                    [(0.164 - 0.164 * cos(t), 0.741 + 0.164 * sin(t), 0) for t in np.linspace(0, 3.652, 53)],
                    0.061,
                )
            else:
                for j in range(6):
                    ring("Gold", 0, 0.59 + 0.034 * j, 0, 0.081, 0.012, "y")
                ball("Gold", 0, 0.893, 0, 0.107, 0.161, 0.107)
                jewel(0, 0.914, 0.105, 0.062, "Garnet")
        elif i == 663:
            cyl("Birch", 0, 0, 0, 0.098, 1.82)
            for j in range(7):
                ball("Coal", 0, -0.582 + 0.151 * j, 0.092, 0.037, 0.039, 0.013)
            for y in (-0.877, 0.593, 0.818):
                ring("Gold", 0, y, 0, 0.101, 0.014, "y")
        else:
            for j in range(11):
                wire(
                    "Birch",
                    [
                        (0.012 * (j - 5), -0.896, 0),
                        (0, -0.211, 0),
                        (0.047 * (j - 5), 0.91 + 0.051 * cos(j), 0.172 * sin(j)),
                    ],
                    0.017,
                )
            for j in range(10):
                ring("Hide", 0, -0.448 + 0.025 * j, 0, 0.061, 0.014, "y")
    elif i in (105, 267, 478, 553, 590, 625):
        if i == 105:
            for k in S:
                ring("Iron", k * 0.419, -0.462, 0, 0.269, 0.066)
                for j in range(12):
                    ring("Iron", k * 0.419, -0.19 + 0.091 * j, 0, 0.063, 0.013, "z" if j % 2 else "x")
                jewel(0.419 * k, -0.714, 0.057, 0.072, "Bronze")
        elif i in (267, 478):
            if i == 478:
                for k in S:
                    rod("End", (0.843 * k, -0.551, 0), (0.843 * k, 0.711, 0), 0.144)
                    for j in range(4):
                        ring("Birch", 0.843 * k, 0.304 + 0.036 * j, 0, 0.108, 0.021, "y")
                t = np.linspace(-0.829, 0.829, 77)
                for j in range(3):
                    wire(
                        "Birch",
                        [
                            (x, 0.271 + 0.14 * x * x + 0.016 * sin(34 * x + j * 2), 0.016 * cos(34 * x + j * 2))
                            for x in t
                        ],
                        0.018,
                    )
            else:
                for k in S:
                    wire("Birch", [(0.413 * k, -0.921, 0), (0.413 * k, 0.953, 0)], 0.038)
                for j in range(8):
                    rod("Oak", (-0.503, j * 0.239 - 0.821, 0), (0.503, j * 0.239 - 0.821, 0), 0.062)
        elif i == 553:
            for j in range(18):
                a = j * tau / 18
                ball("Ivory", 0.621 * cos(a), 0.621 * sin(a), 0, 0.13, 0.179, 0.147).rotation_euler.z = a
                jewel(0.621 * cos(a), 0.621 * sin(a), 0.134, 0.063, "Gold" if j % 3 else "Oxide")
            ring("Hide", 0, 0, 0, 0.614, 0.046)
        elif i == 590:
            for k in S:
                x = 0.414 * k
                ring("Bronze", x, 0, 0, 0.356, 0.054)
                ball("Lake", x, 0, 0, 0.337, 0.337, 0.129)
                box("Hide", 0.776 * k, 0, -0.419, 0.094, 0.098, 0.869)
                wire("Hide", [(0.776 * k, 0, -0.811), (0.683 * k, -0.237, -1.035)], 0.053)
            wire("Gold", [(-0.129, 0, 0), (0, 0.069, 0.021), (0.129, 0, 0)], 0.033)
        else:
            ring("Oak", 0, 0.266, 0, 0.643, 0.042)
            for j in range(17):
                a = tau * j / 17
                wire(
                    "Birch",
                    [
                        (0.647 * cos(a), 0.266 + 0.647 * sin(a), 0),
                        (0.647 * cos(a + 2.228), 0.266 + 0.647 * sin(a + 2.228), 0.018),
                    ],
                    0.008,
                )
            for j in (-1, 0, 1):
                wire("Hide", [(0.375 * j, -0.193, 0), (0.38 * j, -0.763, 0)], 0.011)
                for k in range(3):
                    ball("Cobalt" if k % 2 else "Bronze", 0.375 * j, -0.363 - k * 0.076, 0, 0.044)
                ball("Linen", 0.38 * j, -0.818, 0, 0.061, 0.228, 0.034)
    elif i in (540, 543):
        plank(-0.231, 1.022, "Granite")
        ring("Gold", 0, -0.22, 0, 0.879, 0.014, "y")
        for j in range(5):
            a = tau * j / 5
            rod(
                "Gold",
                (0.862 * cos(a), -0.221, 0.862 * sin(a)),
                (0.862 * cos(a + tau * 0.4), -0.221, 0.862 * sin(a + tau * 0.4)),
                0.027,
            )
            if i == 540:
                cyl("Linen", 0.804 * cos(a), -0.041, 0.804 * sin(a), 0.047, 0.364)
                ball("Amber", 0.804 * cos(a), 0.24, 0.804 * sin(a), 0.04, 0.101, 0.044)
        if i == 543:
            for k in S:
                rod("Iron", (0.27 * k, -0.223, 0), (0.27 * k, 0.617, 0), 0.079)
            rod("Bronze", (-0.27, -0.174, 0), (0.27, -0.174, 0), 0.086)
            for k in S:
                ball("Gold", 0.27 * k, 0.639, 0, 0.089)
        tilt(52 if i == 540 else 12, 13, 0)
        return
    else:
        raise ValueError(i)
    if i in (33, 34, 105, 478):
        z = {33: -0.481, 34: -0.155, 105: -0.136, 478: -0.129}[i]
        cyl("Earth" if i != 478 else "Moss", 0, 0, z - 0.087, 0.957, 0.168, 104).rotation_euler.x = pi / 2
        ring("Bronze", 0, 0, z - 0.011, 0.901, 0.011)
        for j in range(12):
            a = tau * j / 12
            ball("Bronze", 0.904 * cos(a), 0.904 * sin(a), z, 0.017, n=16)
    tilt(11, -16, {663: -43, 664: -32, 590: -34, 347: -9}.get(i, 0))


def tool(i):
    rng = np.random.default_rng(i)
    if i in (123, 161):
        box("Iron" if i == 123 else "Oak", 0, 0, 0, 1.49, 0.381, 0.635, 0.041)
        if i == 161:
            for j in range(28):
                for k in range(8):
                    rod(
                        "Pewter",
                        (0.048 * (j - 13.5), 0.177, 0.069 * (k - 3.5)),
                        (0.048 * (j - 13.5), 0.411 + rng.uniform(-0.02, 0.014), 0.069 * (k - 3.5)),
                        0.012,
                    )
        else:
            for j in range(6):
                x = (j - 2.5) * 0.222
                box("Coal", x, 0.194, 0, 0.166, 0.02, 0.471)
                ring("Bronze", x, 0.201, 0, 0.084, 0.014, "y", 2.79)
    elif i in (126, 142, 157, 518):
        cyl("End", 0, -0.121, 0, 0.058, 1.534)
        if i == 126:
            for j in range(84):
                a = j * tau / 84
                wire(
                    "Birch",
                    [
                        (0.042 * cos(a), 0.224, 0.044 * sin(a)),
                        (0.093 * cos(a), 0.412, 0.087 * sin(a)),
                        (0.343 * cos(a), 0.961 + 0.014 * cos(j), 0.128 * sin(a)),
                    ],
                    0.013,
                )
            ring("Hide", 0, 0.437, 0, 0.108, 0.031, "y")
        else:
            if i == 142:
                turn("Iron", (0, 0.574, 0), [(0.036, -0.319), (0.284, 0.037), (0.241, 0.201), (0.131, 0.317)])
            else:
                x, y = np.meshgrid(np.linspace(-1, 1, 31), np.linspace(0.331, 1.042, 41))
                grid(
                    "Curved scoop",
                    "Pewter",
                    x * 0.359 * (1 - (y - 0.423) ** 2 * (2.36 if i == 157 else 0.7)),
                    y,
                    0.089 * x * x,
                    (0, 0, -0.038),
                )
                if i == 518:
                    turn("Pewter", (0.616, -0.755, 0), [(0.224, 0), (0.361, 0.701), (0.314, 0.701), (0.191, 0.033)])
                    ring("Iron", 0.616, -0.077, 0, 0.357, 0.023)
            if i == 142:
                rod("Oak", (0.363, -0.773, 0), (0.711, 0.083, 0), 0.068)
    elif i == 130:
        for k in S:
            ring("Iron", k * 0.143, -0.618, 0, 0.122, 0.034, "z", 1.871)
            rod("Pewter", (k * 0.141, -0.404, 0), (-k * 0.036, 0.371, 0.021 * k), 0.043)
            rod("Silver", (-k * 0.036, 0.334, 0.021 * k), (-k * 0.181, 0.884, 0.041 * k), 0.054)
        jewel(0, 0.193, 0.062, 0.052, "Bronze")
    elif i == 122:
        for k in S:
            rod("Pewter", (0.274 * k, -0.922, 0), (-0.178 * k, 0.477, 0.035 * k), 0.079)
            wire(
                "Iron",
                [(-0.178 * k, 0.467, 0.035 * k), (-0.225 * k, 0.633, 0.029 * k), (-0.074 * k, 0.821, 0.034 * k)],
                0.056,
            )
        jewel(0, -0.05, 0.111, 0.079, "Bronze")
    elif i == 125:
        turn("Birch", (0, 0, 0), [(0.05, -0.943), (0.104, -0.855), (0.092, -0.429), (0.061, -0.334)])
        ring("Gold", 0, -0.374, 0, 0.079, 0.013, "y")
        box("Pewter", 0, 0.218, 0, 0.126, 1.154, 0.055)
        box("Silver", 0, 0.837, 0, 0.173, 0.112, 0.043)
    elif i in (41, 136, 141, 143):
        box("Birch" if i == 141 else "Pewter", 0, 0, 0, 1.53, 0.376 if i in (41, 136) else 0.216, 0.056)
        for j in range(41):
            x = (j - 20) * 0.037
            if i in (41, 136):
                box("Pewter", x, -0.198, 0, 0.033, 0.051, 0.05, 0.002).rotation_euler.z = 0.631
            else:
                box("Earth" if i == 141 else "Iron", x, 0.022, 0, 0.006, 0.143 if j % 5 == 0 else 0.08, 0.061)
        if i != 141:
            for k in S if i == 41 else [1]:
                box("Hide", 0.834 * k, 0, 0, 0.214, 0.574 if i == 41 else 0.259, 0.151, 0.051)
                jewel(k * 0.791, 0, 0.081, 0.039, "Gold")
    elif i == 124:
        bowl(0, -0.72, 0, 0.414, "Iron")
        rod("Iron", (0, -0.516, -0.313), (0, 0.881, -0.341), 0.076)
        ring("Bronze", 0, 0.877, -0.326, 0.091, 0.028)
    elif i == 127:
        for k in S:
            ball("Oak", 0, 0, 0.149 * k, 0.498, 0.733, 0.086).rotation_euler.x = 0.107 * k
            rod("End", (0, 0.617, 0.197 * k), (0, 0.991, 0.215 * k), 0.106)
        for j in range(8):
            ball("Hide", 0, 0, -0.118 + j * 0.034, 0.485, 0.704, 0.023)
        cyl("Pewter", 0, -0.783, 0, 0.091, 0.491)
    elif i in (468, 469, 483, 488, 490):
        plank(-0.411, 1)
        for j in range(7):
            x, z = 0.218 * (j - 3), rng.uniform(-0.41, 0.41)
            if i in (483, 488, 490):
                turn(
                    {483: "Iron", 488: "Oak", 490: "Pewter"}[i],
                    (x, -0.414, z),
                    [
                        (0.031, 0),
                        (0.046 if i == 483 else 0.106, 0.522),
                        (0.068 if i == 483 else 0.022, rng.uniform(0.598, 0.968)),
                    ],
                    5,
                    False,
                ).rotation_euler.z = rng.uniform(-0.36, 0.36)
            else:
                box("Bronze" if i == 468 else "Iron", x, -0.334, z, 0.168, 0.082, 0.716, 0.021)
                for k in S:
                    jewel(x, -0.264, z + 0.235 * k, 0.049, "Oxide")
    elif i in (285, 286):
        turn(
            "Silver",
            (0, 0, 0),
            [(0.012, -0.913), (0.054, -0.426), (0.071, 0.431), (0.118, 0.484), (0.123, 0.812), (0.053, 0.876)],
        )
        if i == 285:
            ball("Oak", 0, -0.593, 0, 0.214, 0.418, 0.064)
        else:
            ball("Wax", 0, 0.711, 0, 0.131, 0.256, 0.131)
    else:
        raise ValueError(i)
    if i in (122, 124, 125, 126, 127, 130, 141, 142, 143, 157, 285, 286):
        z = {
            122: -0.121,
            124: -0.472,
            125: -0.112,
            126: -0.166,
            142: -0.291,
            157: -0.119,
            285: -0.158,
            286: -0.157,
            127: -0.32,
            130: -0.104,
            141: -0.049,
            143: -0.093,
        }[i]
        # Rotate the mounting board about its own centre, with visible end grain and pins.
        cyl("Oak", 0, 0, z - 0.074, 0.938, 0.143, 112).rotation_euler.x = pi / 2
        ring("Bronze", 0, 0, z - 0.014, 0.916, 0.011)
        for y in np.arange(-0.75, 0.751, 0.212):
            w = 2 * np.sqrt(0.904**2 - y * y)
            box("Beam", 0, y, z, w, 0.009, 0.008, 0.002)
            for k in S:
                ball("Iron", k * (w / 2 - 0.039), y + 0.026, z, 0.015, n=12)
        for k in S:
            ball("Bronze", k * 0.073, -0.249, z + 0.017, 0.029)
        if i == 127:
            ring("Bronze", 0, 0, 0.251, 0.399, 0.017, "z", 1.429)
            for a in np.arange(16) * tau / 16:
                ball("Gold", 0.399 * cos(a), 0.569 * sin(a), 0.247, 0.021, n=16)
    if i in (285, 518):
        tilt(18, -11, -42 if i == 285 else 27)
        return
    tilt(
        23 if i in (123, 161, 468, 469, 483, 488, 490) else 14,
        -24,
        0 if i in (123, 161, 468, 469, 483, 488, 490) else -36 if i in (41, 136, 141, 143) else 39,
    )


def workshop(i, source):
    if i in (40, 117, 118, 135, 137, 139, 156, 349, 353, 519):
        from blender_handtools import build

        return build(i)
    if i in (35, 36, 37, 47, 58, 160, 308):
        cart(i)
    elif i in (32, 38, 49, 52, 144, 152, 216, 256, 269, 530, 536, 593, 624, 640, 680):
        apparatus(i)
    elif i in (33, 34, 105, 267, 347, 351, 478, 540, 543, 553, 590, 625, 663, 664):
        trinket(i)
    elif i in (134, 245):
        from blender_sculpt import sculpt

        sculpt(i, source)
    else:
        tool(i)
