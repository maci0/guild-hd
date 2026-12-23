"""Infer rounded, closed volumes for irregular legacy silhouettes.

The matte supplies medial balls. Colour boundaries split larger forms into
interlocking masses, with a common core to keep fine details connected. A
surface net wraps the union in 3D. The paint is sampled independently of depth.
"""

from itertools import product

import bpy
import numpy as np
from blender_collection import smooth
from blender_solid import geometry, mat
from blender_workshop import tilt


def distance(mask):
    d = np.where(mask, 512, 0).astype(np.float32)
    for _ in range(max(mask.shape)):
        old = d
        d = np.minimum(old, 1 + np.minimum.reduce([np.roll(old, j, k) for j in (-1, 1) for k in (0, 1)]))
        d = np.minimum(
            d, 1.4142 + np.minimum.reduce([np.roll(old, (i, j), (0, 1)) for i, j in product((-1, 1), repeat=2)])
        )
        if np.array_equal(old, d):
            break
    return d


def masses(mask):
    d = distance(mask)
    ridge = np.zeros_like(mask)
    for dy, dx in [(0, 1), (1, 0), (1, 1), (1, -1)]:
        a = np.roll(d, (dy, dx), (0, 1))
        b = np.roll(d, (-dy, -dx), (0, 1))
        ridge |= (d >= a) & (d >= b) & (d > a)
    y, x = np.where(ridge & mask)
    for k in np.argsort(-d[y, x]):
        yield y[k], x[k], float(d[y[k], x[k]])


def volume(mask, rgb):
    height, width = mask.shape
    depth = min(208, max(50, int(distance(mask).max() * 2.42) + 26))
    field = np.full((depth, height, width), -1, np.float32)
    mid = depth // 2
    tone = smooth(rgb.mean(axis=-1), 3)
    broad = mask.mean() > 0.273
    layers = [(mask, 0, 0.58 if broad else 0.972)]
    if broad:
        # Split the brighter motifs and coloured areas from the darker ground.
        chroma = np.ptp(rgb, axis=2)
        layers.extend(
            [
                (mask & (tone > np.percentile(tone[mask], 53)), 1, 0.994),
                (mask & (chroma > np.percentile(chroma[mask], 69)), 2, 0.97),
            ]
        )
    for active, layer, scale in layers:
        inside = distance(mask)
        for y, x, size in masses(active):
            if size < 1.6 and layer:
                continue
            radius = max(1.05, size - 0.34)
            reach = max(1.18, radius * scale)
            offset = 0.47 * inside[y, x] + layer * 1.5 if layer else 0
            z = mid + offset
            bounds = tuple(
                slice(max(1, int(p - r - 2)), min(n - 1, int(p + r + 3)))
                for p, r, n in zip((z, y, x), (reach, radius, radius), field.shape)
            )
            zz, yy, xx = np.ogrid[bounds]
            value = 1 - ((zz - z) / reach) ** 2 - ((yy - y) ** 2 + (xx - x) ** 2) / radius**2
            target = field[bounds]
            np.maximum(target, value * radius * 0.5, out=target)
    for _ in range(2):
        field = (field * 6 + sum(np.roll(field, s, axis) for s in (-1, 1) for axis in range(3))) / 12
    return field


def surface_net(field):
    """One vertex per sign-changing voxel and a quad across each crossing."""
    active = field > 0
    ids = np.full(field.shape, -1, np.int32)
    faces = []
    verts = []
    for axis in range(3):
        # Array axes run Z,Y,X. Winding in world coordinates follows X,Y,Z.
        a = np.array(np.where(active != np.roll(active, -1, axis))).T
        b = a + np.eye(3, dtype=int)[axis]
        left, right = field[tuple(a.T)], field[tuple(b.T)]
        pos = a + (b - a) * (left / (left - right))[:, None]
        u, v = np.eye(3, dtype=int)[[(axis + 2) % 3, (axis + 1) % 3]]
        tiles = a[:, None] + np.array([(0, 0, 0), -u, -u - v, -v])
        tiles[left < 0] = tiles[left < 0, ::-1]
        ids[tuple(tiles.reshape(-1, 3).T)] = 0
        faces.append(tiles)
        verts.append(pos)
    ids[ids == 0] = np.arange((ids == 0).sum())
    f = ids[tuple(np.concatenate(faces).reshape(-1, 3).T)].reshape(-1, 4)
    weights = np.bincount(f.ravel())
    points = np.concatenate(verts)
    xyz = np.stack([np.bincount(f.ravel(), np.repeat(axis, 4)) / weights for axis in points.T[::-1]], axis=1)
    return xyz, f


def sculpt(i, source):
    image = bpy.data.images.load(str(source))
    w, h = image.size
    image.scale(round(224 * w / max(w, h)), round(224 * h / max(w, h)))
    w, h = image.size
    rgba = np.empty(w * h * 4, np.float32)
    image.pixels.foreach_get(rgba)
    bpy.data.images.remove(image)
    rgba = np.pad(rgba.reshape(h, w, 4), ((6, 6), (6, 6), (0, 0)))
    alpha = rgba[:, :, 3]
    mask = smooth(alpha, 4) > 0.411
    rgb = rgba[:, :, :3].copy()
    for channel in range(3):
        fill = smooth(rgb[:, :, channel] * alpha, 14) / np.maximum(smooth(alpha, 14), 0.001)
        rgb[:, :, channel] = np.where(alpha > 0.83, rgb[:, :, channel], fill)
    mount(i, mask, rgb)


def cast(mask, rgb):
    field = volume(mask, rgb)
    xyz, f = surface_net(field)
    points = (xyz - np.array(field.shape[::-1]) * 0.5) / 112
    colour = rgb[tuple(np.rint(xyz[:, 1::-1]).astype(int).T)]
    m = mat("Pewter").copy()
    m.name = "Mineral pigments"
    tree = m.node_tree
    shader = tree.nodes["Principled BSDF"]
    attr = tree.nodes.new("ShaderNodeVertexColor")
    attr.layer_name = "Enamel"
    tree.links.new(attr.outputs["Color"], shader.inputs["Base Color"])
    shader.inputs["Metallic"].default_value = 0.264
    ob = geometry("Lost wax miniature", m, points.tolist(), f.tolist(), smooth=True)
    paint = ob.data.color_attributes.new(name="Enamel", type="FLOAT_COLOR", domain="POINT")
    if not np.isfinite(colour).all():
        raise ValueError("Non-finite source paint")
    # Clamp before exponentiation. Values under this bound already hit the pigment floor.
    colours = np.column_stack(
        (np.clip(colour.astype(np.float64).clip(0.05, 1) ** 2.2 * 1.394, 0.003, 1), np.ones(len(points)))
    )
    if not np.isfinite(colours).all():
        raise ValueError("Non-finite pigment")
    paint.data.foreach_set("color", colours.astype(np.float32).ravel())
    smooth_mod = ob.modifiers.new("Polish", "SMOOTH")
    smooth_mod.iterations = 11
    smooth_mod.factor = 0.66
    sub = ob.modifiers.new("Finish", "SUBSURF")
    sub.levels = sub.render_levels = 1
    return ob


def cutout(mask, coords):
    """Select painted regions in normalized, top-left image coordinates."""
    h, w = mask.shape
    y, x = np.indices(mask.shape, dtype=float)
    y = 200 * (1 - (y - 6) / (h - 12))
    x = 200 * (x - 6) / (w - 12)
    active = np.zeros_like(mask)
    for (x0, y0), (x1, y1) in zip(coords, coords[1:] + coords[:1]):
        if y0 != y1:
            active ^= ((y0 > y) != (y1 > y)) & (x < (x1 - x0) * (y - y0) / (y1 - y0) + x0)
    return mask & active


def mount(i, mask, rgb):
    from math import cos, pi, sin, tau

    from blender_diorama import table
    from blender_goods import skull
    from blender_solid import S, ball, box, cyl, jewel, plank, ring, rod, turn, wire

    def piece(coords, z=0):
        ob = cast(cutout(mask, coords), rgb)
        ob.location.z = z
        return ob

    if i in (134, 633, 672):
        if i == 134:
            coords = [(43, 178), (55, 151), (100, 98), (151, 37), (181, 21), (176, 48), (125, 100), (72, 182)]
        elif i == 633:
            coords = [
                (13, 158),
                (57, 137),
                (117, 93),
                (125, 81),
                (136, 91),
                (196, 64),
                (199, 100),
                (157, 114),
                (163, 128),
                (139, 120),
                (73, 151),
            ]
        else:
            coords = [
                (19, 72),
                (27, 44),
                (65, 34),
                (113, 36),
                (128, 54),
                (85, 57),
                (58, 70),
                (67, 89),
                (93, 94),
                (133, 86),
                (129, 106),
                (184, 140),
                (139, 175),
                (81, 123),
                (29, 107),
            ]
        cyl("Oak", 0, 0, -0.187, 1.012, 0.173, 128).rotation_euler.x = pi / 2
        ring("Bronze", 0, 0, -0.093, 0.979, 0.014)
        for j in range(-4, 5):
            y = 0.207 * j
            x = np.sqrt(0.966**2 - y * y)
            wire("Earth", [(-x, y, -0.1), (x, y, -0.1)], 0.006)
            for k in S:
                ball("Bronze", k * (x - 0.049), y + 0.036, -0.097, 0.022, n=16)
        piece(coords, 0.077)
    elif i == 175:
        turn("End", (-0.334, -1, 0), [(0.539, 0), (0.514, 0.428), (0.467, 0.53)], 28, False)
        cyl("Birch", -0.334, -0.47, 0, 0.464, 0.023)
        for k in range(5):
            ring("Oak", -0.334, -0.456, 0, 0.081 * k + 0.048, 0.006, "y")
        piece([(0, 0), (200, 0), (200, 85), (109, 114), (93, 151), (27, 154), (0, 131)])
    elif i == 366:
        skull(-0.442, -0.251, 0.113, 0.747, "Moss")
        piece([(31, 0), (200, 0), (200, 200), (142, 200), (124, 146), (70, 149), (104, 109), (27, 6)], -0.189)
    elif i in (487, 561, 571, 533):
        plank(-0.831, 1.143, "Slate" if i != 487 else "Oak")
        for j in range(8):
            for k in range(5):
                box(
                    "End" if i == 487 else "Granite" if i != 533 else "Slate",
                    0.359 * (k - 2),
                    -0.725 + j * 0.221,
                    -0.419,
                    0.352,
                    0.214,
                    0.207,
                )
        if i == 487:
            table(0.545, -0.827, 0.236, 0.563, 0.674, 0.497)
            piece([(52, 0), (87, 0), (95, 109), (109, 112), (116, 178), (33, 189), (26, 116), (51, 111)], 0.166)
        if i == 533:
            for j in S:
                box("End", j * 0.326, 0.041, 0.047, 0.088, 1.741, 0.257)
                for k in range(6):
                    jewel(j * 0.326, 0.814 - 0.301 * k, 0.205, 0.028, "Silver")
            for h in (0.708, -0.577):
                box("Birch", 0, h, 0.047, 0.717, 0.133, 0.242)
            for j in range(7):
                box("Iron", 0.079 * (j - 3), 0.093, 0.089, 0.041, 1.257, 0.075)
            box("Felt", 0, -0.746, 0.632, 1.529, 0.094, 0.624)
            for j in S:
                rod("Bronze", (-0.862, -0.513, 0.537 + j * 0.24), (0.839, -0.704, 0.637 + j * 0.24), 0.058)
        if i == 561:
            for k in S:
                box("End", 0.747 * k, 0.037, 0.031, 0.079, 1.757, 0.096)
            box("Granite", 0, -0.541, 0.216, 1.561, 0.574, 0.281)
            box("Bronze", 0, -0.277, 0.216, 1.604, 0.057, 0.351)
            for j in range(3):
                ring("Gold", (j - 1) * 0.43, -0.528, 0.372, 0.142, 0.017)
            piece([(32, 0), (79, 0), (77, 141), (47, 141)], 0.151)
            piece([(76, 0), (131, 0), (130, 140), (93, 140)], 0.146)
        if i == 571:
            for k in S:
                box("End", k * 0.552, -0.346, 0.161, 0.084, 0.978, 1.026)
            for j in range(7):
                box("Oak", 0, -0.682 + j * 0.054, -0.261 + 0.153 * j, 1.044, 0.078, 0.142)
            turn("Iron", (-0.403, -0.311, 0.463), [(0.152, 0), (0.202, 0.426), (0.171, 0.422), (0.129, 0.058)])
            ring("Pewter", -0.403, 0.094, 0.463, 0.204, 0.023)
    elif i == 521:
        box("Hide", 0, -0.151, -0.124, 1.72, 1.227, 0.133, 0.059)
        cyl("End", -0.777, -0.151, -0.037, 0.161, 1.389)
        for k in S:
            box("Bronze", 0, -0.151 + 0.594 * k, -0.044, 1.756, 0.067, 0.031)
            box("Bronze", 0.844 * k, -0.151, -0.044, 0.047, 1.241, 0.035)
        for j in range(8):
            ball("Gold", -0.668 + 0.199 * j, -0.723, -0.019, 0.019, n=20)
        for coords in [
            [(55, 57), (97, 71), (71, 163), (38, 146)],
            [(107, 71), (129, 74), (148, 174), (86, 174)],
            [(131, 87), (163, 86), (151, 134), (146, 163), (121, 148)],
        ]:
            piece(coords, 0.05)
    elif i == 556:
        plank(-0.793, 1.154)
        turn(
            "Ivory",
            (0, 0, 0),
            [
                (0.103, -0.54),
                (0.133, -0.497),
                (0.124, -0.286),
                (0.298, -0.199),
                (0.324, 0.651),
                (0.294, 0.711),
                (0.252, 0.714),
                (0.238, -0.173),
                (0.072, -0.213),
                (0.078, -0.489),
            ],
            64,
            True,
            True,
        ).rotation_euler.z = -0.993
        ring("Bronze", -0.392, -0.247, 0, 0.129, 0.017, "y").rotation_euler.z = -0.993
        cyl("End", -0.691, -0.628, -0.229, 0.149, 0.367).rotation_euler.z = 1.324
        rng = np.random.default_rng(i)
        for j in range(91):
            h = rng.uniform(-0.726, -0.341)
            ball("Granite", -0.481 + h * 0.269 + rng.uniform(-0.086, 0.116), h, rng.uniform(-0.077, 0.076), 0.037, n=12)
        ball("Earth", -0.563, -0.713, 0.221, 0.331, 0.121, 0.398)
    elif i in (600, 603, 607, 611, 613):
        for k in range(9):
            box("Slate" if k % 3 else "Granite", 0, -0.731, (k - 4) * 0.215, 1.969, 0.137, 0.209)
        for k in S:
            x = 0.162
            z = 0.411 * k
            ring("End", x, -0.187, z, 0.431, 0.067)
            ring("Iron", x, -0.187, z, 0.493, 0.021)
            for j in range(10):
                a = tau * j / 10
                rod("Birch", (x, -0.187, z), (x + 0.412 * cos(a), -0.187 + 0.412 * sin(a), z), 0.041)
            jewel(x, -0.187, z + 0.052 * k, 0.084, "Bronze")
        box("Oak", 0.11, -0.264, 0, 1.337, 0.26, 0.681)
        piece([(0, 0), (200, 0), (200, 114), (151, 130), (135, 113), (109, 93), (98, 105), (34, 109), (0, 106)], 0.02)
        piece([(121, 86), (139, 76), (186, 111), (189, 124), (141, 137)], -0.151)
    elif i == 604:
        plank(-0.691, 0.962, "Lime")
        for k in S:
            box("Bronze", k * 0.428, -0.036, 0.136, 0.411, 1.317, 0.353, 0.039)
            box("Gold", k * 0.426, 0.607, 0.132, 0.442, 0.066, 0.372)
        cyl("Iron", 0, 0.252, 0, 0.226, 0.739)
        box("Birch", 0, 0.717, 0, 0.102, 0.796, 0.104)
        box("Gold", 0, 0.346, 0.122, 0.947, 0.173, 0.196)
    elif i == 608:
        ring("Bronze", 0, 0.213, 0, 0.609, 0.112)
        ring("Gold", 0, 0.213, 0.095, 0.601, 0.027)
        for a in (0, pi / 2):
            rod(
                "Pewter",
                (-0.574 * cos(a), 0.213 - 0.574 * sin(a), 0),
                (0.574 * cos(a), 0.213 + 0.574 * sin(a), 0),
                0.064,
            )
        turn("Bronze", (0, -0.879, 0), [(0.713, 0), (0.669, 0.078), (0.22, 0.182), (0.115, 0.216), (0.124, 0.451)])
    elif i == 658:
        plank(-0.571, 1.036)
        for coords, z in [
            ([(29, 0), (95, 0), (95, 51), (68, 67), (82, 131), (59, 131), (49, 62), (26, 58)], -0.214),
            ([(104, 0), (172, 0), (174, 79), (140, 74), (128, 143), (111, 143)], -0.211),
            (
                [
                    (87, 0),
                    (119, 0),
                    (117, 61),
                    (139, 63),
                    (136, 86),
                    (115, 83),
                    (111, 157),
                    (95, 157),
                    (95, 78),
                    (76, 78),
                    (77, 66),
                    (89, 67),
                ],
                0.196,
            ),
        ]:
            piece(coords, z)
        box("Granite", -0.319, -0.381, 0.49, 0.38, 0.411, 0.37, 0.074)
        jewel(-0.311, -0.212, 0.694, 0.111, "Gold")
    else:
        cast(mask, rgb)
    tilt(
        14 if i in (487, 521, 533, 556, 561, 571, 600, 603, 607, 611, 613, 658) else 6,
        -18 if i in (600, 603, 607, 611, 613) else -12 if i % 2 else 12,
        0,
    )
