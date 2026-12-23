"""Construction primitives for the free-standing inventory miniatures. Y is up."""

import math
from math import cos, sin, tau

import bpy
import numpy as np
from blender_inlay import metal, wires
from blender_sprites import surface
from mathutils import Vector

# Palette in linear light. Grain runs along the long dimension of each board.
PALETTE = {
    "Oak": ((0.029, 0.006, 0.002), (0.415, 0.122, 0.03), 0.03, 0.51, 44, (0.064, 1, 1)),
    "End": ((0.052, 0.011, 0.004), (0.61, 0.231, 0.057), 0.04, 0.52, 46, (1, 0.056, 1)),
    "Beam": ((0.008, 0.002, 0.001), (0.152, 0.043, 0.011), 0.04, 0.62, 38, (1, 1, 0.06)),
    "Birch": ((0.149, 0.048, 0.011), (0.85, 0.481, 0.17), 0.02, 0.58, 45, (0.073, 1, 1)),
    "Lime": ((0.097, 0.074, 0.048), (0.667, 0.51, 0.307), 0, 0.84, 67, (1, 1, 1)),
    "Slate": ((0.015, 0.019, 0.025), (0.179, 0.185, 0.193), 0.07, 0.68, 82, (1, 1, 1)),
    "Granite": ((0.055, 0.041, 0.032), (0.536, 0.467, 0.372), 0.02, 0.74, 94, (1, 0.62, 1)),
    "Brick": ((0.041, 0.008, 0.003), (0.473, 0.098, 0.032), 0.02, 0.78, 79, (1, 1, 1)),
    "Iron": ((0.008, 0.008, 0.009), (0.162, 0.158, 0.16), 0.67, 0.42, 99, (1, 1, 1)),
    "Pewter": ((0.092, 0.087, 0.079), (0.624, 0.615, 0.586), 0.69, 0.37, 143, (1, 1, 1)),
    "Paper": ((0.316, 0.164, 0.049), (0.963, 0.781, 0.414), 0, 0.72, 153, (1, 1, 0.6)),
    "Hide": ((0.047, 0.01, 0.002), (0.339, 0.077, 0.019), 0.09, 0.47, 88, (1, 1, 1)),
    "Earth": ((0.016, 0.009, 0.005), (0.178, 0.085, 0.028), 0.02, 0.87, 72, (1, 1, 1)),
    "Moss": ((0.013, 0.021, 0.002), (0.214, 0.303, 0.021), 0, 0.85, 37, (1, 1, 1)),
    "Leaf": ((0.005, 0.019, 0.001), (0.062, 0.282, 0.013), 0, 0.64, 58, (1, 1, 1)),
    "Felt": ((0.024, 0.004, 0.005), (0.563, 0.007, 0.012), 0, 0.72, 196, (1, 0.67, 1)),
    "Linen": ((0.26, 0.197, 0.14), (0.919, 0.838, 0.681), 0, 0.82, 193, (1, 0.69, 1)),
    "Coal": ((0.002, 0.002, 0.003), (0.038, 0.034, 0.039), 0.14, 0.52, 117, (1, 1, 1)),
    "Amber": ((0.418, 0.032, 0.002), (0.995, 0.561, 0.031), 0, 0.27, 8, (1, 0.45, 1)),
    "Lake": ((0.004, 0.041, 0.053), (0.126, 0.316, 0.375), 0.19, 0.165, 8, (1, 2, 1)),
}
S = (-1, 1)


def mat(name):
    if not isinstance(name, str):
        return name
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    if name not in PALETTE:
        return metal(name)
    m = surface(name, *PALETTE[name])
    tree = m.node_tree
    shader = tree.nodes["Principled BSDF"]
    if name in ("Linen", "Felt"):
        shader.inputs["Sheen Weight"].default_value = 0.31
    if name == "Amber":
        shader.inputs["Emission Color"].default_value = (1, 0.187, 0.006, 1)
        shader.inputs["Emission Strength"].default_value = 1.42
    if name == "Lake":
        shader.inputs["Coat Weight"].default_value = 0.87
    return m


def geometry(name, m, v, f, bevel=0, smooth=False):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(v, [], f)
    mesh.materials.append(mat(m))
    if smooth:
        mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), bool))
    ob = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(ob)
    if bevel:
        mod = ob.modifiers.new("Chamfer", "BEVEL")
        mod.width = bevel
        mod.segments = 4
        ob.modifiers.new("Planar normals", "WEIGHTED_NORMAL")
    return ob


def box(m, x, y, z, w, h, d, b=0.01, name="Board"):
    v = [(i * w / 2, j * h / 2, k * d / 2) for i in S for j in S for k in S]
    f = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    ob = geometry(name, m, v, f, min(b, 0.41 * min(w, h, d)))
    ob.location = (x, y, z)
    return ob


def rod(m, start, end, r, depth=None):
    a, b = Vector(start), Vector(end)
    ob = box(m, *((a + b) * 0.5), r, (b - a).length, depth or r, r * 0.125, "Strut")
    ob.rotation_euler = (b - a).to_track_quat("Y", "Z").to_euler()
    return ob


def wire(m, path, r=0.012, loop=False):
    mat(m)
    return wires("Filament", m, [path], r, loop)


def ring(m, x, y, z, r, t=0.015, axis="z", ratio=1):
    a = np.linspace(0, tau, 96, endpoint=False)
    u, v = r * np.cos(a), r * np.sin(a) * ratio
    values = {"x": (0, u, v), "y": (u, 0, v), "z": (u, v, 0)}[axis]
    ob = wire(m, np.column_stack([component + 0 * a for component in values]), t, True)
    ob.location = (x, y, z)
    return ob


def turn(m, xyz, profile, n=80, smooth=True, closed=False):
    """Sweep radii and heights into a capped vessel or a closed annular section."""
    a = np.arange(n) * tau / n
    v = np.concatenate([np.stack([r * np.cos(a), a * 0 + y, -r * np.sin(a)], axis=1) for r, y in profile])
    idx = np.arange(n * (len(profile) if closed else len(profile) - 1))
    nxt = idx - idx % n + (idx + 1) % n
    f = np.column_stack((idx, nxt, (nxt + n) % len(v), (idx + n) % len(v))).tolist()
    if not closed:
        f.extend([list(range(n))[::-1], list(range(len(v) - n, len(v)))])
    ob = geometry("Turning", m, v.tolist(), f, smooth=smooth)
    ob.location = xyz
    return ob


def cyl(m, x, y, z, r, h, n=80):
    b = min(r * 0.09, h * 0.155)
    return turn(m, (x, y, z), [(r - b, -h / 2), (r, -h / 2 + b), (r, h / 2 - b), (r - b, h / 2)], n)


def ball(m, x, y, z, w, h=None, d=None, n=44):
    a = np.linspace(-1.56, 1.56, n // 2)
    ob = turn(m, (x, y, z), [(cos(t), sin(t)) for t in a], n)
    ob.scale = (w, h or w, d or w)
    return ob


def jewel(x, y, z, r, stone="Garnet"):
    ring("Gold", x, y, z, r, 0.126 * r)
    ball(stone, x, y, z, r * 0.826, r * 0.826, r * 0.52)
    for j in range(6):
        a = tau * j / 6
        ball("Highlight", x + r * 0.93 * cos(a), y + r * 0.93 * sin(a), z + 0.211 * r, 0.117 * r, n=14)


def plank(y=-0.6, r=1, material="Oak"):
    cyl(material, 0, y - 0.056, 0, r, 0.112, 128)
    ring("Bronze", 0, y - 0.039, 0, r, 0.012, "y")
    for z in np.arange(-0.8, 0.81, 0.2) * r:
        x = math.sqrt((0.986 * r) ** 2 - z * z)
        wire("Oxide", [(-x, y, z), (x, y, z)], 0.0035)


def grid(name, m, x, y, z, thickness):
    """Double surface with a continuous return around the perimeter."""
    nr, nc = x.shape
    a = np.arange(nr * nc).reshape(nr, nc)
    q = a[:-1, :-1].ravel()
    faces = np.column_stack((q, q + 1, q + nc + 1, q + nc))
    rim = np.concatenate((a[0, :-1], a[:-1, -1], a[-1, :0:-1], a[:0:-1, 0]))
    nxt = np.roll(rim, -1)
    xyz = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    back = xyz + np.asarray(thickness)
    n = len(xyz)
    side = np.column_stack((rim, rim + n, nxt + n, nxt))
    return geometry(
        name,
        m,
        np.concatenate((xyz, back)).tolist(),
        np.concatenate((faces, n + faces[:, ::-1], side)).tolist(),
        smooth=True,
    )


def bottle(x, y, z, s, m):
    turn(
        m,
        (x, y, z),
        [
            (r * s, h * s)
            for r, h in [
                (0.18, 0),
                (0.231, 0.041),
                (0.231, 0.546),
                (0.208, 0.614),
                (0.085, 0.766),
                (0.081, 0.907),
                (0.119, 0.933),
                (0.119, 0.956),
                (0.075, 0.981),
            ]
        ],
        48,
    )
    cyl("Oak", x, y + 0.991 * s, z, 0.068 * s, 0.088 * s, 32)
    cyl("Paper", x, y + 0.366 * s, z, 0.233 * s, 0.24 * s, 40)
    ring("Bronze", x, y + 0.93 * s, z, 0.109 * s, 0.015 * s, "y")


def make(i, kind, source):
    if kind == "sculpt":
        from blender_sculpt import sculpt as factory
    elif kind == "workshop":
        from blender_artisan import workshop as factory
    elif kind in {"room", "building"}:
        import blender_diorama

        factory = blender_diorama.room if kind == "room" else blender_diorama.building
    else:
        from blender_goods import RECIPES

        factory = RECIPES[kind]
    factory(i, source)
    bpy.context.view_layer.update()


def support(scene, path, points):
    """Frame the viewing stand and chapel ornament against separate scenery."""
    lo = points.min(axis=0)
    hi = points.max(axis=0)
    centre = (lo + hi) * 0.5
    if path.stem == "OBJ+128_53":
        for j in range(9):
            depth = (hi[1] - lo[1] + 0.216) / 9
            box(
                "Oak",
                centre[0],
                centre[1] + (j - 4) * depth,
                lo[2] - 0.062,
                hi[0] - lo[0] + 0.246,
                depth - 0.005,
                0.137,
            )
        for k in S:
            box(
                "End",
                centre[0] + k * ((hi[0] - lo[0]) * 0.5 + 0.112),
                centre[1],
                lo[2] - 0.113,
                0.093,
                depth * 9,
                0.243,
            )
    elif path.stem == "OBJ+512_14":
        camera = scene.camera.rotation_euler.to_matrix()
        cloud = points @ np.asarray(camera)
        low, high = cloud.min(axis=0), cloud.max(axis=0)
        cx, cy, _ = (low + high) / 2
        dx, dy = (high - low)[:2] * 1.06
        for j in range(7):
            cols = 4 + j % 2
            for k in range(cols):
                offset = Vector((cx + dx * ((k + 0.5) / cols - 0.5), cy + dy * (j - 3) / 7, low[2] - 0.127))
                ob = box(
                    "Granite" if (k + j) % 3 else "Slate",
                    *(camera @ offset),
                    dx / cols - 0.009,
                    dy / 7 - 0.009,
                    0.196,
                    0.019,
                )
                ob.rotation_euler = camera.to_euler()
        for k in S:
            offset = Vector((cx + dx * 0.307 * k, cy, low[2] - 0.236))
            ob = box("End", *(camera @ offset), 0.102, dy, 0.107)
            ob.rotation_euler = camera.to_euler()
