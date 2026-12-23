"""Hand tools for the workshop inventory cells. Local Y is up, +Z faces the viewer."""

from math import cos, pi, radians, sin, tau

import bpy
import numpy as np
from blender_solid import S, ball, box, cyl, geometry, grid, ring, rod, turn, wire
from blender_sprites import surface
from blender_workshop import tilt
from mathutils import Vector


def finishes():
    scene = bpy.context.scene
    scene.eevee.taa_render_samples = 3
    scene.world.color = (0.28, 0.275, 0.284)
    for ob in scene.objects:
        if ob.type == "LIGHT":
            if ob.location.x > 0 or ob.location.y < 0:
                ob.data.use_shadow = False
            else:
                ob.data.size = 1.75
                ob.data.energy = 220
    bpy.ops.object.light_add(type="AREA", location=(1.7, 2.9, -3.1))
    rim = bpy.context.object
    rim.rotation_euler = (-rim.location).to_track_quat("-Z", "Y").to_euler()
    rim.data.size = 2.1
    rim.data.energy = 150
    rim.data.use_shadow = False
    for name, dark, light, metal, rough, scale, grain in [
        ("Forged", (0.011, 0.009, 0.012), (0.24, 0.207, 0.214), 0.82, 0.35, 46, (1, 1, 1)),
        ("Edge", (0.153, 0.126, 0.108), (0.84, 0.84, 0.83), 0.83, 0.24, 153, (0.13, 1, 1)),
        ("Brass", (0.088, 0.031, 0.004), (0.79, 0.438, 0.075), 0.79, 0.32, 118, (1, 1, 1)),
        ("Ash", (0.046, 0.012, 0.003), (0.56, 0.23, 0.063), 0, 0.49, 54, (1, 0.054, 1)),
        ("Horn", (0.187, 0.115, 0.047), (0.97, 0.861, 0.634), 0.015, 0.36, 38, (1, 0.32, 1)),
        ("Leather", (0.016, 0.004, 0.001), (0.22, 0.063, 0.009), 0.01, 0.63, 170, (1, 1, 1)),
        ("Walnut", (0.012, 0.003, 0.001), (0.265, 0.085, 0.023), 0, 0.55, 61, (0.049, 1, 1)),
        ("Beech", (0.067, 0.028, 0.007), (0.6, 0.343, 0.109), 0, 0.49, 62, (0.055, 1, 1)),
        ("Block", (0.022, 0.008, 0.001), (0.297, 0.119, 0.022), 0, 0.61, 44, (1, 0.09, 1)),
        ("Endgrain", (0.028, 0.012, 0.006), (0.52, 0.262, 0.074), 0, 0.64, 87, (1, 1, 1)),
        ("Grit", (0.108, 0.069, 0.033), (0.728, 0.507, 0.272), 0.035, 0.81, 82, (1, 1, 1)),
        ("Schist", (0.004, 0.009, 0.008), (0.103, 0.149, 0.146), 0.14, 0.52, 54, (0.52, 1, 1)),
    ]:
        tree = surface(name, dark, light, metal, rough, scale, grain).node_tree
        nodes = tree.nodes
        noise = nodes["Noise Texture"]
        noise.inputs["Distortion"].default_value = 0.28 if metal < 0.5 else 0.08
        nodes["Bump"].inputs["Strength"].default_value = 0.43 if metal < 0.5 else 0.25
        nodes["Bump"].inputs["Distance"].default_value = 0.0011 if metal > 0.5 else 0.0037
        roughness = nodes.new("ShaderNodeMapRange")
        roughness.location = (-380, -372)
        roughness.inputs["To Min"].default_value = rough - 0.17
        roughness.inputs["To Max"].default_value = rough + 0.17
        tree.links.new(noise.outputs[0], roughness.inputs[0])
        tree.links.new(roughness.outputs[0], nodes["Principled BSDF"].inputs["Roughness"])


def group(name, angles, offset=(0, 0, 0)):
    # Only group new parts. The mounting surface stays level behind the tool.
    bpy.ops.object.empty_add(type="PLAIN_AXES", location=offset)
    root = bpy.context.object
    root.name = name
    root.rotation_euler = tuple(map(radians, angles))
    for ob in bpy.context.scene.objects:
        if ob.type in {"CURVE", "MESH"} and ob.parent is None:
            ob.parent = root
    return root


def section(name, m, sections, y, z, power=0.42, n=64):
    """Closed forged profiles along X. Each station gives X, half height and half depth."""
    a = np.arange(n) * tau / n

    def rounded(t):
        return np.sign(t) * np.abs(t) ** power

    rings = []
    for x, h, d, *shift in sections:
        rings.append(
            np.column_stack(
                (np.full(n, x), y + (shift[0] if shift else 0) + h * rounded(np.cos(a)), z + d * rounded(np.sin(a)))
            )
        )
    q = np.arange(n * (len(rings) - 1))
    r = q - q % n + (q + 1) % n
    faces = np.stack((q, r, r + n, q + n), axis=1).tolist()
    faces.extend([list(reversed(range(n))), list(range(len(q), len(q) + n))])
    ob = geometry(name, m, np.concatenate(rings).tolist(), faces, smooth=True)
    for cap in list(ob.data.polygons)[-2:]:
        cap.use_smooth = False
    return ob


def pin(x, y, z, r=0.015, metal="Brass"):
    ball(metal, x, y, z, r, r, 0.39 * r, n=18)
    wire("Oxide", [(x - 0.63 * r, y - 0.22 * r, z + 0.305 * r), (x + 0.63 * r, y + 0.22 * r, z + 0.305 * r)], r * 0.058)


def mount(stone=False, level=-0.19):
    # Horizontal end cuts and a separate iron hoop follow the footprint of the old vignette.
    material = "Schist" if stone else "Walnut"
    body = turn(
        material,
        (0, -0.118, level),
        [(0.91, -0.114), (0.964, -0.106), (0.982, -0.091), (0.982, -0.018), (0.971, -0.008), (0.951, 0)],
        160,
    )
    body.rotation_euler.x = pi / 2
    body.scale.z = 0.831
    for h, r in ((-0.084, 0.983), (-0.029, 0.984)):
        ring("Iron", 0, -0.118, level + h, r, 0.006, ratio=0.831)
    for radius, width in ((0.925, 0.005), (0.909, 0.0025)):
        ring("Brass" if not stone else "Edge", 0, -0.118, level + 0.0002, radius, width, ratio=0.831)
    if not stone:
        for v in (-0.607, -0.331, -0.073, 0.18, 0.418, 0.63):
            w = (0.949**2 - (v / 0.831) ** 2) ** 0.5
            wire("Oxide", [(-w, v - 0.118, level), (w, v - 0.118, level)], 0.004)
            for sign in S:
                pin(sign * (w - 0.072), v - 0.151, level + 0.001, 0.015, "Iron")
    for sign in S:
        for j in range(6):
            a = sign * 0.132 + j * tau / 6
            ball("Iron", 0.982 * cos(a), -0.118 + 0.816 * sin(a), level - 0.053, 0.011, n=12)


def attach(root, level, points):
    """Pin the object through the display board at local attachment points."""
    bpy.context.view_layer.update()
    for xy, radius in points:
        x, y, z = root.matrix_world @ Vector((*xy, 0))
        if not (x * x + ((y + 0.118) / 0.831) ** 2 < 0.86):
            raise ValueError((root.name, x, y))
        cyl("Forged", x, y, (z + level) / 2, radius, z - level + 0.02, 32).rotation_euler.x = pi / 2
        for face in (level, level - 0.114):
            cyl("Brass", x, y, face, radius * 1.96, 0.013, 44).rotation_euler.x = pi / 2
            ring("Iron", x, y, face, radius * 1.89, 0.006)
        pin(x, y, level - 0.123, radius * 0.96)
    # Detach the fixed supports from any following tool groups.
    group("Board fittings", (0, 0, 0))


def strap(y0, y1, r, n):
    # Helical thong with a raised edge and a short lapped end.
    cyl("Leather", 0, (y0 + y1) / 2, 0, r, y1 - y0, 64)
    for radius, m, width in ((r, "Hide", 0.007), (r + 0.003, "Earth", 0.0021)):
        angles = np.linspace(0, tau * n, n * 44 + 1)
        wire(m, [(radius * cos(t), y0 + (y1 - y0) * t / (tau * n), radius * sin(t)) for t in angles], width)
    for y in (y0, y1):
        ring("Brass", 0, y, 0, r, 0.006, "y")


def handle(top, base=-0.9, r=0.069, wood="Ash"):
    profile = [
        (0.63, 0),
        (0.95, 0.009),
        (1.12, 0.023),
        (1.17, 0.065),
        (1.12, 0.112),
        (0.91, 0.26),
        (0.88, 0.37),
        (0.92, 0.47),
        (0.79, 0.72),
        (0.86, 0.82),
        (1, 0.9),
        (0.87, 0.96),
        (0.84, 0.997),
        (0.7, 1),
    ]
    turn(wood, (0, 0, 0), [(w * r, base + (top - base) * y) for w, y in profile], 80)
    for y, w in ((0.037, 1.15), (0.052, 1.17), (0.107, 1.13)):
        ring("Oxide", 0, base + (top - base) * y, 0, r * w, 0.0032, "y")
    for sign in S:
        ball("Brass", 0, base + 0.085, sign * r * 1.14, 0.012, 0.012, 0.004, n=18)


def maker(x, y, z, s):
    # Punched lozenge and a pair of dots on the cheek.
    wire("Oxide", [(x + s * u, y + s * v, z) for u, v in [(-1, 0), (0, 0.72), (1, 0), (0, -0.72)]], 0.004, True)
    for j in S:
        ball("Brass", x + j * 0.31 * s, y, z, 0.006, n=12)


def hammer(i):
    smith = i in (118, 156)
    h = 0.598
    handle(h + 0.174, r=0.08 if smith else 0.067)
    if smith:
        section(
            "Fullered head",
            "Forged",
            [
                (-0.487, 0.138, 0.149),
                (-0.445, 0.15, 0.16),
                (-0.358, 0.145, 0.158),
                (-0.213, 0.149, 0.16),
                (-0.143, 0.174, 0.176),
                (-0.092, 0.177, 0.178),
                (0.105, 0.177, 0.178),
                (0.146, 0.169, 0.168),
                (0.265, 0.143, 0.152),
                (0.356, 0.137, 0.144),
                (0.403, 0.138, 0.143),
            ],
            h,
            0,
        )
        for j, x in enumerate((-0.49, 0.404)):
            section(
                "Polished striking face",
                "Edge",
                [(x + a, 0.138 * b, 0.146 * b) for a, b in [(-0.039, 0.91), (-0.024, 1), (0.022, 1), (0.038, 0.925)]],
                h,
                0,
            )
            for sign in S:
                wire("Iron", [(x + sign * 0.018, h + v, 0.147) for v in (-0.095, 0.095)], 0.0022)
        maker(0, h, 0.179, 0.074)
    else:
        section(
            "Claw hammer",
            "Forged",
            [
                (-0.332, 0.103, 0.108),
                (-0.264, 0.094, 0.088),
                (-0.202, 0.09, 0.089),
                (-0.134, 0.126, 0.115),
                (-0.081, 0.134, 0.116),
                (0.047, 0.133, 0.115),
                (0.128, 0.119, 0.113),
                (0.187, 0.091, 0.099),
            ],
            h,
            0,
        )
        turn(
            "Edge", (-0.325, h, 0), [(0.108, -0.06), (0.125, -0.05), (0.128, -0.02), (0.123, 0.033), (0.111, 0.054)]
        ).rotation_euler.z = (pi / 2)
        for side in S:
            section(
                "Forked claw",
                "Edge",
                [
                    (0.15, 0.09, 0.053),
                    (0.215, 0.078, 0.054, -0.011),
                    (0.315, 0.056, 0.049, -0.042),
                    (0.44, 0.025, 0.041, -0.12),
                    (0.475, 0.008, 0.032, -0.157),
                ],
                h,
                side * 0.059,
            )
        maker(0, h, 0.117, 0.049)
    box("Iron", 0, h + 0.176, 0, 0.027, 0.008, 0.081, 0.003)
    for y in (0.326, 0.355):
        ring("Forged", 0, y, 0, 0.066 if smith else 0.056, 0.007, "y")
    strap(-0.729, -0.384, 0.087 if smith else 0.074, 10)
    level = -0.211 if smith else -0.181
    root = group("Hammer", (5, -8, -37), (-0.13 if i == 156 else -0.04, 0.008, 0.012))
    attach(root, level, [((0, -0.354), 0.034), ((0, 0.271), 0.036)])
    if i == 156:
        for j in range(2):
            x = 0.16 + 0.261 * j
            blade = turn(
                "Edge",
                (0, 0, 0),
                [
                    (0.008, -0.511),
                    (0.039, -0.346),
                    (0.046, -0.272),
                    (0.044, 0.343),
                    (0.054, 0.388),
                    (0.052, 0.41),
                    (0.043, 0.424),
                ],
                12,
            )
            blade.scale.z = 0.76
            for y in (0.294, 0.319):
                ring("Forged", 0, y, 0, 0.045, 0.005, "y")
            root = group("Cold chisel", (0, -12, -23 - j * 5), (x, -0.387, -0.152))
            attach(root, level, [((0, -0.186), 0.018), ((0, 0.194), 0.018)])
    mount(i == 156, -0.211 if smith else -0.181)


def bone():
    handle(0.771, -0.846, 0.084, "Horn")
    for j in S:
        ball("Horn", 0.057 * j, -0.826, 0, 0.104, 0.109, 0.132)
        ball("Horn", 0.041 * j, 0.775, 0, 0.079, 0.071, 0.081)
    section(
        "Bone poll",
        "Horn",
        [
            (-0.501, 0.043, 0.051),
            (-0.46, 0.122, 0.115),
            (-0.387, 0.173, 0.145),
            (-0.28, 0.15, 0.143),
            (-0.169, 0.097, 0.104),
            (-0.081, 0.083, 0.097),
            (0.097, 0.125, 0.132),
            (0.16, 0.142, 0.134),
            (0.269, 0.112, 0.111),
            (0.362, 0.092, 0.084),
            (0.452, 0.073, 0.048),
            (0.51, 0.022, 0.021),
        ],
        0.548,
        0,
        0.91,
    )
    for side in S:
        ball("Horn", -0.395, 0.548, 0.082 * side, 0.123, 0.165, 0.093, n=50)
    # Continuous crossed rawhide lashings around the head and haft.
    for side in S:
        for j in (-1, 0, 1):
            wire(
                "Leather",
                [
                    (
                        0.124 * cos(t) + 0.012 * j,
                        0.548 + side * (0.146 * cos(t) - 0.012 * j),
                        (0.129 + side * 0.009) * sin(t),
                    )
                    for t in np.linspace(0, tau, 96, endpoint=False)
                ],
                0.0095,
                True,
            )
    for y in (0.371, 0.398, 0.683, 0.707):
        ring("Leather", 0, y, 0, 0.082, 0.012, "y")
    strap(-0.703, -0.348, 0.093, 13)
    tilt(-12, 194, -128)


def hoe():
    handle(0.688, -0.969, 0.094)
    turn(
        "Forged",
        (0, 0.534, 0),
        [(0.093, -0.127), (0.115, -0.109), (0.118, -0.064), (0.129, 0.058), (0.111, 0.093), (0.102, 0.108)],
    )
    for y in (0.452, 0.606):
        ring("Edge", 0, y, 0, 0.119, 0.008, "y")
    pin(0, 0.533, 0.123, 0.023)
    t, v = np.meshgrid(np.linspace(-1, 1, 52), np.linspace(0, 1, 46))

    # Broad spoon-shaped blade, arched back, thinned and ground at the cutting lip.
    def blade(lo, hi, m):
        k = lo + (hi - lo) * v
        x = -(0.07 + 0.589 * k - 0.051 * t * t * k * k)
        y = 0.524 + t * (0.066 + 0.239 * np.sqrt(k))
        z = 0.041 - 0.087 * k + 0.196 * k * k + 0.105 * t * t * k
        grid("Hardened lip" if lo else "Socket hoe", m, x, y, z, (0, 0, -0.038))

    blade(0, 0.87, "Forged")
    blade(0.87, 1, "Edge")
    for j in S:
        wire(
            "Iron",
            [
                (-0.086 - 0.437 * u, 0.524 + j * 0.043 * (1 - u), 0.041 - 0.068 * u + 0.117 * u * u)
                for u in np.linspace(0, 1, 33)
            ],
            0.012,
        )
    tilt(-18, -25, 66)


def plane():
    # Two cheeks leave a real mouth for the blade and wedge.
    for k in S:
        box("Beech", 0, 0, k * 0.194, 1.576, 0.316, 0.059, 0.018)
        box("Walnut", 0, -0.122, k * 0.225, 1.516, 0.014, 0.005, 0.002)
        for x in (-0.657, 0.126, 0.677):
            pin(x, 0.024, k * 0.226, 0.021)
    for x, w in ((-0.445, 0.686), (0.438, 0.698)):
        box("Beech", x, -0.013, 0, w, 0.286, 0.346, 0.011)
        box("Walnut", x, -0.165, 0, w, 0.024, 0.443, 0.004)
    box("Forged", 0.042, 0.136, 0, 0.065, 0.719, 0.31, 0.006).rotation_euler.z = -0.538
    box("Edge", -0.124, -0.163, 0, 0.043, 0.055, 0.317, 0.003).rotation_euler.z = -0.538
    box("Walnut", -0.027, 0.182, 0, 0.086, 0.518, 0.285, 0.01).rotation_euler.z = -0.48
    cyl("Brass", -0.17, 0.138, 0, 0.032, 0.494).rotation_euler.x = pi / 2
    for k in S:
        pin(-0.17, 0.138, k * 0.248, 0.028, "Forged")
    turn(
        "Block",
        (-0.59, 0.135, 0),
        [
            (0.126, 0),
            (0.127, 0.033),
            (0.091, 0.059),
            (0.081, 0.124),
            (0.092, 0.162),
            (0.119, 0.216),
            (0.127, 0.271),
            (0.108, 0.32),
            (0.072, 0.335),
        ],
    )
    ring("Brass", -0.59, 0.18, 0, 0.109, 0.009, "y")
    # Swept rear tote with continuous tang from the heel to the thumb rest.
    a = np.linspace(0, tau, 56, endpoint=False)
    t = np.linspace(0, 1, 81)
    path = np.column_stack((0.488 + 0.134 * t - 0.066 * np.sin(2 * pi * t), 0.116 + 0.445 * t - 0.062 * t**6))
    tangent = np.gradient(path, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    w = (0.065 + 0.091 * (1 - t) ** 7 + 0.047 * t**6)[:, None]
    x = path[:, 0, None] + tangent[:, 1, None] * w * np.cos(a)
    y = path[:, 1, None] - tangent[:, 0, None] * w * np.cos(a)
    sweep("Rear tote", "Block", np.stack((x, y, -np.sin(a) * w * 1.11), axis=2))
    box("Walnut", 0.515, 0.145, 0, 0.388, 0.062, 0.241, 0.029)
    for x in (0.361, 0.661):
        cyl("Brass", x, 0.181, 0, 0.023, 0.018)
    root = group("Smoothing plane", (19, -11, 32), (0, -0.139, 0.186))
    attach(root, -0.21, [((x, 0), 0.052) for x in (-0.52, 0.51)])
    mount(level=-0.21)


def clamp():
    for k in S:
        y = 0.417 * k
        section(
            "Beech jaw",
            "Block" if k < 0 else "Walnut",
            [
                (-0.771, 0.054, 0.133),
                (-0.737, 0.061, 0.15),
                (-0.41, 0.119, 0.173),
                (0.611, 0.119, 0.173),
                (0.721, 0.091, 0.171),
                (0.738, 0.083, 0.156),
            ],
            y,
            0,
        )
        box("Leather", -0.583, y - k * 0.091, 0, 0.286, 0.026, 0.292, 0.006).rotation_euler.z = -k * 0.125
        for x in (-0.292, 0.443):
            for side in S:
                cyl("Brass", x, y + side * 0.116, 0, 0.094, 0.013)
                ring("Forged", x, y + side * 0.124, 0, 0.067, 0.008, "y")
            pin(x, y, 0.172, 0.025)
        for z in S:
            wire("Beech", [(-0.381, y + 0.061 * k, 0.172 * z), (0.582, y + 0.061 * k, 0.172 * z)], 0.004)
        x = 0.073 + 0.367 * k
        cyl("Forged", x, 0, 0, 0.045, 1.29)
        a = np.linspace(0, tau * 23, 710)
        wire("Edge", [(x + 0.048 * cos(t), -0.606 + t * 0.052 / tau, 0.048 * sin(t)) for t in a], 0.009)
        turn(
            "Block",
            (x, k * 0.745, 0),
            [
                (0.058, -0.205),
                (0.066, -0.174),
                (0.064, -0.137),
                (0.09, -0.089),
                (0.088, 0.105),
                (0.079, 0.147),
                (0.057, 0.167),
            ],
            32,
        ).rotation_euler.z = (
            pi if k < 0 else 0
        )
        for t in (0.592, 0.621, 0.858):
            ring("Brass", x, t * k, 0, 0.071 if t < 0.8 else 0.086, 0.006, "y")
    root = group("Double screw clamp", (12, -10, -14), (0.003, -0.033, 0.188))
    attach(root, -0.245, [((x, y), 0.042) for x in (-0.48, 0.185) for y in (-0.417, 0.417)])
    mount(level=-0.245)


def comb():
    section(
        "Spine and grip",
        "Walnut",
        [
            (-1.021, 0.068, 0.034),
            (-1.007, 0.106, 0.048),
            (-0.939, 0.129, 0.071),
            (-0.812, 0.136, 0.082),
            (-0.042, 0.123, 0.076),
            (0.132, 0.107, 0.068),
            (0.302, 0.082, 0.066),
            (0.395, 0.075, 0.064),
            (0.626, 0.108, 0.078),
            (0.859, 0.134, 0.081),
            (0.961, 0.103, 0.068),
            (0.993, 0.049, 0.042),
        ],
        0.203,
        0,
        0.76,
    )
    for j in range(6):
        x = -0.928 + 0.194 * j
        turn(
            "Walnut",
            (x, 0, 0),
            [
                (0.022, -0.287),
                (0.044, -0.259),
                (0.049, -0.149),
                (0.056, 0.044),
                (0.073, 0.088),
                (0.09, 0.129),
                (0.086, 0.189),
            ],
            48,
        ).scale.z = 0.741
    for side in S:
        for y in (0.165, 0.246):
            wire(
                "Brass",
                [
                    (-0.926, y, 0.067 * side),
                    (-0.795, y, 0.08 * side),
                    (-0.086, y, 0.075 * side),
                    (0.056, y, 0.071 * side),
                ],
                0.0065,
            )
        for j in range(9):
            x = -0.848 + j * 0.106
            wire(
                "Brass",
                [
                    (x + v * 0.047, 0.206 + w * 0.033, side * (0.081 - 0.006 * j / 8))
                    for v, w in ((-1, 0), (0, 1), (1, 0), (0, -1))
                ],
                0.005,
                True,
            )
        ring("Brass", 0.803, 0.207, side * 0.08, 0.071, 0.008)
        ball("Bronze", 0.803, 0.207, side * 0.077, 0.054, 0.054, 0.017, n=32)
    for x in (0.303, 0.334):
        ring("Brass", x, 0.203, 0, 0.081, 0.005, axis="x", ratio=0.81)
    tilt(9, -11, -22)


def sweep(name, material, points):
    """Connect rings along an arbitrary centreline and close the end caps."""
    rows, n, _ = points.shape
    q = np.arange((rows - 1) * n)
    nxt = q - q % n + (q + 1) % n
    faces = np.stack((q, nxt, nxt + n, q + n), axis=1).tolist()
    faces.extend([list(reversed(range(n))), list(range(len(q), len(q) + n))])
    return geometry(name, material, points.reshape(-1, 3).tolist(), faces, smooth=True)


def anvil():
    # Hewn end-grain block with bark on the perimeter.
    a = np.arange(192) * tau / 192
    t = np.linspace(0, 1, 39)[:, None]
    r = (
        0.651
        - 0.094 * t
        + 0.021 * np.sin(7 * a + 2 * t)
        + 0.024 * np.sin(17 * a + 0.6 * np.cos(t * 4))
        + 0.013 * np.sin(36 * a + 3 * t)
    )
    # Seat the two hoops against shaved timber so the bark cannot break through them.
    base = 0.651 - 0.094 * t
    distance = np.minimum(np.abs(t - 0.149), np.abs(t - 0.856))
    r = base + (r - base) * np.clip((distance - 0.053) / 0.10, 0, 1)
    y = -0.856 + 0.832 * t + np.zeros_like(a)
    sweep("Chopping block", "Block", np.stack((r * np.cos(a), y, -r * np.sin(a)), axis=2))
    cyl("Endgrain", 0, -0.023, 0, 0.531, 0.014, 128)
    for j in range(10):
        radius = 0.101 + 0.043 * j + 0.009 * np.sin(3 * a) + 0.006 * np.cos(7 * a - j)
        wire(
            "Block",
            np.column_stack((radius * np.cos(a) + 0.014, np.full_like(a, -0.015), radius * np.sin(a))),
            0.0025,
            True,
        )
    for y, r in ((-0.732, 0.638), (-0.144, 0.572)):
        turn(
            "Forged",
            (0, y, 0),
            [
                (r - 0.049, -0.041),
                (r + 0.017, -0.041),
                (r + 0.022, -0.036),
                (r + 0.022, 0.037),
                (r + 0.016, 0.042),
                (r - 0.049, 0.042),
            ],
            128,
            closed=True,
        )
        for a in np.arange(13) * tau / 13:
            ball("Iron", (r + 0.022) * cos(a), y, (r + 0.022) * sin(a), 0.02, n=14)
    # Waist and feet share an uninterrupted hourglass section.
    section(
        "Foot",
        "Forged",
        [
            (-0.476, 0.044, 0.27),
            (-0.452, 0.074, 0.277),
            (-0.318, 0.086, 0.257),
            (-0.197, 0.089, 0.222),
            (0.19, 0.089, 0.222),
            (0.337, 0.086, 0.246),
            (0.428, 0.067, 0.274),
            (0.455, 0.036, 0.27),
        ],
        0.07,
        0,
    )
    a = np.arange(72) * tau / 72
    ribs = []
    for y, x, z in (
        (0.045, 0.443, 0.267),
        (0.127, 0.391, 0.228),
        (0.152, 0.326, 0.211),
        (0.22, 0.231, 0.179),
        (0.299, 0.229, 0.169),
        (0.369, 0.302, 0.201),
        (0.423, 0.448, 0.245),
        (0.469, 0.557, 0.257),
    ):
        ribs.append(
            np.column_stack(
                (
                    x * np.sign(np.cos(a)) * np.abs(np.cos(a)) ** 0.34,
                    np.full_like(a, y),
                    -z * np.sign(np.sin(a)) * np.abs(np.sin(a)) ** 0.34,
                )
            )
        )
    sweep("Waist", "Forged", np.stack(ribs))
    section(
        "Horn",
        "Edge",
        [
            (-1.028, 0.017, 0.016, 0.065),
            (-1.002, 0.029, 0.028, 0.064),
            (-0.94, 0.045, 0.047, 0.052),
            (-0.833, 0.079, 0.088, 0.029),
            (-0.668, 0.117, 0.154, 0.008),
            (-0.513, 0.133, 0.193),
            (-0.412, 0.123, 0.204),
        ],
        0.514,
        0,
        0.89,
    )
    section(
        "Shoulder",
        "Forged",
        [
            (-0.509, 0.09, 0.215),
            (-0.487, 0.115, 0.245),
            (-0.37, 0.121, 0.254),
            (0.28, 0.132, 0.254),
            (0.407, 0.104, 0.254, 0.032),
            (0.42, 0.077, 0.254, 0.055),
        ],
        0.538,
        0,
        0.26,
    )
    # Through hole at the heel, built as a ring of four rectangular walls.
    for y, depth, m in ((0.603, 0.162, "Forged"), (0.703, 0.047, "Edge")):
        outer = [(-0.429, -0.256), (0.688, -0.256), (0.688, 0.256), (-0.429, 0.256)]
        hole = [(0.445, -0.067), (0.574, -0.067), (0.574, 0.067), (0.445, 0.067)]
        pts = [(x, y + h * depth / 2, z) for h in S for loop in (outer, hole) for x, z in loop]
        faces = []
        for i in range(4):
            j = (i + 1) % 4
            faces.extend(
                [
                    (i, j, 4 + j, 4 + i),
                    (i + 8, i + 12, j + 12, j + 8),
                    (i, i + 8, j + 8, j),
                    (i + 4, j + 4, j + 12, i + 12),
                ]
            )
        geometry("Hardy hole", m, pts, faces, 0.007)
    for k in S:
        for x in (-0.36, 0.357):
            box("Iron", x, 0.064, 0.276 * k, 0.082, 0.151, 0.066, 0.012)
            box("Iron", x, 0.147, 0.24 * k, 0.081, 0.037, 0.139, 0.009)
            cyl("Edge", x, 0.173, 0.211 * k, 0.026, 0.029, 6)
    maker(0, 0.259, 0.175, 0.075)
    tilt(24, -31, -12.9)


def grindstone():
    y = 0.292
    # Circular stone on an iron spindle with recessed cheeks and exposed abrasive rim.
    wheel = turn(
        "Grit",
        (0, y, 0),
        [
            (0.093, -0.172),
            (0.169, -0.172),
            (0.215, -0.149),
            (0.494, -0.149),
            (0.553, -0.187),
            (0.607, -0.187),
            (0.636, -0.168),
            (0.641, -0.143),
            (0.641, 0.143),
            (0.636, 0.168),
            (0.607, 0.187),
            (0.553, 0.187),
            (0.494, 0.149),
            (0.215, 0.149),
            (0.169, 0.172),
            (0.093, 0.172),
        ],
        180,
        closed=True,
    )
    wheel.rotation_euler.x = pi / 2
    cyl("Forged", 0, y, 0, 0.088, 1.266, 64).rotation_euler.x = pi / 2
    for k in S:
        for j in range(8):
            ring("Endgrain", 0, y, k * 0.149, 0.257 + 0.031 * j, 0.0014)
        for z, r, m, h in (
            (0.188, 0.173, "Forged", 0.052),
            (0.23, 0.12, "Brass", 0.05),
            (0.391, 0.11, "Iron", 0.078),
            (0.451, 0.092, "Edge", 0.043),
        ):
            cyl(m, 0, y, k * z, r, h, 72).rotation_euler.x = pi / 2
        for t in np.arange(6) * tau / 6:
            cyl("Edge", 0.137 * cos(t), y + 0.137 * sin(t), 0.217 * k, 0.015, 0.021, 6).rotation_euler.x = pi / 2
        z = 0.336 * k
        for side in S:
            rod("Block", (0.585 * side, -0.932, z), (0.046 * side, 0.289, z), 0.128, 0.131)
            rod("Forged", (0.568 * side, -0.915, z), (0.539 * side, -0.841, z), 0.139, 0.145)
            if k > 0:
                rod("Block", (0.503 * side, -0.733, -0.342), (0.503 * side, -0.733, 0.342), 0.095, 0.09)
        box("Beech", 0, 0.263, z, 0.435, 0.165, 0.158, 0.025)
        box("Walnut", 0, 0.371, z, 0.361, 0.064, 0.159, 0.013)
        for x in S:
            pin(0.155 * x, 0.272, z + 0.08, 0.026, "Iron")
        box("Walnut", 0, -0.565, z, 0.871, 0.113, 0.105, 0.008)
        for x in S:
            pin(x * 0.408, -0.565, z + 0.067, 0.022)
    box("Block", 0, -0.583, 0, 0.897, 0.078, 0.52, 0.008)
    for k in S:
        box("Block", k * 0.439, -0.484, 0, 0.048, 0.202, 0.517, 0.008)
        box("Block", 0, -0.484, k * 0.237, 0.872, 0.201, 0.042, 0.009)
    box("Lake", 0, -0.432, 0, 0.827, 0.022, 0.426, 0.005)
    # Offset crank and independently turned palm grip.
    rod("Forged", (0, y, 0.584), (0.32, y - 0.259, 0.584), 0.075, 0.063)
    for x, v in ((0, y), (0.32, y - 0.259)):
        cyl("Brass", x, v, 0.586, 0.068, 0.089, 36).rotation_euler.x = pi / 2
        pin(x, v, 0.644, 0.039, "Edge")
    turn(
        "Block",
        (0.32, y - 0.259, 0.625),
        [(0.028, 0), (0.059, 0.041), (0.041, 0.101), (0.068, 0.23), (0.06, 0.294), (0.029, 0.317)],
    ).rotation_euler.x = (
        pi / 2
    )
    ring("Brass", 0.32, y - 0.259, 0.68, 0.054, 0.008)
    tilt(14, 39, 0)


def build(i):
    finishes()
    if i == 117:
        anvil()
    elif i == 353:
        grindstone()
    elif i == 137:
        plane()
    elif i == 139:
        clamp()
    elif i == 349:
        comb()
    elif i == 40:
        hoe()
    elif i == 519:
        bone()
    elif i in (118, 135, 156):
        hammer(i)
    else:
        raise ValueError(i)
