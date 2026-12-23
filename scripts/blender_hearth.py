"""Inventory hearths and stills. All dimensions are in the Y-up miniature frame."""

import itertools
from math import cos, pi, sin, tau
from random import Random

import bpy
import numpy as np
from blender_solid import S, ball, box, cyl, geometry, ring, turn, wire
from blender_sprites import surface
from blender_workshop import tilt
from mathutils import Vector


def finishes():
    for name, dark, light, metal, rough, scale, grain in [
        ("Basalt", (0.034, 0.029, 0.023), (0.207, 0.192, 0.177), 0.04, 0.88, 12, (1, 1.6, 1)),
        ("Cinder", (0.004, 0.002, 0.001), (0.065, 0.045, 0.036), 0.15, 0.89, 26, (1, 1, 1)),
        ("Sandstone", (0.134, 0.087, 0.046), (0.46, 0.368, 0.236), 0.04, 0.82, 14, (1, 2.8, 1)),
        ("Bark", (0.014, 0.005, 0.002), (0.185, 0.065, 0.017), 0.03, 0.79, 43, (1, 0.09, 1)),
        ("Wrought iron", (0.027, 0.021, 0.018), (0.113, 0.106, 0.106), 0.76, 0.38, 24, (1, 2, 1)),
        ("Tin", (0.176, 0.185, 0.19), (0.49, 0.489, 0.48), 0.7, 0.27, 53, (1, 1, 1)),
        ("Copper", (0.207, 0.04, 0.009), (0.69, 0.24, 0.069), 0.79, 0.31, 12, (1, 2, 1)),
        ("Brass", (0.295, 0.12, 0.03), (0.78, 0.432, 0.121), 0.8, 0.25, 39, (1, 1, 1)),
    ]:
        m = surface(name, dark, light, metal, rough, scale, grain)
        nodes = m.node_tree.nodes
        nodes["Bump"].inputs["Distance"].default_value = 0.00075 if metal > 0.5 else 0.007
        variation = nodes.new("ShaderNodeMapRange")
        variation.location = (-420, -370)
        variation.inputs["To Min"].default_value = rough - 0.16
        variation.inputs["To Max"].default_value = rough + 0.13
        m.node_tree.links.new(nodes["Noise Texture"].outputs["Fac"], variation.inputs[0])
        m.node_tree.links.new(variation.outputs[0], nodes["Principled BSDF"].inputs["Roughness"])
    for name, heat in [("Ember", 1.6), ("Glow", 4.5)]:
        m = surface(name, (0.019, 0.001, 0.0), (0.33, 0.021, 0.002), 0.04, 0.73, 23)
        shader = m.node_tree.nodes["Principled BSDF"]
        shader.inputs["Emission Strength"].default_value = heat
        ramp = m.node_tree.nodes["Color Ramp"].color_ramp
        ramp.elements[0].position = 0.41
        ramp.elements[1].position = 0.59
        ramp.elements.new(0.665).color = (1, 0.236, 0.01, 1)
        m.node_tree.links.new(m.node_tree.nodes["Color Ramp"].outputs[0], shader.inputs["Emission Color"])
    scene = bpy.context.scene
    scene.eevee.taa_render_samples = 3
    scene.world.color = (0.32, 0.31, 0.31)
    # The studio key casts shadows. The bounce lights also illuminate the reverse.
    for ob in scene.objects:
        if ob.type == "LIGHT" and ob.location.y < 2:
            ob.data.use_shadow = False
    bpy.ops.object.light_add(type="AREA", location=(1.7, 2.7, -3.3))
    rim = bpy.context.object
    rim.name = "Cool skylight"
    rim.rotation_euler = (-rim.location).to_track_quat("-Z", "Y").to_euler()
    rim.data.energy = 126
    rim.data.size = 3.2
    rim.data.color = (0.77, 0.855, 1.0)
    rim.data.use_shadow = False


def pose(rx, ry, rz=0):
    tilt(rx, ry, rz)
    for ob in bpy.context.scene.objects:
        if ob.type == "LIGHT" and ob.data.type == "POINT":
            ob.parent = bpy.context.object


def glow(x, y, z, power, radius):
    light = bpy.data.lights.new("Firelight", "POINT")
    light.use_shadow = False
    light.energy = power
    light.color = (1, 0.15, 0.019)
    light.shadow_soft_size = radius
    ob = bpy.data.objects.new("Firelight", light)
    bpy.context.collection.objects.link(ob)
    ob.location = (x, y, z)


def bar(m, a, b, r):
    a, b = Vector(a), Vector(b)
    ob = cyl(m, *((a + b) * 0.5), r, (b - a).length, 32)
    ob.rotation_euler = (b - a).to_track_quat("Y", "Z").to_euler()
    return ob


def sweep(name, m, x, y, z, points):
    # Join successive horizontal contours and close both ends.
    rows, n, _ = points.shape
    idx = np.arange((rows - 1) * n)
    nxt = idx - idx % n + (idx + 1) % n
    faces = np.stack((idx, nxt, nxt + n, idx + n), axis=1).tolist()
    faces += [list(range(n))[::-1], list(range((rows - 1) * n, rows * n))]
    ob = geometry(name, m, points.reshape(-1, 3).tolist(), faces, smooth=True)
    ob.location = (x, y, z)
    return ob


def flame_material(exposed):
    m = bpy.data.materials.new("Flame")
    m.surface_render_method = "BLENDED"
    m.use_transparency_overlap = False
    tree = m.node_tree
    tree.nodes.clear()

    def node(kind, x, y):
        ob = tree.nodes.new("ShaderNode" + kind)
        ob.location = (x, y)
        return ob

    link = tree.links.new
    coord = node("TexCoord", -1100, 0)
    split = node("SeparateXYZ", -840, 250)
    link(coord.outputs["Generated"], split.inputs[0])
    noise = node("TexNoise", -840, -30)
    link(coord.outputs["Generated"], noise.inputs["Vector"])
    noise.inputs["Scale"].default_value = 3.7
    noise.inputs["Detail"].default_value = 4
    blend = node("Math", -590, 100)
    blend.operation = "MULTIPLY_ADD"
    link(noise.outputs[0], blend.inputs[0])
    blend.inputs[1].default_value = 0.53
    link(split.outputs["Y"], blend.inputs[2])
    ramp = node("ValToRGB", -372, 100)
    link(blend.outputs[0], ramp.inputs[0])
    colors = ramp.color_ramp.elements
    colors[0].color = (1, 0.71, 0.145, 1)
    colors[0].position = 0.285
    colors[1].color = (0.36, 0.013, 0.001, 0.71 if exposed else 0.38)
    colors.new(0.58).color = (1, 0.48, 0.024, 0.97)
    colors.new(0.79).color = (1, 0.127, 0.002, 0.7 if exposed else 0.55)
    emission = node("Emission", 0, 0)
    link(ramp.outputs[0], emission.inputs[0])
    emission.inputs[1].default_value = 1.08
    mix = node("MixShader", 230, 100)
    link(ramp.outputs[1], mix.inputs[0])
    link(node("BsdfTransparent", 0, 160).outputs[0], mix.inputs[1])
    link(emission.outputs[0], mix.inputs[2])
    link(mix.outputs[0], node("OutputMaterial", 460, 100).inputs[0])


def fire(x, y, z, s, seed, height=1, logs=True):
    rng = Random(seed)
    turn(
        "Ember",
        (x, y, z),
        [(s * r, s * h) for r, h in ((0.54, -0.014), (0.54, 0.033), (0.475, 0.082), (0.25, 0.113), (0.003, 0.121))],
    )
    for j in range(88):
        a = j * 2.4
        offset_r = 0.49 * s * (j / 88) ** 0.52
        size = s * rng.uniform(0.039, 0.11)
        coal = ball(
            rng.choice(["Cinder", "Ember", "Glow", "Ember"]),
            x + offset_r * cos(a),
            y + 0.047 * s + rng.uniform(0, 0.07) * s,
            z + offset_r * sin(a),
            size,
            size * 0.82,
            size * 0.78,
            n=16,
        )
        if seed in (4, 86, 119, 620):
            coal.name = "Cracked charcoal"
            for vert in coal.data.vertices:
                u, v, w = vert.co
                vert.co *= 0.87 + 0.11 * sin(5 * u + j) * cos(4 * w - v) + 0.051 * sin(8 * v + j)
            for poly in coal.data.polygons:
                poly.use_smooth = False
        coal.rotation_euler = (j, j * 0.5, j * 0.34)
    if logs:
        for j in range(6 if seed == 620 else 7):
            a = j * tau / 7
            p = Vector((x + 0.57 * s * cos(a), y + 0.087 * s, z + 0.57 * s * sin(a)))
            q = Vector(
                (
                    x + 0.125 * s * cos(a + 0.76),
                    y + s * height * (0.44 + 0.089 * sin(j * 5)),
                    z + 0.125 * s * sin(a + 0.76),
                )
            )
            if seed == 620:
                # The campsite icon has crossed timbers, unlike the open log fire.
                level, side = divmod(j, 2)
                spacing = (side - 0.5) * (0.588 - 0.105 * level)
                ends = []
                for f in (-0.538, 0.538):
                    u, v = (f, spacing) if level % 2 == 0 else (spacing, f)
                    ends.append(
                        Vector((x + u * s, y + s * (0.109 + 0.147 * level + 0.024 * sin(f * 5 + j)), z + v * s))
                    )
                p, q = ends
                r = 0.081 * s
            else:
                r = s * rng.uniform(0.079, 0.123)
            log = bar("Bark", p, q, r)
            log.name = "Split billet"
            direction = (q - p).normalized()
            for end, sign in ((p, -1), (q, 1)):
                face = end + sign * 0.002 * s * direction
                bar("End", face, face + sign * 0.003 * s * direction, r * 0.88)
                for t in (0.31, 0.53, 0.74):
                    ring("Bark", *(face + sign * 0.0031 * s * direction), r * t, 0.0019 * s, "y").rotation_euler = (
                        log.rotation_euler
                    )
            for k in range(14):
                theta = tau * k / 14
                offset = log.rotation_euler.to_matrix() @ Vector((cos(theta), 0, sin(theta)))
                wire(
                    "Cinder" if k % 4 else "Ember",
                    [p.lerp(q, t) + offset * r * (0.98 + 0.033 * sin(18 * t + j)) for t in np.linspace(0.09, 0.97, 19)],
                    s * rng.uniform(0.003, 0.008),
                )
    if height > 0:
        flame_material(seed in (4, 620))
        a, t = np.meshgrid(np.arange(22) * tau / 22, np.linspace(0, 1, 42))
        for j in range(18):
            theta = j * 2.4
            radius = 0.36 * np.sqrt(j / 18)
            h = height * (1.3 - radius * 1.89) * rng.uniform(0.81, 1.33)
            if seed == 620:
                h += 0.27
            thick = (0.118 + 0.065 * np.sin(t * pi * 1.83)) * (1 - t) ** 0.9 * (
                1 + 0.18 * np.sin(3 * a + 12 * t + j)
            ) + 0.001
            if seed in (4, 620):
                thick += 0.005
            sway = 0.081 * np.sin(8 * t + theta) * t + 0.035 * np.sin(17 * t + j) * t + 0.042 * t
            dx = radius * cos(theta) * (1 - 0.51 * t) + thick * np.cos(a + 3 * t) + sway
            dz = radius * sin(theta) * (1 - 0.51 * t) - thick * 0.79 * np.sin(a + 3 * t) + 0.044 * np.sin(13 * t + j)
            sweep("Flame", "Flame", x, y + 0.08 * s, z, s * np.stack((dx, t * h, dz), axis=2))
        if seed in (4, 620):
            for k in range(28):
                a = rng.uniform(0, tau)
                r = rng.uniform(0.165, 0.39) * s
                v = rng.uniform(0.45, 0.904) * s
                ball(
                    "Glow", x + r * cos(a), y + v, z + r * sin(a), 0.003, 0.009 * rng.uniform(0.66, 1.6), 0.003, n=10
                ).rotation_euler.z = 0.39 * sin(a)
    glow(x, y + 0.25 * s, z, 33 * s * s, 0.16 * s)


def camp(i):
    from blender_goods import rock

    finishes()
    # Outdoors the embers are large enough to resolve individual charred patches.
    for name in ("Ember", "Glow"):
        nodes = bpy.data.materials[name].node_tree.nodes
        nodes["Noise Texture"].inputs["Scale"].default_value = 2.6
        nodes["Noise Texture"].inputs["Distortion"].default_value = 0.48
        elements = nodes["Color Ramp"].color_ramp.elements
        elements[0].position = 0.48 if name == "Ember" else 0.413
        elements[0].color = (0.004, 0.002, 0.001, 1)
        elements[1].position = 0.562
        elements[1].color = (0.47, 0.016, 0.0005, 1)
        nodes["Bump"].inputs["Distance"].default_value = 0.041
    if i == 119:
        return forge()
    rng = Random(i)
    pot = i == 86
    turn("Cinder", (0, 0, 0), [(0.79, -0.073), (0.922, -0.034), (0.87, 0.01), (0.657, 0.048)], 96)
    for j in range(14):
        a = j * tau / 14
        rock(
            rng.choice(["Basalt", "Granite", "Basalt"]),
            0.82 * cos(a),
            0.079,
            0.82 * sin(a),
            rng.uniform(0.166, 0.21),
            rng,
        )
    fire(0, 0.036, 0, 1.11, i, 0.36 if pot else 0.97 if i == 4 else 0.76)
    if pot:
        for j in range(3):
            a = j * tau / 3 + 0.53
            bar(
                "Wrought iron", (1.02 * cos(a), -0.038, 1.02 * sin(a)), (-0.072 * cos(a), 1.991, -0.072 * sin(a)), 0.031
            )
        for j in range(5):
            ring("Copper", 0, 1.842 + 0.023 * j, 0, 0.076, 0.013, "y")
        for j in range(5):
            ring("Wrought iron", 0, 1.825 - 0.079 * j, 0, 0.033, 0.009, "x" if j % 2 else "z", 1.84)
        turn(
            "Wrought iron",
            (0, 0.533, 0),
            [
                (0.18, 0),
                (0.293, 0.039),
                (0.356, 0.144),
                (0.368, 0.308),
                (0.341, 0.412),
                (0.363, 0.45),
                (0.311, 0.45),
                (0.297, 0.37),
                (0.177, 0.071),
            ],
            96,
        )
        for y, r in ((0.722, 0.362), (0.959, 0.347), (0.986, 0.365)):
            ring("Copper", 0, y, 0, r, 0.014, "y")
        cyl("Earth", 0, 0.915, 0, 0.311, 0.02)
        for k in S:
            ball("Brass", 0.357 * k, 0.87, 0, 0.045)
        wire("Tin", [(0.353 * cos(a), 0.867 + 0.657 * sin(a), 0) for a in np.linspace(0, pi, 68)], 0.016)
    pose(17 if pot else 25 if i == 4 else 20, -12 if i != 620 else 24)


def forge():
    for j in range(5):
        for k in range(16):
            a = (k + 0.5 * (j % 2)) * tau / 16
            box(
                "Sandstone" if (k + j) % 4 else "Granite",
                0.848 * cos(a),
                0.066 + j * 0.134,
                0.848 * sin(a),
                0.323,
                0.132,
                0.208,
                0.012,
            ).rotation_euler.y = (
                pi / 2 - a
            )
    cyl("Cinder", 0, 0.33, 0, 0.81, 0.659)
    ring("Wrought iron", 0, 0.675, 0, 0.855, 0.048, "y")
    fire(0, 0.622, 0, 1.51, 119, 0, False)
    for k in S:
        box("Wrought iron", k * 0.694, 0.987, -0.475, 0.112, 0.871, 0.121)
    turn(
        "Tin",
        (0, 0, 0),
        [
            (1.023, 1.122),
            (1.023, 1.424),
            (0.263, 1.87),
            (0.251, 2.028),
            (0.204, 2.028),
            (0.213, 1.82),
            (0.965, 1.386),
            (0.965, 1.122),
        ],
        10,
        False,
        True,
    )
    for j in range(10):
        a = j * tau / 10
        wire(
            "Wrought iron",
            [(r * cos(a), y, r * sin(a)) for r, y in [(1.024, 1.122), (1.024, 1.424), (0.263, 1.87), (0.251, 2.028)]],
            0.014,
        )
        for y in (1.16, 1.382):
            for k in range(5):
                b = a + tau / 10
                f = 0.1 + 0.2 * k
                ball(
                    "Brass",
                    1.03 * ((1 - f) * cos(a) + f * cos(b)),
                    y,
                    1.03 * ((1 - f) * sin(a) + f * sin(b)),
                    0.017,
                    n=16,
                )
    for y, r in [(1.13, 1.036), (1.423, 1.037), (2.012, 0.268)]:
        turn(
            "Wrought iron",
            (0, y, 0),
            [(r - 0.024, -0.023), (r, -0.023), (r, 0.023), (r - 0.024, 0.023)],
            10,
            False,
            True,
        )
    pose(9, -19)


def blocks(x, y, z, width, height, depth, rows, cols, seed):
    """Running bond with alternate half blocks at the two returns."""
    rng = Random(seed)
    h = height / rows
    box("Cinder", x, y + height / 2, z, width - 0.022, height - 0.02, depth - 0.04, 0.005, "Mortar")
    for j in range(rows):
        edges = [0, *[min(width, (k + 0.5 * (j % 2)) * width / cols) for k in range(1 - j % 2, cols)], width]
        for a, b in itertools.pairwise(edges):
            m = rng.choice(["Basalt", "Basalt", "Granite", "Basalt"])
            box(
                m,
                x + 0.5 * (a + b - width),
                y + h * (j + 0.5),
                z,
                b - a - 0.004,
                h - 0.004,
                depth + rng.uniform(-0.009, 0.009),
                0.012,
                "Firebrick",
            )


def archway(y, z, r, thickness, depth, count):
    for j in range(count):
        a = np.linspace(pi * (j + 0.012) / count, pi * (j + 0.988) / count, 9)
        high = r + thickness + (0.043 if j == count // 2 else 0.004 * cos(j))
        pts = [
            (radius * cos(t), y + radius * sin(t), z + offset)
            for offset in (0, depth)
            for t in a
            for radius in (r, high)
        ]
        n = 2 * len(a)
        faces = [(0, 1, n + 1, n), (n - 1, n - 2, 2 * n - 2, 2 * n - 1)]
        for k in range(0, n - 2, 2):
            faces.extend(
                [
                    (k, k + 2, k + 3, k + 1),
                    (n + k, n + k + 1, n + k + 3, n + k + 2),
                    (k, n + k, n + k + 2, k + 2),
                    (k + 1, k + 3, n + k + 3, n + k + 1),
                ]
            )
        geometry("Arch stone", "Sandstone" if j == count // 2 else "Granite", pts, faces, 0.008)


def casing(w, h, d):
    for k in S:
        blocks(k * (w / 2 - 0.101), 0, 0, 0.202, h, d, 9, 1, 5 + k)
    blocks(0, 0, 0.09 - d / 2, w - 0.4, h, 0.18, 9, 4, 8)
    box("Cinder", 0, h / 2, 0.189 - d / 2, w - 0.398, h, 0.017)
    box("Basalt", 0, 0.08, 0, w + 0.046, 0.16, d + 0.039, 0.023)
    for k in S:
        box("Wrought iron", k * (w / 2 - 0.045), h / 2, -d / 2, 0.097, h, 0.056)
        for j in range(8):
            ball("Tin", k * (w / 2 - 0.045), h * (j + 0.5) / 8, -d / 2 - 0.026, 0.018, n=16)


def heater(w=1.24):
    casing(w, 1.78, 1.08)
    blocks(0, 0, 0.452, w - 0.392, 0.493, 0.197, 3, 3, 49)
    r = w * 0.5 - 0.202
    archway(1.046, 0.354, r, 0.165, 0.21, 13)
    for k in S:
        for j in range(4):
            box("Granite", k * (r + 0.085), 0.489 + 0.14 * (j + 0.5), 0.463, 0.165, 0.135, 0.19, 0.009)
    for k in range(14):
        x = (k - 6.5) * r / 7
        bottom = 1.046 + (r + 0.129) * sin(np.arccos(x / (r + 0.129)))
        box("Basalt", x, (1.78 + bottom) * 0.5, 0.409, 2 * r / 14, 1.78 - bottom, 0.21, 0.004)
    for level in (0.042, 0.455, 1.681, 1.779):
        box("Wrought iron", 0, level, 0, w + 0.06, 0.068, 1.139, 0.01)
        for x in np.linspace(-w * 0.41, w * 0.41, 8):
            ball("Tin", x, level, 0.571, 0.014, n=14)
    box("Basalt", 0, 0.494, 0.107, w - 0.4, 0.067, 0.944)
    box("Wrought iron", 0, 0.242, 0.56, 0.648, 0.271, 0.063, 0.017)
    box("Oxide", 0, 0.24, 0.594, 0.563, 0.199, 0.033)
    for j in range(-4, 5):
        box("Wrought iron", j * 0.059, 0.238, 0.622, 0.032, 0.178, 0.044, 0.007)
    fire(0, 0.556, 0.11, 0.60, 217, 0.54)
    for k in S:
        ring("Brass", k * 0.351, 0.241, 0.627, 0.044, 0.011)
        ball("Wrought iron", k * 0.351, 0.285, 0.599, 0.029)


def scroll_plate():
    box("Wrought iron", 0, 0.64, 0.673, 1.512, 1.152, 0.081, 0.045)
    for k in S:
        box("Brass", k * 0.696, 0.638, 0.73, 0.072, 1.068, 0.068, 0.019)
        box("Brass", 0, 0.638 + 0.503 * k, 0.729, 1.446, 0.082, 0.066, 0.017)
        box("Copper", k * 0.604, 0.638, 0.735, 0.11, 0.926, 0.057, 0.009)
        for j in range(9):
            y = 0.205 + 0.109 * j
            ball("Highlight", k * 0.692, y, 0.765, 0.014, n=16)
        for j in S:
            # Chased corner volutes and petal tips on all four sides.
            t = np.linspace(0, tau * 1.48, 89)
            radius = 0.133 - 0.011 * t
            wire(
                "Brass",
                [(k * (0.554 + r * cos(a)), 0.638 + j * (0.368 + r * sin(a)), 0.786) for a, r in zip(t, radius)],
                0.019,
            )
            for q in range(7):
                a = 0.82 * q
                ball(
                    "Gold",
                    k * (0.557 + 0.057 * cos(a)),
                    0.638 + j * (0.37 + 0.057 * sin(a)),
                    0.795,
                    0.03,
                    0.015,
                    0.014,
                    n=18,
                ).rotation_euler.z = (
                    k * j * a
                )
            ball("Highlight", k * 0.557, 0.638 + j * 0.37, 0.809, 0.035, n=20)
        for j in range(4):
            t = np.linspace(0, pi, 24)
            wire(
                "Brass",
                [(k * (0.115 * j + 0.061 + 0.058 * cos(a)), 0.638 + k * (0.396 + 0.051 * sin(a)), 0.775) for a in t],
                0.018,
            )
            wire(
                "Brass",
                [(-k * (0.115 * j + 0.061 + 0.058 * cos(a)), 0.638 + k * (0.396 + 0.051 * sin(a)), 0.775) for a in t],
                0.018,
            )
        for j in range(2):
            cyl("Tin", k * 0.715, 0.31 + 0.656 * j, 0.773, 0.041, 0.21, 48)
            for v in S:
                ring("Brass", k * 0.715, 0.31 + 0.656 * j + 0.085 * v, 0.773, 0.04, 0.009, "y")
    box("Tin", 0, 0.636, 0.762, 1.028, 0.634, 0.082, 0.034)
    box("Wrought iron", 0, 0.636, 0.81, 0.895, 0.49, 0.03, 0.011)
    for j in range(-1, 2):
        x = j * 0.269
        box("Oxide", x, 0.636, 0.834, 0.177, 0.362, 0.021, 0.013)
        for k in S:
            box("Tin", x + k * 0.091, 0.636, 0.854, 0.028, 0.389, 0.034, 0.006)
            box("Tin", x, 0.636 + k * 0.181, 0.854, 0.184, 0.032, 0.034, 0.006)
        for y in (0.541, 0.638, 0.735):
            box("Silver", x, y, 0.863, 0.138, 0.059, 0.039, 0.01).rotation_euler.x = 0.55


def furnace(i):
    finishes()
    if i == 217:
        heater()
        cyl("Wrought iron", 0, 1.813, 0, 0.336, 0.041)
        ring("Brass", 0, 1.843, 0, 0.312, 0.015, "y")
        return pose(12, -27)
    if i == 128:
        # Arched oven with a separately framed, chased front.
        box("Wrought iron", 0, 0.043, 0, 1.939, 0.15, 1.46, 0.034)
        for side in S:
            box("Basalt", 0.854 * side, 0.329, 0, 0.177, 0.523, 1.388, 0.027)
        for j in range(4):
            archway(0.555, -0.694 + j * 0.348, 0.752, 0.176, 0.344, 15)
        for k in S:
            z = k * 0.445
            wire("Copper", [(0.934 * cos(t), 0.555 + 0.934 * sin(t), z) for t in np.linspace(0, pi, 65)], 0.032)
            for side in S:
                box("Copper", side * 0.932, 0.319, z, 0.037, 0.529, 0.065)
                ball("Brass", side * 0.956, 0.363, z, 0.025, n=16)
        for j in (-1, 1):
            box("Copper", 0.939 * j, 0.563, 0, 0.033, 0.092, 1.396)
            for z in np.linspace(-0.617, 0.617, 8):
                ball("Brass", 0.961 * j, 0.563, z, 0.015, n=14)
        # Fit the end walls under the arch without projecting through the plinth.
        for side in S:
            z = side * 0.595
            for k in range(-10, 11):
                x = k * 0.073
                top = 0.555 + (0.778**2 - x**2) ** 0.5
                box("Basalt", x, (top + 0.079) * 0.5, z, 0.073, top - 0.079, 0.137, 0.004)
        box("Wrought iron", 0, 0.574, -0.686, 0.903, 0.559, 0.069, 0.03)
        for y in np.linspace(0.414, 0.744, 5):
            box("Tin", 0, y, -0.728, 0.699, 0.041, 0.089, 0.009).rotation_euler.x = -0.46
        for side in S:
            for y in (0.36, 0.793):
                ball("Brass", side * 0.398, y, -0.723, 0.018, n=16)
        cyl("Wrought iron", 0, 1.593, -0.347, 0.163, 0.359)
        for y in (1.5, 1.754):
            ring("Copper", 0, y, -0.347, 0.164, 0.019, "y")
        scroll_plate()
        return pose(10, 28)
    casing(1.67, 1.59, 0.908)
    box("Basalt", 0, 0.148, 0.132, 1.846, 0.126, 1.31, 0.023)
    box("Wrought iron", 0, 0.259, 0.166, 1.46, 0.07, 0.884)
    for k in S:
        box("Wrought iron", k * 0.716, 0.886, 0.491, 0.148, 1.326, 0.134, 0.018)
        for y in (0.264, 0.337, 1.424, 1.499):
            box("Tin", k * 0.716, y, 0.485, 0.207, 0.048, 0.186, 0.006)
        for j in range(5):
            ball("Brass", k * 0.718, 0.45 + 0.21 * j, 0.557, 0.019, n=16)
        for z in (-0.16, 0.476):
            box("Wrought iron", k * 0.529, 0.332, z, 0.082, 0.139, 0.088)
    box("Wrought iron", 0, 1.541, 0, 1.959, 0.148, 1.331, 0.029)
    for y in (1.485, 1.607):
        box("Tin", 0, y, 0, 1.971, 0.029, 1.342, 0.006)
    for j in range(7):
        w = 1.887 - j * 0.143
        box("Wrought iron", 0, 1.641 + 0.054 * j, -0.043, w, 0.061, w * 0.604, 0.012)
    box("Basalt", 0, 2.037, -0.09, 0.851, 0.181, 0.598)
    fire(0, 0.316, 0.153, 0.797, 5, 0.866)
    for j in range(9):
        x = 0.142 * (j - 4)
        bar("Wrought iron", (x, 0.32, 0.411), (x, 0.557, 0.621), 0.022)
        ball("Tin", x, 0.559, 0.624, 0.027, n=20)
    for y, z in ((0.326, 0.425), (0.512, 0.585)):
        bar("Wrought iron", (-0.622, y, z), (0.622, y, z), 0.029)
    pose(13, 16)


def blown_glass():
    # The rim is denser than the centre so the outline survives the small icon.
    m = surface("Pearl glass", (0.19, 0.22, 0.24), (0.27, 0.29, 0.32), 0.22, 0.145, 3)
    m.surface_render_method = "BLENDED"
    tree = m.node_tree
    shader = tree.nodes["Principled BSDF"]
    shader.inputs["Coat Weight"].default_value = 0.95
    shader.inputs["Coat Roughness"].default_value = 0.081
    shader.inputs["IOR"].default_value = 1.47
    tree.nodes["Bump"].inputs["Distance"].default_value = 0.00033
    facing = tree.nodes.new("ShaderNodeLayerWeight")
    facing.location = (-830, -450)
    ramp = tree.nodes.new("ShaderNodeValToRGB")
    ramp.location = (-610, -505)
    ramp.color_ramp.elements[0].color = (0.13, 0.116, 0.104, 0.43)
    ramp.color_ramp.elements[1].color = (0.52, 0.71, 0.76, 0.98)
    ramp.color_ramp.elements.new(0.79).color = (0.24, 0.297, 0.304, 0.69)
    tree.links.new(facing.outputs["Facing"], ramp.inputs[0])
    tree.links.new(ramp.outputs[0], shader.inputs["Base Color"])
    tree.links.new(ramp.outputs[1], shader.inputs["Alpha"])


def flask(x, y, z, s, angle=0):
    # Hollow, rounded profile with a folded lip. The neck and bulb share one wall.
    outer = [(0.007, -0.459), (0.137, -0.459)]
    outer.extend((0.487 * cos(t), 0.48 * sin(t)) for t in np.linspace(-1.25, 1.19, 46))
    outer.extend(
        [
            (0.151, 0.502),
            (0.131, 0.589),
            (0.093, 1.276),
            (0.099, 1.283),
            (0.111, 1.291),
            (0.112, 1.311),
            (0.105, 1.324),
            (0.082, 1.326),
        ]
    )
    inside = [(0.073, 1.311), (0.072, 1.28), (0.108, 0.59), (0.124, 0.501)]
    inside.extend((0.461 * cos(t), 0.451 * sin(t)) for t in np.linspace(1.183, -1.224, 46))
    inside.extend([(0.122, -0.414), (0.007, -0.414)])
    ob = turn("Pearl glass", (x, y, z), [(r * s, h * s) for r, h in outer + inside], 144, True, True)
    ob.name = "Glass receiver"
    ob.rotation_euler.z = angle


def bench(x, y, z, r):
    for j in range(4):
        a = tau * j / 4 + 0.63
        xx = x + r * 0.715 * cos(a)
        zz = z + r * 0.715 * sin(a)
        turn(
            "Oak",
            (xx, 0, zz),
            [(0.067, 0), (0.074, 0.041), (0.044, 0.133), (0.039, y - 0.182), (0.068, y - 0.119), (0.068, y - 0.058)],
            40,
        )
        for height in (0.075, y - 0.12):
            ring("Brass", xx, height, zz, 0.062, 0.009, "y")
    cyl("Oak", x, y - 0.05, z, r, 0.10, 112)
    ring("Brass", x, y - 0.029, z, r, 0.011, "y")
    for j in range(-3, 4):
        dz = 0.23 * r * j
        half = ((r * 0.982) ** 2 - dz * dz) ** 0.5
        wire("Oxide", [(x - half, y, z + dz), (x + half, y, z + dz)], 0.002)
        for k in S:
            ball("Tin", x + k * 0.917 * half, y, z + dz, 0.009, n=12)


def still(i):
    finishes()
    blown_glass()
    for ob in bpy.context.scene.objects:
        if ob.type == "LIGHT" and ob.data.type == "AREA":
            ob.data.shape = "DISK"
    if i == 219:
        bench(0, 0.399, 0, 0.89)
        # Two saddles support the glass on the worktop.
        for x, h, r in ((0.255, 0.955, 0.501), (-0.306, 0.762, 0.147)):
            for side in S:
                box("Oak", x, 0.403 + (h - 0.433) * 0.5, side * r * 0.88, 0.134, h - 0.415, 0.052)
            wire("Brass", [(x, h + r * sin(t), r * cos(t)) for t in np.linspace(pi, 2 * pi, 60)], 0.022)
            box("End", x, 0.438, 0, 0.234, 0.069, r * 2 + 0.041)
        flask(0.255, 0.963, 0, 1, 1.916)
        return pose(20, -26, 14)
    # Two levels of the distillery are joined by a curved copper head and receiver.
    heater(1.11)
    bench(-0.955, 0.63, 0.368, 0.459)
    flask(-0.955, 0.899, 0.368, 0.583)
    cyl("Copper", 0, 1.851, 0, 0.418, 0.082)
    profile = [
        (0.368, 0),
        (0.386, 0.049),
        (0.387, 0.148),
        (0.371, 0.205),
        (0.33, 0.261),
        (0.218, 0.332),
        (0.14, 0.427),
        (0.095, 0.564),
        (0.087, 0.747),
    ]
    turn("Copper", (0, 1.871, 0), profile, 128)
    for y, r in ((1.908, 0.391), (2.024, 0.39), (2.435, 0.095), (2.587, 0.094)):
        ring("Brass", 0, y, 0, r, 0.014, "y")
    for j in range(24):
        a = tau * j / 24
        ball("Brass", 0.387 * cos(a), 1.959, 0.387 * sin(a), 0.014, n=14)
        if j % 3 == 0:
            wire("Brass", [(r * cos(a), 1.871 + y, r * sin(a)) for r, y in profile[2:-1]], 0.008)
    path = [(0, 2.564, 0)]
    for a in np.linspace(0, pi / 2, 30):
        path.append((-0.216 + 0.216 * cos(a), 2.647 + 0.216 * sin(a), 0))
    path.append((-0.726, 2.863, 0.368))
    for a in np.linspace(pi / 2, pi, 30):
        path.append((-0.726 + 0.229 * cos(a), 2.634 + 0.229 * sin(a), 0.368))
    path.append((-0.955, 1.641, 0.368))
    wire("Copper", path, 0.053)
    for y in (1.668, 1.723, 1.985, 2.063, 2.581):
        ring("Brass", -0.955, y, 0.368, 0.062, 0.013, "y")
    for y in (2.067, 2.522):
        bar("Wrought iron", (-0.955, y, 0.368), (-0.348, y, -0.241), 0.024)
    bar("Wrought iron", (-0.348, 1.796, -0.241), (-0.348, 2.573, -0.241), 0.031)
    for j in range(8):
        ring("Copper", -0.955, 2.146 + 0.041 * j, 0.368, 0.079, 0.016, "y")
    pose(11, -7)
