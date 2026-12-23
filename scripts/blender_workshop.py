"""Small, free-standing models for the object sheets. Units follow the sprite camera."""

import math

import bpy
import numpy as np
from blender_emblems import cut, line, oval, ring
from blender_inlay import boss, braid, metal, rose, rule, wires
from blender_miniatures import frame
from blender_sprites import bar, finish, surface


def material(name):
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    if name == "Oak":
        return surface(name, (0.041, 0.012, 0.004), (0.46, 0.172, 0.047), 0.05, 0.53, 58, (0.062, 1, 1))
    if name == "Pewter":
        return surface(name, (0.077, 0.066, 0.059), (0.52, 0.53, 0.55), 0.76, 0.36, 136)
    if name == "Paper":
        return surface(name, (0.19, 0.081, 0.022), (0.89, 0.676, 0.384), 0.04, 0.7, 117, (1, 1, 0.1))
    return metal(name)


def turn(name, mat, profile, centre=(0, 0, 0), n=192):
    """Lathe a sequence of radii and heights about the upright axis."""
    a = np.arange(n) * math.tau / n
    pts = np.concatenate([np.stack([r * np.cos(a), np.full(n, y), -r * np.sin(a)], axis=1) for r, y in profile])
    idx = np.arange(n * (len(profile) - 1))
    nxt = idx - idx % n + (idx + 1) % n
    faces = np.column_stack((idx, nxt, nxt + n, idx + n))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(pts.tolist(), [], faces.tolist())
    mesh.polygons.foreach_set("use_smooth", np.ones(len(faces), bool))
    mesh.materials.append(mat)
    ob = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(ob)
    ob.location = centre
    return ob


def hoop(mat, r, y, t, x=0):
    a = np.linspace(0, math.tau, 17)
    turn("Rolled band", material(mat), [(r + t * math.cos(i), y + t * math.sin(i)) for i in a], (x, 0, 0))


def tilt(rx, ry, rz):
    bpy.ops.object.empty_add(type="PLAIN_AXES")
    root = bpy.context.object
    for ob in bpy.context.scene.objects:
        if ob.type in ("MESH", "CURVE", "FONT") and not ob.parent:
            ob.parent = root
    root.rotation_euler = tuple(math.radians(t) for t in (rx, ry, rz))


def tablet(x, y, w, h, z, thickness, mat):
    bar(mat, material(mat), (x, y, z), (w, h, thickness), min(0.014, thickness * 0.35))


def book(i):
    group, level = divmod(i - 413, 3) if i <= 427 else (0, 0)
    colour = [
        (0.49, 0.018, 0.012),
        (0.36, 0.105, 0.019),
        (0.015, 0.237, 0.046),
        (0.038, 0.049, 0.065),
        (0.018, 0.109, 0.31),
    ][group]
    leather = surface("Morocco", tuple(k * 0.19 for k in colour), colour, 0.02, 0.54, 109)
    for z in (-0.133, 0.133):
        bar("Leather board", leather, (0, 0, z), (1.41, 1.86, 0.063), 0.029)
    tablet(0.016, 0, 1.31, 1.79, 0, 0.213, "Paper")
    for j in range(26):
        tablet(
            0.023,
            0,
            1.303 + 0.0033 * math.sin(j * 13),
            1.792 + 0.005 * math.sin(j * 51),
            -0.1 + j * 0.008,
            0.003,
            "Paper",
        )
    bar("Rounded spine", leather, (-0.66, 0, 0), (0.16, 1.87, 0.324), 0.075)
    for y in [-0.8, -0.56, -0.29, 0.3, 0.58, 0.8]:
        bar("Spine band", metal("Bronze"), (-0.663, y, 0), (0.17, 0.041, 0.33), 0.02)
    for w, h, r in [(0.625, 0.868, 0.011), (0.592, 0.836, 0.005), (0.565, 0.81, 0.004)]:
        wires("Tooled edge", "Gold", [rule(0.023, 0, 0.169, w, h, 0.057)], r, True)
    for s in (-1, 1):
        for t in (-1, 1):
            x, y = 0.023 + 0.527 * s, 0.761 * t
            boss(x, y, 0.182, 0.054, "Gold")
            line("Gold", [(x - 0.193 * s, y), (x, y), (x, y - 0.19 * t)], 0.012, 0.18)
            line("Gold", [(x - 0.135 * s, y), (x - 0.06 * s, y - 0.07 * t), (x, y - 0.146 * t)], 0.005, 0.18)
    for y in (-0.421, 0.426):
        tablet(0.685, y, 0.155, 0.126, 0.039, 0.249, "Bronze")
        tablet(0.588, y, 0.193, 0.129, 0.18, 0.035, "Gold")
        boss(0.548, y, 0.209, 0.052, "Garnet")
    if i == 751:
        tablet(0, 0, 0.84, 0.56, 0.182, 0.044, "Gold")
        for s in (-1, 1):
            boss(s * 0.202, 0, 0.22, 0.155, "Cobalt" if s == 1 else "Garnet")
    elif i != 753:
        ring("Bronze", 0, 0.274, 0.388, 0.016, 0.176)
        ring("Gold", 0, 0.274, 0.364, 0.006, 0.18)
        if group == 0:
            for j, (x, y) in enumerate([(0.135, 0.16), (-0.135, 0.318), (0.105, 0.386)]):
                z = 0.205 + 0.024 * j
                oval("Gold", x, y, z, 0.152, 0.152, 0.026)
                ring("Highlight", x, y, 0.125, 0.008, z + 0.018)
                rose(x, y, z + 0.031, 0.098, 7)
        if group == 1:
            line("Gold", [(-0.216, 0.062), (0.133, 0.445)], 0.045, 0.214)
            cut("Gold", [(-0.077, 0.493), (0.022, 0.58), (0.286, 0.36), (0.195, 0.266)], 0.234)
        if group == 2:
            for s in (-1, 1):
                ring("Gold", s * 0.115, 0.273, 0.164, 0.047, 0.223, 0.71)
                ring("Highlight", s * 0.115, 0.273, 0.164, 0.008, 0.269, 0.71)
        if group == 3:
            for s in (-1, 1):
                line("Gold", [(s * 0.206, 0.041), (-s * 0.216, 0.494)], 0.031, 0.22)
                line("Highlight", [(s * 0.041, 0.072), (s * 0.232, 0.258)], 0.019, 0.254)
        if group == 4:
            for s in (-1, 1):
                cut(
                    "Gold",
                    [
                        (s * x, y)
                        for x, y in [
                            (0.018, 0.13),
                            (0.129, 0.16),
                            (0.253, 0.142),
                            (0.253, 0.42),
                            (0.141, 0.44),
                            (0.018, 0.406),
                        ]
                    ],
                    0.22,
                    0.009,
                )
                for j in range(5):
                    line("Bronze", [(s * 0.057, 0.209 + 0.039 * j), (s * 0.196, 0.225 + 0.039 * j)], 0.006, 0.261)
        for j in range(level + 1):
            x = (j - level * 0.5) * 0.135
            line("Gold", [(x, -0.58), (x, -0.299)], 0.031, 0.199)
            for y in (-0.58, -0.299):
                line("Gold", [(x - 0.051, y), (x + 0.051, y)], 0.016, 0.202)
        braid((-0.34, -0.689), (0.34, -0.689), 0.042, 0.178, 10)
    tilt(-18, 10, -11 if i <= 427 else -6)


def picture(i, image):
    w, h = (0.97, 0.674) if i == 634 else (0.792, 0.963)
    mat = surface("Varnished canvas", (0.31, 0.19, 0.07), (0.97, 0.83, 0.58), 0.02, 0.69, 249)
    tree = mat.node_tree
    paint = tree.nodes.new("ShaderNodeTexImage")
    paint.image = image
    paint.location = (-970, 670)
    paint.interpolation = "Cubic"
    shader = tree.nodes["Principled BSDF"]
    tree.links.new(paint.outputs[0], shader.inputs["Base Color"])
    tree.links.new(paint.outputs[0], shader.inputs["Emission Color"])
    shader.inputs["Emission Strength"].default_value = 0.19
    bpy.ops.mesh.primitive_plane_add(size=2, location=(0, 0, 0.073))
    ob = finish("Canvas", mat)
    ob.scale = (w - 0.118, h - 0.118, 1)
    uv = ob.data.uv_layers.active
    for loop in uv.data:
        loop.uv = [0.139 + 0.722 * t for t in loop.uv]
    tablet(0, 0, 2 * w, 2 * h, -0.042, 0.184, "Oak")
    for off, t, z, m in [
        (0, 0.026, 0.066, "Bronze"),
        (0.039, 0.015, 0.088, "Highlight"),
        (0.078, 0.026, 0.077, "Gold"),
        (0.118, 0.007, 0.09, "Highlight"),
    ]:
        wires("Frame", m, [rule(0, 0, z, w - off, h - off, 0.012)], t, True)
    for s in (-1, 1):
        for t in (-1, 1):
            x, y = s * (w - 0.067), t * (h - 0.067)
            boss(x, y, 0.113, 0.084, "Garnet" if i in [329, 399, 411, 412] else "Gold")
            for dx, dy in [(0.23, 0), (0, 0.23)]:
                braid((x - 0.38 * s * dx, y - 0.38 * t * dy), (x - s * dx, y - t * dy), 0.048, 0.115, 4)
    if i in (329, 399, 411, 412):
        for s in (-1, 1):
            braid((-0.43, s * (h - 0.07)), (0.43, s * (h - 0.07)), 0.053, 0.116, 17)
            rose(0, s * (h - 0.07), 0.133, 0.126, 9)
    tilt(-4, 6, 0)


# Glass, label, neck and metalwork are modeled separately. Lengths are in camera units.
FLASKS = {
    365: ("rose", "pear"),
    367: ("violet", "pear"),
    368: ("ruby", "round"),
    369: ("pale", "square"),
    371: ("amber", "pear"),
    373: ("blue", "long"),
    375: ("leaf", "pear"),
    376: ("rose", "jar"),
    381: ("leaf", "jar"),
    382: ("violet", "long"),
    486: ("blue", "square"),
    696: ("violet", "facets"),
    697: ("umber", "facets"),
    701: ("sea", "long"),
    702: ("amber", "long"),
    703: ("ruby", "round"),
    704: ("sea", "pear"),
    706: ("pale", "facets"),
    707: ("rose", "round"),
    708: ("pale", "square"),
    732: ("sea", "pear"),
}
COLOURS = {
    "rose": (0.82, 0.34, 0.41),
    "violet": (0.39, 0.093, 0.76),
    "ruby": (0.69, 0.008, 0.012),
    "pale": (0.74, 0.69, 0.49),
    "leaf": (0.068, 0.54, 0.066),
    "blue": (0.016, 0.107, 0.44),
    "amber": (0.79, 0.52, 0.09),
    "sea": (0.013, 0.45, 0.45),
    "umber": (0.36, 0.143, 0.064),
}


def glaze(name, rgb):
    mat = surface(name, tuple(0.046 * v for v in rgb), rgb, 0.22, 0.21, 8)
    tree = mat.node_tree
    shader = tree.nodes["Principled BSDF"]
    shader.inputs["Coat Weight"].default_value = 0.94
    shader.inputs["Coat Roughness"].default_value = 0.093
    shader.inputs["IOR"].default_value = 1.48
    tree.nodes["Bump"].inputs["Distance"].default_value = 0.0003
    rim = tree.nodes.new("ShaderNodeFresnel")
    rim.location = (-568, 581)
    bright = tree.nodes.new("ShaderNodeMixRGB")
    bright.location = (-252, 573)
    bright.inputs[2].default_value = (0.64, 0.89, 0.92, 1)
    tree.links.new(rim.outputs[0], bright.inputs[0])
    tree.links.new(tree.nodes["Color Ramp"].outputs[0], bright.inputs[1])
    tree.links.new(bright.outputs[0], shader.inputs["Base Color"])
    return mat


def herbs():
    """Bind a spray of purple blossoms to the side of the cordial."""
    vals = np.linspace(0, 1, 54)
    for j, (x, y) in enumerate(((1.21, 0.135), (0.832, 0.305), (1.344, -0.182))):
        xx = 0.357 + (x - 0.357) * vals + 0.086 * np.sin(vals * math.pi)
        yy = -0.854 + (y + 0.854) * vals
        zz = 0.299 + 0.053 * vals
        wires("Herb stems", "Jade", [np.column_stack((xx, yy, zz))], 0.016)
        for k in [15, 26, 36, 41]:
            s = (-1) ** (j + k)
            oval("Jade", xx[k] + s * 0.053, yy[k] + 0.071, zz[k], 0.035, 0.108, 0.025)
            bpy.context.object.rotation_euler.z = -0.65 * s
        for a in np.arange(5) * math.tau / 5:
            oval("Amethyst", x + 0.061 * math.cos(a), y + 0.061 * math.sin(a), 0.359, 0.069, 0.046, 0.039)
            bpy.context.object.rotation_euler.z = a
        oval("Highlight", x, y, 0.4, 0.033, 0.033, 0.022)


def cushion():
    """Gathered velvet seams with metal cord and hanging tassels."""
    velvet = surface("Crimson velvet", (0.14, 0.001, 0.009), (0.73, 0.008, 0.016), 0, 0.71, 264)
    velvet.node_tree.nodes["Principled BSDF"].inputs["Sheen Weight"].default_value = 0.42
    axis = np.linspace(-1, 1, 151)
    u, v = np.meshgrid(axis, axis)
    loft = np.sqrt((1 - u**2) * (1 - v**2))
    fold = (np.sin(u * 47 - v * 10) + np.sin(v * 48 + u * 6)) * 0.028 * np.exp(-loft * 3)
    x = u * (1.55 + 0.18 * v * v)
    z = v * (1.062 + 0.18 * u * u)
    mid = -1.176 + 0.062 * u * v + 0.046 * np.sin(v * 4 + u)
    order = np.arange(u.size).reshape(u.shape)
    q = order[:-1, :-1].ravel()
    faces = np.column_stack((q, q + 151, q + 152, q + 1))
    for sign in (-1, 1):
        height = mid + sign * loft * (0.456 + fold * 7)
        mesh = bpy.data.meshes.new("Cushion")
        mesh.from_pydata(np.column_stack((x.ravel(), height.ravel(), z.ravel())).tolist(), [], faces.tolist())
        mesh.polygons.foreach_set("use_smooth", np.ones(len(faces), bool))
        mesh.materials.append(velvet)
        bpy.context.collection.objects.link(bpy.data.objects.new("Silk velvet", mesh))
        faces = faces[:, ::-1]
    border = np.concatenate([order[0, :-1], order[:-1, -1], order[-1, :0:-1], order[:0:-1, 0]])
    piping = np.column_stack([ar.ravel()[border] for ar in (x, mid, z)])
    wires("Welt", "Gold", [piping], 0.031, True)
    for j, (px, py, pz) in enumerate(piping[::12]):
        oval("Highlight", px, py, pz, 0.039, 0.047, 0.036)
        if j % 2 == 0:
            continue
        oval("Garnet", px, py - 0.044, pz, 0.037, 0.046, 0.035)
    for px, py, pz in piping[::150]:
        oval("Gold", px, py - 0.079, pz, 0.081, 0.131, 0.081)
        for j in range(18):
            t = j * math.tau / 18
            wires(
                "Tassel",
                "Highlight" if j % 2 else "Bronze",
                [
                    [
                        (px + r * math.cos(t), py - d, pz + r * math.sin(t))
                        for r, d in [(0.029, 0.15), (0.059, 0.255), (0.117, 0.457 + 0.042 * math.cos(t * 4))]
                    ]
                ],
                0.016,
            )


def flask(i):
    colour, body = FLASKS[i]
    mat = glaze("Cased glass", COLOURS[colour])
    trim = "Silver" if i in (367, 371, 375, 376, 732, 704) else "Gold"
    rad = {"pear": 0.679, "round": 0.748, "jar": 0.569, "square": 0.544, "long": 0.383, "facets": 0.653}[body]
    neck = 0.17 if body != "jar" else 0.339
    shoulder = {"pear": 0.384, "round": 0.408, "jar": 0.42, "square": 0.365, "long": 0.221, "facets": 0.284}[body]
    if i == 373:
        neck, shoulder = 0.095, -0.154
    if i == 382:
        herbs()
    profile = [(0.001, -0.825), (0.84 * rad, -0.825), (0.92 * rad, -0.809), (0.96 * rad, -0.763)]
    if body in ("round", "pear"):
        profile = [(0.001, -0.76), (0.65 * rad, -0.76)]
        for t in np.linspace(-0.803, 1.29, 42):
            r = rad * math.cos(t)
            if body == "pear":
                r *= 1 - 0.43 * math.sin(t)
            profile.append((r, -0.319 + 0.585 * math.sin(t)))
        if body == "pear":
            profile = profile[:-13]
    elif body == "facets":
        profile.extend([(rad, -0.486), (0.992 * rad, 0.089), (0.725 * rad, 0.303)])
    else:
        profile.extend(
            [(rad, -0.72), (rad, shoulder - 0.161), (0.972 * rad, shoulder - 0.108), (0.918 * rad, shoulder - 0.085)]
        )
    profile.extend(
        [
            (neck + 0.032, shoulder + 0.079),
            (neck, shoulder + 0.147),
            (neck, 0.672),
            (neck + 0.05, 0.689),
            (neck + 0.05, 0.81),
            (neck, 0.833),
            (0.001, 0.833),
        ]
    )
    turn("Bottle", mat, profile, n=8 if body in ("square", "facets") else 192)
    hoop(trim, neck + 0.053, 0.713, 0.028)
    hoop(trim, neck + 0.053, 0.795, 0.016)
    cork = surface("Stopper", (0.062, 0.021, 0.008), (0.68, 0.311, 0.076), 0.03, 0.82, 68)
    if i == 373:
        t = np.linspace(0.012, 0.676, 256)
        wires("Twisted neck", "Silver", [np.column_stack((0.103 * np.cos(18 * t), t, 0.103 * np.sin(18 * t)))], 0.021)
    if i == 376:
        turn("Loose stopper", cork, [(0.001, -0.82), (0.222, -0.82), (0.193, -0.44), (0.001, -0.44)], (-0.813, 0, 0.24))
        for j in range(9):
            a = j * math.tau / 9
            r = 0.199 + 0.11 * math.cos(a * 5)
            z = 0.199 * math.sin(a)
            x = r * math.cos(a)
            y = 1.042 + 0.119 * math.cos(5 * a)
            wires("Reed", "Oxide", [[(x * 0.49, 0.79, z * 0.5), (x, y, z)]], 0.026)
            oval("Jade", x, y, z, 0.04, 0.129, 0.045)
    else:
        turn(
            "Cork",
            cork,
            [(0.001, 0.82), (neck * 0.85, 0.82), (neck * 0.94, 1.01), (neck * 0.91, 1.038), (0.001, 1.038)],
        )
    if i in (365, 367, 368, 369, 373, 486):
        oval("Cobalt" if i in (367, 373, 486) else "Silver", 0, 1, 0, neck * 1.24, 0.221, neck * 1.24)
    if body in ("pear", "round"):
        foot = 0.675 * rad
        turn(
            "Foot",
            metal(trim),
            [(0.001, -0.835), (foot, -0.835), (foot, -0.81), (0.84 * foot, -0.767), (0.001, -0.767)],
        )
        hoop(trim, foot, -0.818, 0.029)
        hoop(trim, foot * 0.93, -0.773, 0.017)
    elif body not in ("square", "facets"):
        hoop(trim, rad, -0.696, 0.015)
        hoop(trim, rad, -0.652, 0.009)
    if i in (696, 697, 706, 707):
        line(trim, [(-neck, 0.674), (-0.31, 0.543), (-0.439, 0.405)], 0.016, 0.179)
        cut("Ivory", [(-0.42, 0.464), (-0.335, 0.362), (-0.65, 0.084), (-0.755, 0.179)], 0.61)
    if i in (701, 702, 703, 704, 382):
        ring(trim, 0, 0.634, 0.097, 0.018, 0.198)
        boss(0, 0.496, 0.226, 0.119, "Jade")
    else:
        z = rad + 0.006
        if body in ("square", "facets"):
            z = 0.945 * rad
        tablet(0, -0.244, rad * 1.1, 0.404, z, 0.028, "Bronze")
        tablet(0, -0.244, rad * 1.05, 0.367, z + 0.02, 0.025, "Paper")
        if i == 708:
            tablet(0, -0.244, 0.104, 0.296, z + 0.048, 0.024, "Wax")
            tablet(0, -0.244, 0.294, 0.104, z + 0.048, 0.024, "Wax")
        else:
            wires("Label", trim, [rule(0, -0.244, z + 0.037, rad * 0.475, 0.147, 0.026)], 0.008, True)
            rose(0, -0.244, z + 0.046, 0.127, 6 + i % 7)
            boss(0, -0.244, z + 0.052, 0.049, "Garnet" if i % 2 else "Jade")
    tilt(7, -9, 0)


def tankard(i):
    mat = material("Pewter" if i in (283, 745) else "Oak" if i == 379 else "Ivory")
    trim = "Silver" if i != 379 else "Bronze"
    turn(
        "Stein",
        mat,
        [
            (0, -0.84),
            (0.557, -0.84),
            (0.603, -0.795),
            (0.587, -0.711),
            (0.51, 0.64),
            (0.519, 0.748),
            (0.48, 0.761),
            (0.452, 0.736),
            (0.419, 0.382),
            (0, 0.382),
        ],
    )
    for r, y, t in [(0.586, -0.751, 0.043), (0.574, -0.645, 0.015), (0.527, 0.565, 0.014), (0.519, 0.72, 0.03)]:
        hoop(trim, r, y, t)
    for k in range(3):
        z = 0.051 - 0.051 * k
        wires(
            "Curled grip",
            trim,
            [[(0.46, 0.48, z), (0.923, 0.498, z), (1.011, 0.374, z), (0.968, -0.09, z), (0.54, -0.518, z)]],
            0.058,
            False,
        )
    boss(0, -0.019, 0.57, 0.33, "Cobalt" if i == 378 else "Gold", 12)
    if i not in (283, 745):
        rng = np.random.default_rng(i)
        head = surface("Head", (0.45, 0.29, 0.09), (0.99, 0.96, 0.77), 0, 0.72, 116)
        turn("Foam", head, [(0, 0.659), (0.497, 0.69), (0.476, 0.783), (0.349, 0.824), (0.001, 0.874)])
        for _ in range(45):
            x, z = rng.uniform(-0.344, 0.344, 2)
            bpy.ops.mesh.primitive_ico_sphere_add(
                subdivisions=3, radius=rng.uniform(0.027, 0.1), location=(x, 0.832 - 0.28 * (x * x + z * z), z)
            )
            finish("Bubble", head)
    tilt(12, -15, 0)


def orb(i):
    stone = glaze("Crystal", (0.063, 0.159, 0.174) if i not in (700, 637) else (0.01, 0.494, 0.119))
    bpy.ops.mesh.primitive_uv_sphere_add(segments=256, ring_count=128, radius=0.834)
    finish("Orb", stone)
    bpy.ops.object.shade_smooth()
    if i == 667:
        return
    if i == 700:
        for a in [(1.48, 0, 0.38), (1.21, 0, 1.8)]:
            bpy.ops.mesh.primitive_torus_add(
                major_radius=0.847, minor_radius=0.033, major_segments=192, minor_segments=24, rotation=a
            )
            finish("Band", metal("Bronze"))
        return
    if i == 653:
        cushion()
    else:
        for s in (-1, 1):
            line("Bronze", [(s * 0.831, -0.1), (s * 0.495, -0.973), (s * 0.76, -1.41)], 0.083, 0.175)
            boss(s * 0.81, -0.12, 0.23, 0.134, "Gold")
        hoop("Gold", 0.517, -0.87, 0.065)
        hoop("Bronze", 0.516, -0.995, 0.062)
    tilt(17 if i == 653 else 10, 18 if i == 653 else 7, 0)


def guild(i):
    tablet(0, 0, 2, 2, 0, 0.16, "Bronze")
    tablet(0, 0, 1.9, 1.9, 0.06, 0.088, "Gold")
    tablet(0, 0, 1.69, 1.69, 0.099, 0.06, "Garnet")
    for w, thick, mat in [
        (0.972, 0.019, "Highlight"),
        (0.913, 0.033, "Gold"),
        (0.86, 0.013, "Oxide"),
        (0.827, 0.01, "Highlight"),
    ]:
        wires("Frame", mat, [rule(0, 0, 0.133, w, w, 0.04)], thick, True)
    for s in [-1, 1]:
        for t in [-1, 1]:
            x, y = s * 0.724, t * 0.724
            boss(0.916 * s, 0.916 * t, 0.143, 0.063, "Garnet")
            line("Highlight", [(x - 0.192 * s, y), (x, y), (x, y - 0.192 * t)], 0.012, 0.143)
            ring("Gold", x - 0.053 * s, y - 0.053 * t, 0.068, 0.009, 0.143)
    if i == 314:
        oval("Silver", -0.068, -0.094, 0.162, 0.415, 0.495, 0.205)
        tablet(-0.068, 0.437, 0.216, 0.24, 0.211, 0.11, "Silver")
        ring("Silver", -0.068, 0.614, 0.084, 0.035, 0.236)
        line("Silver", [(0.016, 0.608), (0.213, 0.54), (0.443, 0.255), (0.53, -0.105)], 0.022, 0.24)
        oval("Cobalt", 0.526, -0.19, 0.207, 0.096, 0.178, 0.107)
        rose(-0.068, -0.092, 0.38, 0.225, 9)
    elif i == 315:
        cut(
            "Silver",
            [
                (-0.61, 0.31),
                (0.606, 0.31),
                (0.54, 0.201),
                (0.342, 0.136),
                (0.209, -0.161),
                (0.386, -0.364),
                (-0.386, -0.364),
                (-0.209, -0.161),
                (-0.339, 0.122),
                (-0.55, 0.16),
            ],
            0.224,
        )
        line("Ivory", [(-0.56, 0.283), (0.56, 0.283)], 0.014, 0.28)
        line("Bronze", [(-0.265, -0.298), (0.265, -0.298)], 0.015, 0.27)
        boss(0, 0.042, 0.271, 0.122, "Gold")
    elif i == 316:
        for s in [-1, 1]:
            cut(
                "Silver",
                [(s * 0.047, 0.612), (s * 0.404, -0.623), (s * 0.348, -0.502), (s * -0.047, 0.47)],
                0.199,
                0.012,
            )
        line("Silver", [(-0.203, -0.061), (0.204, -0.061)], 0.022, 0.237)
        boss(0, 0.501, 0.266, 0.124, "Gold")
    else:
        cut(
            "Silver",
            [(-0.62, 0.501), (-0.393, 0.472), (0.184, -0.033), (0.565, -0.525), (0.513, -0.563), (-0.004, -0.175)],
            0.207,
        )
        for s in [-1, 1]:
            line("Gold", [(s * 0.557, -s * 0.526), (s * 0.384, -s * 0.689)], 0.033, 0.25)


def jewel(i):
    if i == 357:
        # Two offset rows of triangular facets and a long pavilion.
        n = 12
        pts = []
        for r, y, a in [(0.004, -1, 0), (0.713, 0.233, 0), (0.714, 0.264, 0), (0.571, 0.583, 0.5), (0.327, 0.741, 0)]:
            for k in range(n):
                t = math.tau * (k + a) / n
                pts.append((math.cos(t) * r, y, math.sin(t) * r))
        faces = []
        for k in range(4 * n):
            j = k - k % n + (k + 1) % n
            faces.extend([(k, k + n, j), (j, k + n, j + n)])
        mesh = bpy.data.meshes.new("Cut sapphire")
        mesh.from_pydata(pts, [], faces + [list(range(4 * n, 5 * n))[::-1]])
        for c in [(0.089, 0.257, 0.92), (0.369, 0.551, 1), (0.039, 0.094, 0.49)]:
            mesh.materials.append(glaze("Brilliant", c))
        for j, poly in enumerate(mesh.polygons):
            poly.material_index = (j * 5 + j // 4) % 3
        bpy.context.collection.objects.link(bpy.data.objects.new("Sapphire", mesh))
        tilt(16, -10, -34)
        return
    if i == 341:
        material("Oak")
        oval("Oak", 0, -0.579, -0.164, 1, 0.452, 0.302)
        ring("Silver", 0, 0.168, 0.76, 0.151, 0.037, 0.55)
        boss(-0.392, -0.127, 0.218, 0.428, "Cobalt", 14)
        tilt(19, -17, -5)
        return
    if i == 348:
        for h, w, y in [(1.964, 0.179, 0), (0.187, 1.31, 0.425)]:
            tablet(0, y, w, h, 0.018, 0.174, "Oak")
            tablet(0, y, w * 0.92, h * 0.92, 0.111, 0.035, "Bronze")
        boss(0, 0.425, 0.157, 0.136, "Garnet")
        tilt(-8, -14, -5)
        return
    mat = "Gold" if i == 345 else "Silver"
    for s in [-1, 1]:
        for k in range(18):
            ring(
                mat,
                s * (0.048 + 0.032 * k),
                0.069 * k - 0.244,
                0.052 if k % 2 else 0.025,
                0.021 if i == 345 else 0.014,
                0.115 + 0.009 * (k % 2),
                1.45 if k % 2 else 3.22,
            )
    ring(mat, 0, -0.253, 0.094, 0.023, 0.144)
    if i == 345:
        oval("Gold", 0, -0.601, 0.134, 0.306, 0.38, 0.116)
        boss(0, -0.601, 0.26, 0.208, "Garnet")
    else:
        boss(0, -0.614, 0.209, 0.405, "Cobalt", 14)
        ring("Silver", 0, -0.614, 0.381, 0.031, 0.299)


def raw_material(i):
    if 439 <= i <= 441:
        c = [(0.369, 0.155, 0.051), (0.681, 0.348, 0.058), (0.166, 0.122, 0.055)][i - 439]
        mat = surface("Bark", tuple(x * 0.09 for x in c), c, 0.03, 0.82, 68, (1, 0.042, 1))
        bpy.ops.mesh.primitive_cylinder_add(vertices=164, depth=2.4, radius=0.445, rotation=(math.pi / 2, 0, 0))
        finish("Log", mat, 0.011)
        turn("End grain", material("Paper"), [(0.426, 1.201), (0.426, 1.207), (0.001, 1.207)])
        for r in np.linspace(0.052, 0.391, 14):
            hoop("Bronze", r, 1.208, 0.003)
        a = np.linspace(0, math.tau, 27)
        rng = np.random.default_rng(i)
        for angle in a:
            paths = []
            for _ in range(3):
                t = rng.uniform(-1, 0.67) + np.linspace(0, 0.46, 18)
                az = angle + 0.022 * np.sin(t * 8 + angle) + rng.uniform(-0.057, 0.057)
                paths.append(np.column_stack([0.445 * np.cos(az), t, 0.445 * np.sin(az)]))
            wires("Bark fissures", "Oxide", paths, 0.005)
        tilt(49, 0, 48)
        return
    if 458 <= i <= 460:
        c = [(0.61, 0.255, 0.087), (0.875, 0.581, 0.127), (0.265, 0.114, 0.058)][i - 458]
        mat = surface("Sawn timber", tuple(x * 0.22 for x in c), c, 0.01, 0.65, 45, (1, 0.052, 1))
        bar("Board", mat, (0, 0, 0), (0.841, 2.921, 0.149), 0.012)
        for j in range(12):
            yp = -1.461
            path = [(x, yp, 0.023 * np.sin(10 * x) + j * 0.0091 - 0.048) for x in np.linspace(-0.41, 0.41, 64)]
            wires("End grain", "Bronze", [path], 0.0016)
        tilt(-71, 0, -26)
        return
    if i == 461:
        mat = surface("Fired clay", (0.139, 0.021, 0.006), (0.654, 0.19, 0.077), 0.04, 0.79, 133)
        for j in range(3):
            for k in range(3 - j):
                bar("Brick", mat, (0.561 * (k - (2 - j) * 0.5), j * 0.289, 0), (0.549, 0.273, 1.05), 0.02)
        tilt(20, 29, 0)
        return
    mat = material("Pewter" if i == 464 else "Silver" if i == 465 else "Gold")
    for j in range(2):
        for k in range(3 - j):
            bar("Ingot", mat, (0.58 * (k - (2 - j) * 0.5), j * 0.385, 0), (0.569, 0.367, 1.71), 0.047)
    for x in (-0.29, 0.29):
        wires(
            "Assay mark",
            "Bronze",
            [[(x + dx, 0.573, z) for dx, z in [(-0.125, -0.115), (0.125, -0.115), (0, 0.131)]]],
            0.01,
            True,
        )
    from blender_market import plinth

    plinth("Oak" if i == 464 else "Jade", 1.29, -0.19)
    tilt(26, -35, 8)


def scroll(i):
    tablet(0, 0, 1.62, 1.821, 0, 0.044, "Paper")
    for s in (-1, 1):
        turn(
            "Roll",
            material("Paper"),
            [(0.002, -0.977), (0.138, -0.972), (0.154, -0.91), (0.154, 0.916), (0.122, 0.954), (0.002, 0.955)],
            (s * 0.823, 0, 0.073),
        )
        for t in (-1, 1):
            hoop("Gold", 0.154, 0.87 * t, 0.016, s * 0.823)
    for w in (0.629, 0.663):
        wires("Border", "Bronze", [rule(0, 0, 0.026, w, 0.793, 0.039)], 0.007, True)
    braid((-0.493, -0.69), (0.493, -0.69), 0.046, 0.036, 14)
    braid((-0.493, 0.69), (0.493, 0.69), 0.046, 0.036, 14)
    for s in (-1, 1):
        for row in range(6):
            x = np.linspace(0.307, 0.559, 61)
            y = 0.466 - row * 0.181 + 0.019 * np.sin(119 * x + row) + 0.007 * np.cos(189 * x)
            wires("Marginal flourishes", "Bronze", [np.column_stack((x * s, y, x * 0 + 0.026))], 0.006)
    if i in (360, 364):
        for x in [0] if i == 360 else [-0.151, 0.151]:
            line("Wax", [(x, -0.37), (x, 0.386)], 0.064, 0.068)
            for y in (-0.376, 0.386):
                line("Wax", [(x - 0.123, y), (x + 0.123, y)], 0.043, 0.066)
    else:
        for s in [-1, 1]:
            line("Bronze", [(s * 0.32, 0.319), (-s * 0.32, -0.319)], 0.054, 0.067)
    tilt(12, -9, -3)


def bell(i):
    mat = material("Pewter")
    t = np.linspace(0, 1, 112)
    r = 0.454 + 0.102 * t + 0.246 * t**6
    profile = [(0.73, -0.783), (0.742, -0.806), (0.819, -0.806), (0.832, -0.77)]
    profile.extend(zip(r[::-1], -0.736 + 1.126 * t))
    profile.extend([(0.446, 0.457), (0.419, 0.513), (0.325, 0.573), (0.196, 0.626), (0.14, 0.639), (0.001, 0.639)])
    turn("Cast bell", mat, profile)
    for y, r in [(-0.686, 0.749), (-0.536, 0.613), (0.19, 0.479), (0.319, 0.464), (0.361, 0.464)]:
        hoop("Bronze" if i == 246 else "Silver", r, y, 0.018)
    ring("Silver", 0, 0.681, 0.168, 0.062, 0)
    oval("Oxide", 0, -0.739, 0, 0.117, 0.195, 0.117)
    boss(0, -0.167, 0.547, 0.146, "Gold")
    tilt(-13, -15, -3 if i == 244 else 4)


def illumination(i):
    material("Paper")
    wax = surface("Beeswax", (0.469, 0.294, 0.113), (0.953, 0.81, 0.493), 0.018, 0.43, 64)
    flame = metal("Ivory")
    shader = flame.node_tree.nodes["Principled BSDF"]
    shader.inputs["Emission Color"].default_value = (1, 0.396, 0.041, 1)
    shader.inputs["Emission Strength"].default_value = 3
    if i == 30:
        turn(
            "Circlet",
            metal("Bronze"),
            [(0.92, -0.516), (0.997, -0.516), (0.997, -0.307), (0.912, -0.307), (0.92, -0.516)],
        )
        hoop("Gold", 0.99, -0.49, 0.017)
        hoop("Gold", 0.99, -0.337, 0.017)
        for a in np.arange(4) * math.pi / 2 + 0.42:
            wires(
                "Hanger",
                "Gold",
                [[(0.97 * math.cos(a), -0.398, 0.97 * math.sin(a)), (0.071 * math.cos(a), 0.817, 0.071 * math.sin(a))]],
                0.027,
            )
        ring("Bronze", 0, 0.878, 0.119, 0.041, 0)
        for a in np.arange(20) * math.pi / 10:
            oval("Gold", math.cos(a), -0.409, math.sin(a), 0.033, 0.033, 0.033)
    for a in np.arange(8) * math.pi / 4 if i == 30 else [0]:
        r, h = (0.059, 0.421) if i == 30 else (0.274, 1.07)
        x, y, z = (0.957 * math.cos(a), -0.308, 0.957 * math.sin(a)) if i == 30 else (0, -0.756, 0)
        if i == 30:
            turn("Drip pan", metal("Gold"), [(0.03, -0.02), (0.123, 0.021), (0.119, 0.049), (0.041, 0.026)], (x, y, z))
        turn(
            "Candle",
            wax,
            [(0.001, 0), (r, 0), (r, h * 0.986), (0.81 * r, h), (0.23 * r, h * 0.966), (0.001, h * 0.966)],
            (x, y, z),
        )
        turn(
            "Flame", flame, [(0.001, h), (0.097 * h, h * 1.16), (0.064 * h, h * 1.27), (0.001, h * 1.53)], (x, y, z), 64
        )
        for t in (0.13, 1.09, 2.24):
            length = h * (0.17 + 0.063 * math.cos(4 * t))
            oval("Paper", x + r * math.cos(t), y + h - length, z + r * math.sin(t), r * 0.118, length, r * 0.146)
    if i == 54:
        tablet(0, -0.816, 1.18, 0.133, 0, 0.94, "Oxide")
        tablet(0, 0.984, 1.111, 0.081, 0, 0.885, "Bronze")
        for s in (-1, 1):
            for t in (-1, 1):
                tablet(s * 0.481, 0.086, 0.061, 1.8, t * 0.391, 0.071, "Bronze")
        bpy.ops.mesh.primitive_cone_add(
            vertices=4,
            radius1=0.899,
            radius2=0.242,
            depth=0.323,
            location=(0, 1.17, 0),
            rotation=(math.pi / 2, 0, math.pi / 4),
        )
        finish("Lantern hood", metal("Oxide"), 0.016)
        ring("Gold", 0, 1.399, 0.16, 0.033, 0)
    tilt(22 if i == 30 else 9, -19, 0)


def folding_cot():
    canvas = surface("Woven wool", (0.008, 0.014, 0.023), (0.108, 0.137, 0.213), 0, 0.94, 194, (0.45, 1, 1))
    bar("Canvas", canvas, (0, 0.109, 0), (1.34, 0.108, 2.57), 0.05)
    for x in (-0.619, 0.619):
        bar("Linen piping", metal("Ivory"), (x, 0.16, 0), (0.012, 0.012, 2.495), 0.004)
    for z in (0.77, 0.86):
        bar("Blanket stripe", metal("Bronze"), (0, 0.159, z), (1.29, 0.012, 0.048), 0.005)
    bar("Linen", metal("Ivory"), (0, 0.243, -0.993), (1.12, 0.231, 0.429), 0.103)
    for s in (-1, 1):
        bar("Side rail", material("Oak"), (0.684 * s, 0.074, 0), (0.066, 0.108, 2.808), 0.019)
        for t in (-1, 1):
            ob = bar("Hinged leg", material("Oak"), (0, -0.232, 1.13 * s + t * 0.057), (1.546, 0.097, 0.098), 0.014)
            ob.rotation_euler.z = t * 0.421
        boss(0, -0.23, 1.28 * s, 0.069, "Bronze")
    tilt(23, -35, 0)


def church_cross():
    turn(
        "Foot",
        material("Oak"),
        [(0.001, -1.15), (0.42, -1.15), (0.423, -1.09), (0.301, -1.02), (0.11, -0.95), (0.069, -0.935)],
    )
    for w, h, y in [(0.174, 1.899, 0), (1.35, 0.179, 0.428)]:
        tablet(0, y, w, h, 0, 0.126, "Gold")
        tablet(0, y, w * 0.64, h * 0.83, 0.067, 0.021, "Highlight")
    boss(0, 0.422, 0.083, 0.132, "Garnet")
    for x, y in [(0, 0.943), (-0.673, 0.422), (0.673, 0.422)]:
        boss(x, y, 0.099, 0.152, "Garnet")
    for j in range(12):
        oval("Gold", 0, -0.88 + j * 0.095, 0.083, 0.039, 0.039, 0.026)
    hoop("Gold", 0.421, -1.109, 0.023)
    tilt(8, -16, 0)


def hourglass():
    glass = glaze("Hourglass", (0.087, 0.425, 0.745))
    for s in (-1, 1):
        turn(
            "End cap", material("Pewter"), [(0.001, 0.84 * s), (0.58, 0.84 * s), (0.58, 0.979 * s), (0.001, 0.979 * s)]
        )
        hoop("Silver", 0.58, 0.892 * s, 0.032)
        turn(
            "Glass bulb",
            glass,
            [
                (0.032, 0),
                (0.06, s * 0.11),
                (0.393, s * 0.49),
                (0.421, 0.618 * s),
                (0.352, s * 0.812),
                (0.13, 0.857 * s),
            ],
        )
        for t in (-1, 1):
            turn("Pillar", metal("Bronze"), [(0.056, -0.864), (0.056, 0.864)], (0.387 * t, 0, 0.387 * s))
    hoop("Gold", 0.057, 0, 0.023)
    tilt(11, 17, 0)


def web():
    paths = []
    for t in np.arange(18) * math.tau / 18:
        paths.append([(0, 0, 0), (math.cos(t), math.sin(t), 0.031)])
    t = np.linspace(0, 25 * math.pi, 1560)
    r = (0.062 + 0.903 * t / t[-1]) * (1 + 0.036 * np.cos(18 * t))
    paths.append(np.column_stack((r * np.cos(t), r * np.sin(t), 0.031 * r)))
    silk = metal("Silver").node_tree.nodes["Principled BSDF"]
    silk.inputs["Emission Color"].default_value = (0.58, 0.66, 0.7, 1)
    silk.inputs["Emission Strength"].default_value = 0.59
    wires("Silk", "Silver", paths, 0.0135)
    for a in range(14):
        k = 227 + a * 91
        oval("Ivory", r[k] * math.cos(t[k]), r[k] * math.sin(t[k]), 0.031 * r[k], 0.018, 0.018, 0.018)
    tilt(11, 0, -14)


def bone():
    turn("Bone", metal("Ivory"), [(0.188, -0.88), (0.091, -0.536), (0.078, 0), (0.091, 0.536), (0.188, 0.88)])
    for s in (-1, 1):
        for t in (-1, 1):
            oval("Ivory", 0.105 * t, 0.881 * s, 0, 0.146, 0.154, 0.155)
    tilt(7, -18, 57)


def build(scene, i, image):
    from blender_market import MARKET

    if i in MARKET:
        MARKET[i](i)
    elif i in (244, 246):
        bell(i)
    elif i in (28, 30, 54):
        illumination(i)
    elif i == 106:
        folding_cot()
    elif i == 231:
        church_cross()
    elif i == 520:
        hourglass()
    elif i == 544:
        web()
    elif i == 549:
        bone()
    elif i in (314, 315, 316, 317):
        guild(i)
    elif i in (341, 343, 345, 348, 357):
        jewel(i)
    elif i in (360, 361, 364):
        scroll(i)
    elif i in (439, 440, 441, 458, 459, 460, 461, 464, 465, 466):
        raw_material(i)
    elif i in FLASKS:
        flask(i)
    elif i in (283, 378, 379, 380, 745):
        tankard(i)
    elif i in (653, 656, 667, 700):
        orb(i)
    elif 413 <= i <= 427 or i in (751, 753):
        book(i)
    else:
        picture(i, image)
    frame(scene)
