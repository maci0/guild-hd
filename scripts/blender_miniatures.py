"""Small sculpted signs for actions, council positions and rooms."""

import math

import bpy
import numpy as np
from blender_emblems import cut, line, marker, oval, ring
from blender_inlay import TAU, boss, braid, metal, rose, surround, wires
from blender_sprites import bar, surface, tool
from blender_tokens import lens


def rod(a, b, r=0.073, z=0.16, material="Gold"):
    line(material, [a, b], r, z)
    for x, y in [a, b]:
        oval(material, x, y, z, r, r, r)


def leaf(x, y, length, angle, z=0.235, material="Gold", width=0.235):
    def at(t, d):
        return x + length * t * math.cos(angle) - width * d * math.sin(angle), y + length * t * math.sin(
            angle
        ) + width * d * math.cos(angle)

    cut(
        material,
        [
            at(0, 0),
            at(0.26, -0.83),
            at(0.54, -1),
            at(0.79, -0.65),
            at(1, 0),
            at(0.7, 0.78),
            at(0.38, 1),
            at(0.19, 0.76),
        ],
        z,
    )
    rod(at(-0.21, 0), at(0.89, 0), 0.033, z + 0.059, "Highlight")
    for j in range(4):
        for s in (-1, 1):
            line("Bronze", [at(0.12 + 0.16 * j, 0), at(0.275 + 0.16 * j, s * (0.82 - 0.09 * j))], 0.012, z + 0.054)


def vessel(kind):
    deep = kind == "ink"
    y = -0.609 if deep else -0.206
    x = 0.402 if deep else 0
    r = 0.363 if deep else 0.777
    oval("Oxide" if deep else "Gold", x, y, 0.05, r, r * 0.87, r * 0.55)
    for j in [0, 1]:
        ring("Bronze" if j == 0 else "Highlight", x, y + r * (0.69 + 0.13 * j), r * 0.75, 0.071 * r, 0.272, 0.328)
    oval("Oxide", x, y + r * 0.833, 0.28, r * 0.718, r * 0.213, 0.027)
    rose(x, y, 0.07 + 0.55 * r, r * 0.48, 13)
    boss(x, y, 0.098 + 0.55 * r, r * 0.224, "Cobalt" if deep else "Garnet")


def spyglass():
    for i in range(3):
        x, y = -0.59 + 0.549 * i, 0.47 - 0.43 * i
        r = 0.139 + i * 0.055
        rod((x - 0.25, y + 0.198), (x + 0.27, y - 0.215), r, 0.124, "Bronze")
        for t in [-0.21, 0.16, 0.222]:
            a, b = x + t, y - 0.789 * t
            rod((a - 0.61 * r, b - 0.78 * r), (a + 0.61 * r, b + 0.78 * r), 0.038, 0.141 + r, "Highlight")
        braid((x - 0.125, y + 0.1), (x + 0.107, y - 0.086), 0.044, 0.145 + r, 4)
    boss(0.74, -0.592, 0.424, 0.322, "Cobalt", 16)


def crown():
    p = [
        (-0.8, -0.61),
        (-0.983, 0.493),
        (-0.769, 0.189),
        (-0.554, -0.1),
        (-0.335, 0.134),
        (0, 0.922),
        (0.335, 0.134),
        (0.554, -0.1),
        (0.769, 0.189),
        (0.983, 0.493),
        (0.8, -0.61),
    ]
    cut("Gold", p, 0.1, 0.047)
    line("Highlight", p, 0.022, 0.181, True)
    for s in (-1, 1):
        ring("Bronze", s * 0.38, -0.238, 0.18, 0.032, 0.182)
        boss(s * 0.687, -0.268, 0.191, 0.099, "Cobalt")
        oval("Gold", s * 0.966, 0.533, 0.182, 0.092, 0.097, 0.083)
    bar("Circlet", metal("Bronze"), (0, -0.57, 0.174), (1.724, 0.266, 0.139), 0.047)
    braid((-0.796, -0.57), (0.796, -0.57), 0.108, 0.263, 10)
    boss(0, 0.028, 0.223, 0.279, "Garnet")
    boss(0, 0.885, 0.23, 0.117, "Gold")


def staff():
    ring("Gold", 0, 0.16, 0.496, 0.083, 0.143)
    for x, y in [(-0.8, 0.16), (0.8, 0.16), (0, 0.886), (0, -0.914)]:
        rod((0, 0.16), (x, y), 0.136, 0.171, "Bronze")
        rod((0, 0.16), (x, y), 0.073, 0.288, "Highlight")
        boss(x, y, 0.314, 0.131, "Cobalt")
    boss(0, 0.16, 0.396, 0.237, "Garnet")


def insignia(i):
    if i == 0:
        for j in range(3):
            x, y, z = 0.369 - j * 0.361, 0.32 - j * 0.196, j * 0.19
            p = [
                (x + u, y + v)
                for u, v in [
                    (-0.562, 0.657),
                    (-0.237, 0.699),
                    (0, 0.831),
                    (0.237, 0.699),
                    (0.562, 0.657),
                    (0.497, -0.149),
                    (0.261, -0.557),
                    (0, -0.82),
                    (-0.261, -0.557),
                    (-0.497, -0.149),
                ]
            ]
            cut("Silver", p, z, 0.036)
            line("Highlight", p, 0.024, z + 0.074, True)
        cut("Bronze", [(x + 0.84 * (u - x), y + 0.84 * (v - y)) for u, v in p], z + 0.081)
        for a in [-0.581, 0, 0.581]:
            leaf(x, y - 0.029, 0.467 if a == 0 else 0.343, math.pi / 2 + a, z + 0.143, "Ivory", 0.083)
        boss(x, y - 0.078, z + 0.203, 0.139, "Gold")
    elif i == 1:
        vessel("ink")
        leaf(-0.64, -0.497, 2.118, 0.732, 0.511, "Silver")
    elif i == 2:
        spyglass()
    elif i == 3:
        staff()
    elif i == 4:
        crown()
    elif i == 5:
        for s in (-1, 1):
            for j in range(4):
                rod(
                    (s * (0.56 - 0.135 * j), 0.89 - 0.193 * j),
                    (s * (0.426 - 0.135 * j), 0.699 - 0.193 * j),
                    0.076,
                    0.127,
                    "Silver" if j % 2 else "Bronze",
                )
        boss(0, -0.258, 0.185, 0.66, "Gold", 19)
        rose(0, -0.258, 0.491, 0.29, 9)
    elif i == 6:
        marker(9)
    elif i == 7:
        t = np.linspace(0, TAU * 3, 420)
        for s in [-1, 1]:
            p = np.column_stack(
                (
                    0.608 * np.sin(2 * t) + s * 0.049 * np.sin(t * 22),
                    0.73 * np.cos(3 * t) + s * 0.044 * np.cos(22 * t),
                    0.25 + 0.088 * np.sin(t) + 0.018 * s * np.cos(22 * t),
                )
            )
            wires("Cord", "Garnet" if s < 0 else "Bronze", [p], 0.053, True)
            braid((0.35 * s, -0.22), (0.79 * s, -0.91), 0.12, 0.089, 6)
        boss(0, 0, 0.424, 0.205, "Garnet")
    elif i == 16:
        oval("Cobalt", 0, -0.25, 0, 0.622, 0.613, 0.45)
        for j in [0, 1]:
            ring("Gold", 0, -0.25, 0.622, 0.043, 0.46, 0.2 if j == 0 else 1)
        rod((0, 0.228), (0, 0.96), 0.074, 0.4)
        rod((-0.311, 0.716), (0.311, 0.716), 0.074, 0.4)
        boss(0, 0.716, 0.5, 0.145, "Garnet")
        boss(0, -0.263, 0.503, 0.175, "Gold")
    else:
        raise ValueError(i)


def mask():
    oval("Gold", 0, 0, 0.04, 0.729, 0.98, 0.437)
    for s in (-1, 1):
        oval("Oxide", s * 0.31, 0.187, 0.465, 0.212, 0.167, 0.046)
        line("Bronze", [(0.076 * s, 0.321), (0.327 * s, 0.53), (0.559 * s, 0.433)], 0.066, 0.414)
    oval("Oxide", 0, -0.529, 0.43, 0.224, 0.26, 0.052)
    ring("Bronze", 0, -0.529, 0.226, 0.037, 0.482, 1.16)
    cut("Highlight", [(0, 0.198), (0.11, -0.19), (-0.11, -0.19)], 0.524)
    boss(0, 0.669, 0.387, 0.132, "Cobalt")


def labour(i):
    if i in (0, 2, 12, 14):
        root = tool("_HAMMER" if i in (0, 12) else "_SPITZHACKE")
        root.animation_data_clear()
        root.rotation_euler.z = 0.901
        if i < 12:
            for ob in root.children:
                if ob.data.materials[0].name == "Forged steel":
                    ob.data.materials[0] = metal("Gold")
    elif i in (1, 13):
        lens(metal("Gold"), metal("Oxide"))
    elif i == 3:
        for s in [-1, 1]:
            ring("Gold", s * 0.439, 0, 0.371, 0.089, 0.23, 0.643)
            rod((s * 0.787, 0), (s * 0.923, 0.376), 0.053, 0.156)
            boss(s * 0.804, 0, 0.324, 0.116, "Garnet")
        rod((-0.098, 0), (0.098, 0), 0.045, 0.28)
    elif i == 4:
        spyglass()
    elif i == 5:
        rod((-0.847, 0.832), (0.796, -0.81), 0.081, 0.173)
        rod((0.16, -0.723), (0.71, -0.171), 0.064, 0.233)
        boss(0.793, -0.801, 0.272, 0.115, "Garnet")
        braid((0.443, -0.461), (0.747, -0.777), 0.088, 0.281, 6)
    elif i == 6:
        for x, y in [(1.812, 0.542), (0.542, 1.812)]:
            bar("Gold rim", metal("Gold"), (0, 0, 0.11), (x, y, 0.185), 0.046)
            bar("Enamel", metal("Garnet"), (0, 0, 0.204), (x - 0.187, y - 0.187, 0.085), 0.037)
        boss(0, 0, 0.275, 0.222, "Garnet")
    elif i == 7:
        cut("Gold", [(-0.913, 0.232), (0.913, 0.232), (0.432, -0.68), (-0.432, -0.68)])
        oval("Bronze", 0, 0.238, 0.245, 0.906, 0.279, 0.068)
        ring("Highlight", 0, 0.238, 0.89, 0.061, 0.293, 0.312)
        rod((-0.837, 0.923), (0.065, 0.189), 0.179, 0.349)
        braid((-0.519, -0.468), (0.519, -0.468), 0.071, 0.261, 8)
    elif i in (8, 11, 15):
        # The three action emblems share a silhouette and differ at the lower left.
        contour = [
            (-0.97, 0.77),
            (0.34, 0.393),
            (0.62, 0.278),
            (0.841, 0.025),
            (0.962, -0.338),
            (0.93, -0.563),
            (0.633, -0.575),
            (0.477, -0.198),
            (0.267, 0.026),
            (-0.247, 0.283),
            (-0.971, 0.573),
        ]
        cut("Bronze", contour, 0.115, 0.043)
        line("Gold", contour, 0.035, 0.203, True)
        line("Highlight", [(-0.939, 0.698), (0.289, 0.339), (0.568, 0.199), (0.721, 0.032)], 0.033, 0.216)
        braid((-0.861, 0.62), (0.199, 0.246), 0.058, 0.219, 9)
        boss(0.731, -0.317, 0.229, 0.149, "Garnet")
        boss(0.327, 0.202, 0.232, 0.119, "Gold")
        if i == 8:
            line("Gold", [(-0.84, -0.521), (-0.326, -0.151), (0.327, -0.751), (-0.84, -0.521)], 0.044)
            for x, y in [(-0.84, -0.521), (-0.326, -0.151), (0.327, -0.751)]:
                boss(x, y, 0.298, 0.107, "Garnet")
        if i == 15:
            for k in range(6):
                x = -0.631 if k < 4 else -0.072
                y = -0.806 + (k % 4) * 0.147
                oval("Bronze", x, y, 0.11, 0.321, 0.129, 0.088)
                ring("Gold", x, y, 0.302, 0.026, 0.206, 0.341)
            boss(0.261, -0.773, 0.232, 0.242, "Gold", 14)
    elif i == 9:
        vessel("ink")
        leaf(-0.57, -0.438, 1.57, 1.103, 0.565)
    elif i == 10:
        for x in [-0.653, 0, 0.653]:
            rod((0, 0.741), (x, -0.856), 0.057, 0.032, "Bronze")
        for j in range(5):
            oval("Ivory" if j % 2 else "Garnet", 0, 0.25, 0.137 + j * 0.07, 0.68 - j * 0.122, 0.68 - j * 0.122, 0.096)
        boss(0, 0.25, 0.545, 0.139, "Gold")
    elif i == 16:
        oval("Bronze", 0, 0, 0, 0.914, 0.718, 0.103)
        ring("Gold", 0, 0, 0.914, 0.062, 0.113, 0.782)
        for x, y in [(-0.368, 0.117), (0.353, 0.125), (0, -0.207)]:
            boss(x, y, 0.164, 0.29, "Gold", 12)
    elif i == 17:
        vessel("gold")
    elif i == 18:
        mask()
    elif i == 19:
        oval("Gold", 0, 0.789, 0.207, 0.186, 0.21, 0.146)
        oval("Bronze", 0, 0.21, 0.108, 0.333, 0.366, 0.176)
        boss(0, 0.247, 0.283, 0.221, "Gold")
        for s in [-1, 1]:
            rod((0.361 * s, 0.45), (0.766 * s, -0.174), 0.088)
            rod((0.155 * s, -0.187), (0.34 * s, -0.852), 0.116)
            for x, y in [(0.361, 0.45), (0.34, -0.84), (0.25, -0.542), (0.748, -0.155)]:
                boss(x * s, y, 0.254, 0.106, "Gold")
    elif i == 20:
        rod((-0.492, 0.533), (0.81, -0.883), 0.097)
        cut("Gold", [(-0.763, 0.909), (0.14, 0.309), (-0.299, -0.213), (-0.924, 0.621)])
        braid((-0.667, 0.754), (-0.106, 0.207), 0.113, 0.263, 7)
    elif i == 21:
        cut(
            "Gold",
            [(-0.952, -0.933), (-0.281, 0.702), (0.018, 0.072), (0.934, 0.963), (0.068, -0.677), (-0.258, -0.064)],
            0.15,
            0.029,
        )
        line("Highlight", [(-0.899, -0.884), (-0.277, 0.316), (0.043, -0.287), (0.866, 0.874)], 0.029, 0.206)
    else:
        raise ValueError(i)


def frame(scene, tile=False):
    bpy.context.view_layer.update()
    graph = bpy.context.evaluated_depsgraph_get()
    objects = [o for o in scene.objects if o.type in ("MESH", "CURVE", "FONT")]
    # Curve bounding boxes include unused spline handles. Frame the evaluated surface.
    extents = []
    for ob in objects:
        evaluated = ob.evaluated_get(graph)
        mesh = evaluated.to_mesh()
        coords = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", coords)
        evaluated.to_mesh_clear()
        transform = np.asarray(evaluated.matrix_world)
        points = coords.reshape(-1, 3) @ transform[:2, :3].T + transform[:2, 3]
        extents.extend([points.min(0), points.max(0)])
    bounds = np.asarray(extents)
    lo, hi = bounds.min(0), bounds.max(0)
    assert np.isfinite(bounds).all() and min(hi - lo) > 0
    if tile:
        bpy.ops.object.empty_add(type="PLAIN_AXES")
        parent = bpy.context.object
        for ob in objects:
            if not ob.parent:
                ob.parent = parent
        scale = 1.61 / max(hi - lo)
        parent.scale = (scale,) * 3
        parent.location.xy = -scale * (hi + lo) / 2
        bar(
            "Inlaid tab",
            surface("Slate", (0.016, 0.021, 0.037), (0.125, 0.154, 0.21), 0.28, 0.45, 84),
            (0, 0, -0.126),
            (2, 2, 0.118),
            0.069,
        )
        surround(0.923, 0.923, 0.066, "Silver")
    else:
        scene.camera.location.xy = (lo + hi) / 2
        scene.camera.data.ortho_scale = max(hi - lo) * 1.053


def arch(opening):
    t = np.linspace(0, math.pi, 90)
    path = [(0.744, -0.88)] + [(0.744 * math.cos(a), 0.101 + 0.744 * math.sin(a)) for a in t] + [(-0.744, -0.88)]
    if not opening:
        cut("Oxide", path, 0.01, 0.023)
        for x in np.linspace(-0.601, 0.601, 7):
            rod((x, -0.814), (x, 0.055 + math.sqrt(0.51 - x * x)), 0.07, 0.117, "Bronze")
        boss(0.445, -0.331, 0.226, 0.105, "Gold")
    for scale, m, r in [(1, "Bronze", 0.135), (0.985, "Gold", 0.09), (0.86, "Highlight", 0.02)]:
        line(m, [(x * scale, y) for x, y in path], r, 0.264)
    for a in np.linspace(0, math.pi, 9):
        boss(0.744 * math.cos(a), 0.101 + 0.744 * math.sin(a), 0.358, 0.089, "Gold")
    for s in [-1, 1]:
        for y in [0, -0.793]:
            bar("Plinth", metal("Gold"), (s * 0.744, y, 0.299), (0.413, 0.188, 0.253), 0.032)


def chest(opened):
    bar("Coffer", metal("Bronze"), (0, -0.367, 0), (1.816, 0.873, 0.629), 0.079)
    if opened:
        bar("Lid", metal("Gold"), (0, 0.342, -0.273), (1.841, 1.047, 0.201), 0.092)
        bar("Lining", metal("Oxide"), (0, 0.355, -0.134), (1.563, 0.783, 0.063), 0.031)
        rose(0, 0.373, -0.083, 0.368, 11)
        for x in [-0.61, 0, 0.61]:
            boss(x, 0.039, 0.251, 0.249, "Gold")
    else:
        bar("Arched lid", metal("Gold"), (0, 0.123, 0.073), (1.852, 0.797, 0.548), 0.228)
        braid((-0.797, 0.179), (0.797, 0.179), 0.074, 0.362, 16)
    for x in [-0.591, 0.591]:
        bar("Strap", metal("Highlight"), (x, -0.253, 0.371), (0.138, 1.054, 0.105), 0.044)
        for y in [-0.654, -0.213, 0.149]:
            boss(x, y, 0.42, 0.049, "Bronze")
    braid((-0.853, -0.714), (0.853, -0.714), 0.047, 0.349, 22)
    boss(0, -0.25, 0.392, 0.196, "Garnet")


def room(i):
    if i in (0, 1, 4, 27, 36, 41):
        if i == 0:
            labour(2)
        if i == 1:
            insignia(1)
        if i == 4:
            bar("Pages", metal("Ivory"), (0.078, 0.063, -0.09), (1.095, 1.757, 0.216), 0.054)
            bar("Binding", metal("Bronze"), (0, 0, 0.078), (1.156, 1.77, 0.13), 0.048)
            surround(0.502, 0.807, 0.052, "Gold")
            rose(0, 0, 0.181, 0.427, 14)
            boss(0, 0, 0.22, 0.195, "Cobalt")
            for x in [-0.502, 0.502]:
                for y in [-0.807, 0.807]:
                    boss(x, y, 0.184, 0.045, "Gold")
        if i == 27:
            labour(7)
        if i == 36:
            mask()
        if i == 41:
            vessel("gold")
    elif i == 2:
        for x in [-0.693, 0.693]:
            rod((x, -0.818), (x, 0.242), 0.099, 0.072, "Bronze")
            for y in [-0.728, 0.112]:
                bar("Foot", metal("Gold"), (x, y, 0.179), (0.281, 0.114, 0.174), 0.031)
        cut("Gold", [(-0.901, 0.18), (0.937, 0.18), (0.712, 0.789), (-0.677, 0.789)], 0.197)
        braid((-0.831, 0.293), (0.833, 0.293), 0.059, 0.276, 11)
    elif i == 3:
        for y in [-0.365, 0.037, 0.434]:
            oval("Gold", 0, y, 0.12, 0.784, 0.352, 0.334)
            ring("Bronze", 0, y + 0.074, 0.748, 0.051, 0.456, 0.428)
        oval("Oxide", 0, 0.553, 0.483, 0.656, 0.255, 0.042)
        ring("Highlight", 0, 0.541, 0.652, 0.029, 0.531, 0.397)
    elif i in (5, 6, 16, 25):
        chest(i in (5, 25))
        if i == 16:
            for x in [-0.419, 0.419]:
                boss(x, -0.859, 0.079, 0.128, "Gold")
    elif i in (7, 11, 31):
        arch(i != 7)
        if i == 11:
            rod((-0.183, -0.359), (0.513, -0.847), 0.087, 0.435)
            oval("Gold", -0.213, -0.309, 0.468, 0.239, 0.224, 0.074)
        if i == 31:
            for j in range(3):
                bar(
                    "Step",
                    metal("Gold"),
                    (0, -0.589 - 0.142 * j, 0.402 + 0.08 * j),
                    (1.008 + 0.243 * j, 0.15, 0.18),
                    0.025,
                )
    elif i == 8:
        for x in [-0.667, 0, 0.667]:
            rod((x, 0.17), (x + 0.23, 0.933), 0.121, 0.115, "Gold")
            rod((x, -0.807), (x, 0.016), 0.061, 0.139, "Bronze")
        bar("Seat", metal("Gold"), (0, 0, 0.178), (1.787, 0.313, 0.264), 0.065)
        braid((-0.783, 0), (0.783, 0), 0.084, 0.342, 11)
    elif i in (9, 17):
        cut("Ivory", [(-0.853, -0.798), (0.527, -0.798), (0.527, 0.652), (-0.853, 0.652)])
        for y in [-0.749, 0.614]:
            rod((-0.912, y), (0.592, y), 0.098, 0.291)
        for j in range(5):
            y = 0.343 - 0.172 * j
            line("Bronze", [(-0.621, y), (0.306 - 0.135 * (j % 2), y)], 0.031, 0.267)
        if i == 9:
            rod((-0.243, 0.823), (0.817, -0.287), 0.065, 0.41)
            rod((0.392, -0.356), (0.89, 0.136), 0.062, 0.491)
        else:
            bar("Tablet", metal("Bronze"), (0.57, 0, 0.443), (0.512, 1.783, 0.148), 0.069)
            boss(0.578, 0.692, 0.533, 0.132, "Gold")
    elif i in (10, 20):
        bar("Staved oak", metal("Bronze"), (0, 0, 0), (1.37, 1.58, 0.61), 0.237)
        for x in np.linspace(-0.533, 0.533, 7):
            line("Gold", [(x * (1 - 0.17 * y * y), y) for y in np.linspace(-0.67, 0.67, 54)], 0.017, 0.316)
        for y in [-0.641, -0.407, 0.399, 0.654]:
            bar("Hoop", metal("Gold"), (0, y, 0.334), (1.335 if abs(y) > 0.6 else 1.402, 0.084, 0.098), 0.037)
            for x in [-0.5, 0.5]:
                boss(x, y, 0.384, 0.036, "Bronze")
        oval("Bronze", 0, 0.739, 0.413, 0.632, 0.175, 0.045)
        ring("Highlight", 0, 0.741, 0.626, 0.024, 0.453, 0.268)
        boss(0, 0, 0.346, 0.16, "Gold")
        if i == 10:
            for s in [-1, 1]:
                rod((0.724 * s, -1.089), (-0.213 * s, -0.523), 0.09, 0.593, "Bronze")
    elif i in (12, 30):
        for s in [1, -1] if i == 12 else [1]:
            rod((-0.505 * s, 0.501), (0.834 * s, -0.841), 0.07, 0.12 + 0.098 * s)
            oval("Gold", -0.558 * s, 0.566, 0.179, 0.235, 0.343, 0.106)
            oval("Bronze", -0.558 * s, 0.566, 0.235, 0.167, 0.262, 0.089)
            if i == 30:
                for y in [0.452, 0.602, 0.752]:
                    boss(-0.56, y, 0.325, 0.041, "Gold")
                rod((0.151, -0.596), (0.839, -0.43), 0.037)
    elif i == 13:
        for x, y in [(-0.403, -0.397), (0.512, -0.736)]:
            oval("Gold", x, y, 0.208, 0.315, 0.207, 0.144)
            rod((x + 0.227, y), (x + 0.227, y + 1.291), 0.071)
        for y in [0.851, 0.588]:
            rod((-0.176, y), (0.739, y - 0.339), 0.081)
        boss(0.739, 0.507, 0.26, 0.11, "Garnet")
    elif i == 14:
        leaf(-0.622, -0.435, 1.847, 0.842, 0.144)
        leaf(-0.314, -0.72, 1.543, 0.632, 0.258, "Highlight")
    elif i == 15:
        for s in [-1, 1]:
            x = 0.464 * s
            rod((x, -0.672), (x, 0.073), 0.061)
            oval("Bronze", x, -0.666, 0.174, 0.344, 0.098, 0.122)
            cut("Gold", [(x - 0.361, 0.668), (x + 0.361, 0.668), (x + 0.192, 0.107), (x, -0.009), (x - 0.192, 0.107)])
            oval("Garnet", x, 0.687, 0.209, 0.361, 0.093, 0.052)
            ring("Highlight", x, 0.691, 0.365, 0.031, 0.248, 0.266)
            boss(x, 0.223, 0.277, 0.113, "Garnet")
    elif i == 18:
        marker(9)
    elif i == 19:
        rod((-0.714, 0.664), (0.616, -0.656), 0.087)
        for j in range(3):
            oval("Gold", 0.236 + 0.222 * j, 0.252 + 0.19 * j, 0.179, 0.207, 0.143, 0.127)
        leaf(-0.453, 0.488, 0.847, -0.27, 0.118)
        boss(0.515, -0.534, 0.278, 0.183, "Garnet")
    elif i in (21, 22):
        x = -0.454 if i == 21 else 0.289
        p = [
            (x + u, y)
            for u, y in [(-0.443, 0.618), (0, 0.772), (0.443, 0.618), (0.41, -0.164), (0, -0.721), (-0.41, -0.164)]
        ]
        cut("Bronze", p)
        line("Gold", p, 0.054, 0.254, True)
        boss(x, 0.182, 0.261, 0.294, "Cobalt")
        if i == 21:
            oval("Gold", 0.444, 0.593, 0.149, 0.193, 0.224, 0.153)
            for s in [-1, 1]:
                rod((0.435, 0.242), (0.435 + s * 0.255, -0.663))
        else:
            rod((-0.608, -0.818), (-0.608, 0.893))
            rod((-0.854, 0.526), (-0.354, 0.526))
    elif i == 23:
        for j in range(4):
            for k in range(4 - j):
                x, y = (k - (3 - j) / 2) * 0.348, 0.333 - j * 0.323
                oval("Gold", x, y, 0.15 + j * 0.053, 0.217, 0.197, 0.201)
        for s in [-1, 1]:
            leaf(0, 0.492, 0.719, 0.374 if s > 0 else 2.767, 0.279)
    elif i == 24:
        for x in [-0.383, 0.383]:
            bar("Cellar bottle", metal("Bronze"), (x, -0.242, 0.114), (0.572, 1.235, 0.597), 0.215)
            bar("Neck", metal("Gold"), (x, 0.518, 0.107), (0.252, 0.644, 0.262), 0.088)
            ring("Gold", x, 0.778, 0.168, 0.048, 0.169, 0.314)
            boss(x, -0.241, 0.413, 0.195, "Jade")
    elif i == 26:
        for x in np.linspace(-0.776, 0.776, 5):
            rod((x, -0.851), (x, 0.866), 0.085, 0.11, "Bronze")
        for y in [-0.661, 0.661]:
            bar("Strap", metal("Gold"), (0, y, 0.229), (1.843, 0.184, 0.137), 0.021)
            for x in [-0.778, 0, 0.778]:
                boss(x, y, 0.329, 0.065, "Bronze")
        boss(0, 0, 0.243, 0.265, "Garnet")
    elif i in (28, 32, 38):
        for x in [-0.384, 0.384]:
            rod((x, 0.136), (x, -0.761), 0.097, 0.101)
        cut("Gold", [(-0.592, 0.158), (-0.136, 0.733), (-0.136, 0.942), (0.136, 0.942), (0.136, 0.733), (0.592, 0.158)])
        rod((-0.591, 0.144), (0.591, 0.144))
        braid((-0.426, 0.314), (0.426, 0.314), 0.047, 0.263, 11)
        if i == 32:
            boss(0, -0.224, 0.177, 0.265, "Gold")
        if i == 38:
            line("Gold", [(-0.395, -0.69), (0, -0.855), (0.395, -0.69)], 0.068)
    elif i == 29:
        for x in [-0.558, 0, 0.558]:
            bar("Fluted column", metal("Gold"), (x, 0, 0.117), (0.365, 1.352, 0.374), 0.087)
            for dx in [-0.075, 0.075]:
                rod((x + dx, 0.594), (x + dx, -0.594), 0.024, 0.312, "Bronze")
            for y in [-0.753, 0.753]:
                bar("Capital", metal("Bronze"), (x, y, 0.146), (0.566, 0.211, 0.394), 0.032)
                boss(x, y, 0.342, 0.094, "Gold")
    elif i == 33:
        staff()
    elif i == 34:
        cut(
            "Gold",
            [
                (-0.858, -0.579),
                (-0.564, -0.191),
                (-0.405, 0.474),
                (0, 0.811),
                (0.405, 0.474),
                (0.564, -0.191),
                (0.858, -0.579),
            ],
        )
        oval("Bronze", 0, -0.571, 0.243, 0.834, 0.225, 0.151)
        ring("Highlight", 0, -0.566, 0.83, 0.049, 0.364, 0.264)
        ring("Gold", 0, 0.819, 0.146, 0.052)
        oval("Gold", 0, -0.693, 0.42, 0.172, 0.199, 0.145)
        rose(0, 0.01, 0.265, 0.369, 12)
    elif i == 35:
        bar("Chapel", metal("Gold"), (0, -0.301, 0.02), (1.433, 1.06, 0.289), 0.056)
        cut("Bronze", [(-0.852, 0.149), (0, 0.803), (0.852, 0.149)])
        rod((0, 0.671), (0, 1.11), 0.048)
        rod((-0.155, 0.982), (0.155, 0.982), 0.046)
        for x in [-0.411, 0, 0.411]:
            bar("Window", metal("Oxide"), (x, -0.368, 0.223), (0.227, 0.552, 0.171), 0.084)
            boss(x, -0.199, 0.319, 0.091, "Cobalt")
    elif i == 37:
        for s in (-1, 1):
            rod((-0.624, s * 0.821), (0.624, s * 0.821), 0.102)
            rod((s * 0.497, -0.694), (s * 0.497, 0.694), 0.043, 0.081, "Bronze")
            cut("Highlight", [(-0.402, s * 0.67), (0.402, s * 0.67), (0.042, 0), (-0.042, 0)])
        boss(0, 0.002, 0.255, 0.103, "Garnet")
    elif i == 39:
        for x in [-0.783, 0.783]:
            rod((x * 0.558, -0.169), (x, -0.943), 0.095, 0.062, "Bronze")
        oval("Gold", 0, 0.167, 0.094, 0.786, 0.789, 0.428)
        rose(0, 0.178, 0.553, 0.621, 21)
        boss(0, 0.178, 0.566, 0.37, "Gold")
    elif i == 40:
        oval("Ivory", 0, -0.241, 0.036, 0.635, 0.664, 0.311)
        for x in [-0.263, 0.263]:
            oval("Bronze", x, -0.205, 0.351, 0.099, 0.118, 0.065)
        line("Garnet", [(-0.283, -0.514), (0, -0.634), (0.283, -0.514)], 0.045, 0.337)
        cut("Gold", [(-0.71, 0.155), (0.14, 1.11), (0.692, 0.155)], 0.349)
        boss(0.144, 1.091, 0.472, 0.143, "Garnet")
        braid((-0.514, 0.271), (0.514, 0.271), 0.068, 0.41, 11)
    elif i == 42:
        bar("Carriage", metal("Bronze"), (0, -0.121, 0.027), (1.124, 0.56, 0.148), 0.065)
        for x in [-0.352, 0.352]:
            boss(x, -0.408, 0.178, 0.347, "Gold")
        rod((-0.826, 0.164), (0.746, 0.63), 0.23, 0.154, "Bronze")
        braid((-0.71, 0.201), (0.716, 0.618), 0.122, 0.419, 9)
    else:
        raise ValueError(i)
