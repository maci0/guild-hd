"""Paired façade and cartographic renders of the supplied HD buildings."""

import csv
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blender_sprites import finish as edged
from blender_sprites import stage, surface

ROOT = Path("hd/resources/objects")


def key(socket):
    for i in (0, 1):
        socket.default_value = i
        socket.keyframe_insert(data_path="default_value", frame=i + 1)


def finish(mat, scale):
    tree = mat.node_tree
    bsdf = next((node for node in tree.nodes if node.type == "BSDF_PRINCIPLED"), None)
    if not bsdf or not bsdf.inputs["Base Color"].is_linked:
        return
    name = mat.name.lower()
    source = bsdf.inputs["Base Color"].links[0].from_socket
    link = tree.links.new

    def node(kind, x, y):
        n = tree.nodes.new("ShaderNode" + kind)
        n.location = (bsdf.location.x + x, bsdf.location.y + y)
        return n

    coords = node("TexCoord", -1320, -1000)
    grain = node("VectorMath", -1130, -1000)
    grain.operation = "MULTIPLY"
    wood = name.startswith(("hz_", "holz"))
    grain.inputs[1].default_value = (1, 1, 0.17) if wood else (1, 1, 1)
    link(coords.outputs["Object"], grain.inputs[0])
    noise = node("TexNoise", -920, -1000)
    noise.inputs["Scale"].default_value = (167 if wood else 315) / scale
    noise.inputs["Detail"].default_value = 5
    link(grain.outputs[0], noise.inputs[0])
    bump = node("Bump", -410, -986)
    bump.inputs["Strength"].default_value = 0.32
    bump.inputs["Distance"].default_value = 0.00065 * scale
    link(noise.outputs["Fac"], bump.inputs["Height"])
    if bsdf.inputs["Normal"].is_linked:
        link(bsdf.inputs["Normal"].links[0].from_socket, bump.inputs["Normal"])
    relief = node("Bump", -204, -986)
    relief.inputs["Distance"].default_value = 0.00078 * scale
    relief.inputs["Strength"].default_value = 0.48
    link(source, relief.inputs["Height"])
    link(bump.outputs[0], relief.inputs["Normal"])
    link(relief.outputs[0], bsdf.inputs["Normal"])
    if not bsdf.inputs["Roughness"].is_linked:
        polish = node("MapRange", -635, -1088)
        polish.inputs["To Min"].default_value = 0.42 if wood else 0.62
        polish.inputs["To Max"].default_value = 0.92
        link(noise.outputs["Fac"], polish.inputs[0])
        link(polish.outputs[0], bsdf.inputs["Roughness"])
    ink = node("ValToRGB", -570, 525)
    ramp = ink.color_ramp
    ramp.elements[0].color = (0.012, 0.005, 0.002, 1)
    ramp.elements[1].color = (1, 0.846, 0.486, 1)
    ramp.elements.new(0.095).color = (0.162, 0.081, 0.038, 1)
    ramp.elements.new(0.29).color = (0.73, 0.474, 0.219, 1)
    link(source, ink.inputs[0])
    mix = node("MixRGB", -264, 523)
    mix.label = "Street / atlas"
    link(source, mix.inputs[1])
    link(ink.outputs[0], mix.inputs[2])
    key(mix.inputs[0])
    link(mix.outputs[0], bsdf.inputs["Base Color"])


def carve(ob, scale):
    """Subdivide planar walls and lift tile courses, stone and half-timber work."""
    mesh = ob.data
    if not mesh.uv_layers.active or len(mesh.polygons) > 160000:
        return
    sub = ob.modifiers.new("Detail grid", "SUBSURF")
    sub.subdivision_type = "SIMPLE"
    sub.uv_smooth = "NONE"
    sub.levels = sub.render_levels = max(1, min(5, round(math.log(210000 / len(mesh.polygons), 4))))
    bpy.context.view_layer.objects.active = ob
    bpy.ops.object.modifier_apply(modifier=sub.name)
    mesh = ob.data

    def read(elements, attr, n, dtype=np.float32):
        a = np.empty(n * len(elements), dtype=dtype)
        elements.foreach_get(attr, a)
        return a.reshape(-1, n) if n > 1 else a

    ids = read(mesh.loops, "vertex_index", 1, np.int32)
    uv = read(mesh.uv_layers.active.uv, "vector", 2)
    indices = np.repeat(
        read(mesh.polygons, "material_index", 1, np.int32), read(mesh.polygons, "loop_total", 1, np.int32)
    )
    delta = np.zeros(len(ids))
    for i, mat in enumerate(mesh.materials):
        if not mat or not mat.node_tree or not mat.name.lower().startswith(("dc_", "sf_", "hz_", "st_")):
            continue
        shader = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if not shader or not shader.inputs["Base Color"].is_linked:
            continue
        tex = shader.inputs["Base Color"].links[0].from_node
        if tex.type != "TEX_IMAGE" or tex.image is None:
            continue
        sample = tex.image.copy()
        sample.scale(384, 384)
        rgba = np.empty(384 * 384 * 4, np.float32)
        sample.pixels.foreach_get(rgba)
        bpy.data.images.remove(sample)
        tone = np.sqrt(np.clip(rgba.reshape(384, 384, 4)[:, :, :3].mean(2), 0, 1))
        x, y = ((uv[indices == i] % 1) * 384).astype(int).T % 384
        delta[indices == i] = np.clip(tone[y, x] - np.median(tone), -0.25, 0.25)
    if not delta.any():
        return
    # Keep UV seams closed by averaging the displacements at coincident vertices.
    xyz = read(mesh.vertices, "co", 3)
    normal = read(mesh.vertices, "normal", 3)
    _, group = np.unique(np.round(xyz / scale, 6), axis=0, return_inverse=True)
    inverse = group.ravel()[ids]
    shifts = np.column_stack([np.bincount(inverse, delta * n) for n in normal[ids].T])
    shifts = shifts / np.maximum(1, np.bincount(inverse))[:, None]
    xyz += (scale * 0.005) * shifts[group.ravel()]
    assert np.isfinite(xyz).all()
    mesh.vertices.foreach_set("co", xyz.ravel())
    mesh.update()


def vertices(objects):
    for ob in objects:
        v = np.empty(len(ob.data.vertices) * 3, np.float32)
        ob.data.vertices.foreach_get("co", v)
        m = np.asarray(ob.matrix_world)
        yield v.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]


def aim(camera, points, azimuth, elevation, frame):
    a, e = map(math.radians, (azimuth, elevation))
    direction = Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)))
    rotation = (-direction).to_track_quat("-Z", "Y")
    local = points @ np.asarray(rotation.to_matrix())
    lo, hi = local.min(0), local.max(0)
    centre = rotation @ Vector((lo + hi) * 0.5)
    camera.location = centre + direction * 6
    camera.rotation_euler = rotation.to_euler()
    camera.data.ortho_scale = max((hi - lo)[:2]) * 1.052
    camera.keyframe_insert(data_path="location", frame=frame)
    camera.keyframe_insert(data_path="rotation_euler", frame=frame)
    camera.data.keyframe_insert(data_path="ortho_scale", frame=frame)


def landscape(i, radius):
    """Lay small courses of setts or scatter curved blades along the verge."""
    rng = np.random.default_rng(i)
    verts, faces = [], []
    if i == 29:
        mat = surface("Worn limestone", (0.072, 0.05, 0.038), (0.43, 0.371, 0.29), 0, 0.88, 0.21)
        for row in range(-18, 19):
            for col in range(-12, 13):
                x, y = 18 * col + 9 * (row % 2), 11 * row
                if math.hypot(x, y) > radius - 9:
                    continue
                start = len(verts)
                for z, size in [(-1, 1), (rng.uniform(0.65, 1.62), 0.97)]:
                    for dx, dy in [(-8, -5), (8, -5), (8, 5), (-8, 5)]:
                        verts.append(
                            (x + dx * size + rng.uniform(-0.5, 0.5), y + dy * size + rng.uniform(-0.35, 0.35), z)
                        )
                faces.append(tuple(range(start + 4, start + 8)))
                for k in range(4):
                    a, b = start + k, start + (k + 1) % 4
                    faces.append((a, b, b + 4, a + 4))
    else:
        mat = surface("Verge", (0.018, 0.027, 0.004), (0.305, 0.346, 0.065), 0, 0.82, 0.09)
        for _ in range(380):
            az = rng.uniform(0, math.tau)
            r = radius * rng.uniform(0.63, 0.96)
            if math.sin(az) < -0.72:
                continue
            for _ in range(18):
                x = r * math.cos(az) + rng.normal() * 3
                y = r * math.sin(az) + rng.normal() * 3
                a = rng.uniform(0, math.tau)
                u, v = math.cos(a), math.sin(a)
                h = rng.uniform(3, 13)
                s = len(verts)
                verts.extend(
                    [
                        (x - v * 0.6, y + u * 0.6, 0),
                        (x + v * 0.6, y - u * 0.6, 0),
                        (x + u * 2 + v * 0.38, y + v * 2 - u * 0.38, h * 0.65),
                        (x + u * 2 - v * 0.38, y + v * 2 + u * 0.38, h * 0.65),
                        (x + u * 6, y + v * 6, h),
                    ]
                )
                faces.extend([(s, s + 1, s + 2, s + 3), (s + 3, s + 2, s + 4)])
    mesh = bpy.data.meshes.new(mat.name)
    mesh.from_pydata(verts, [], faces)
    mesh.materials.append(mat)
    ob = bpy.data.objects.new(mat.name, mesh)
    bpy.context.scene.collection.objects.link(ob)
    if i == 29:
        mod = ob.modifiers.new("Worn corners", "BEVEL")
        mod.width = 0.68
        mod.segments = 3
    return ob


def street_only(ob):
    ob["scenery"] = True
    ob["street"] = True
    for frame in (1, 2):
        ob.hide_render = frame == 2
        ob.keyframe_insert(data_path="hide_render", frame=frame)
    ob.hide_render = False


def assemble(i, model):
    """Group freestanding pieces in model units using the two original cells as references."""
    library = {}

    def load(path):
        if path in library:
            copies = []
            for template in library[path]:
                ob = template.copy()
                bpy.context.scene.collection.objects.link(ob)
                copies.append(ob)
            return copies
        bpy.ops.import_scene.gltf(filepath=str((ROOT / path).resolve()), import_pack_images=True)
        objects = [o for o in bpy.context.selected_objects if o.type == "MESH"]
        assert objects and all(o.parent is None for o in objects)
        library[path] = [ob.copy() for ob in objects]
        return objects

    def place(path, size, x, y, angle=0, z=0):
        objects = load(path)
        pts = np.concatenate(list(vertices(objects)))
        base = (pts.max(0) + pts.min(0)) * 0.5
        base[2] = pts[:, 2].min()
        ratio = size / np.ptp(pts, axis=0).max()
        turn = Matrix.Rotation(math.radians(angle), 4, "Z")
        for ob in objects:
            ob.matrix_world = (
                Matrix.Translation((x, y, z))
                @ turn
                @ Matrix.Scale(ratio, 4)
                @ Matrix.Translation(-Vector(base))
                @ ob.matrix_world
            )
            ob["scenery"] = True

    def plot(radius, height=9, sides=40):
        bpy.ops.mesh.primitive_cylinder_add(vertices=sides, radius=radius, depth=height, location=(0, 0, -height / 2))
        soil = surface("Lichen and scree", (0.037, 0.022, 0.011), (0.31, 0.242, 0.089), 0, 0.92, 0.074)
        ground = edged("Yard", soil, 3)
        if sides == 4:
            ground.rotation_euler.z = math.pi / 4
        street_only(ground)
        if i != 39:
            street_only(landscape(i, radius))

    def pine(x, y, size, turn):
        place("Vegetation/Tannen/vg_TANNE_STAMM_13M.glb", size * 0.86, x, y, turn)
        place("Vegetation/Tannen/vg_TANNE_KRONE_13M_GRUEN.glb", size * 0.88, x, y, turn, size * 0.12)

    if i == 29:
        plot(211)
        for j, prop in enumerate(
            ["ub_KISTE_B", "ob_WEINFASS", "ub_SACK_GESCHLOSSEN", "ub_KISTE_C", "ub_SACK_GEOEFFNET"]
        ):
            place(
                f"Accessoires/Kisten_usw/{prop}.glb", 32 + (j % 3) * 4, (-1) ** j * (80 - j * 3), -114 + 36 * j, j * 82
            )
        for side in (-1, 1):
            place(model, 153, side * 123, -37, side * 87)
            place(Path(model).with_name("ob_MARKTSTAND_PLANE.glb"), 124, side * 68, 99, -side * 8)
    elif 78 <= i <= 80:
        plot(228)
        place(model, 155, 113, -65, 48)
        if i == 78:
            pine(-102, 95, 170, 23)
            pine(-15, 128, 129, 75)
        else:
            place(Path(model).with_name("gb_ZIRKUSZELT.glb"), 198, 25, 87)
        if i == 80:
            place(Path(model).with_name("gb_ZIGEUNERWAGEN.glb"), 143, -133, -49, -61)
        else:
            pine(-160, 6, 102, -35)
        for k in range(8):
            a = k * math.pi / 4
            place("Accessoires/Felsen/Felsen_13.glb", 15, 22 * math.cos(a) - 30, 22 * math.sin(a) - 58, k * 17)
        for k in [-42, 30]:
            bpy.ops.mesh.primitive_cylinder_add(
                vertices=24,
                radius=6,
                depth=46,
                location=(-30, -58, 8 if k < 0 else 19),
                rotation=(0, math.pi / 2, math.radians(k)),
            )
            edged(
                "Hearth log",
                surface("Charred elm", (0.013, 0.006, 0.002), (0.18, 0.059, 0.018), 0, 0.85, 0.42, (1, 1, 0.12)),
                0.9,
            )["scenery"] = True
    else:
        load(model)
    if i == 71:
        for wing in ["LINKS", "RECHTS"]:
            load(Path(model).with_name(f"gb_TOR_GROSS_{wing}.glb"))
        place("Gebaeude/ob_Marktplatz/ob_KRAN.glb", 178, -65, -112, 14)
    if i in (72, 73, 74):
        plot(357, 10, 4)
        for x in (-163, -55):
            for y in (-145, -34):
                place("_Addon/Friedhof/ob_GRAEBER_KLEIN.glb", 89, x, y, 90)
    if i == 30:
        plot(245)
        for k, (x, y) in enumerate([(-159, 0), (-150, 113), (-65, 164), (45, 162), (133, 120), (163, 30), (165, -75)]):
            pine(x, y, 214 + (k * 31) % 81, k * 42)
    if i in (31, 32):
        plot(213)
        for k, (x, y) in enumerate([(-133, 9), (-121, 125), (12, 129), (125, 122), (134, -3)]):
            place("Accessoires/Felsen/Felsen_13.glb", 132 + (k * 41) % 95, x, y, k * 58, -12)
    if i == 39:
        plot(273, 105)
        for k in range(11):
            a = k * math.pi * 2 / 11
            place(
                "Accessoires/Felsen/Felsen_13.glb",
                144 + k * 7,
                257 * math.cos(a) - 48,
                145 * math.sin(a) + 50,
                k * 38,
                -92,
            )
    if i == 75:
        place("_Addon/Gebaeude/gb_Domizil/gb_Landsitz_Treppe.glb", 262, 0, 62, 0)
    for templates in library.values():
        for template in templates:
            bpy.data.objects.remove(template)
    bpy.context.view_layer.update()


def render(out, row, edge):
    i = int(row["slot"])
    blend = out / f"{i}.blend"
    paths = [out / f"{i}-{bank}.png" for bank in ("GEB", "MAP")]
    for p in [blend, *paths]:
        if p.exists():
            raise FileExistsError(p)
    scene = stage(edge)
    scene.world.color = (0.49, 0.47, 0.46)
    scene.frame_end = 2
    scene.eevee.taa_render_samples = 3
    assemble(i, row["model"])
    meshes = [o for o in scene.objects if o.type == "MESH"]
    pts = np.concatenate(list(vertices(meshes)))
    centre = (pts.max(0) + pts.min(0)) * 0.5
    scale = np.ptp(pts, axis=0).max()
    assert np.isfinite(pts).all() and scale > 0
    for ob in meshes:
        ob.scale *= 2 / scale
        ob.location = Vector((np.asarray(ob.location) - centre) * 2 / scale)
    bpy.context.view_layer.update()
    for ob in meshes:
        if not ob.get("scenery"):
            carve(ob, scale)
    for mat in bpy.data.materials:
        finish(mat, scale)
    points = np.concatenate(list(vertices(meshes)))
    for frame, prefix in [(1, ""), (2, "map_")]:
        if frame == 2 and any(ob.get("street") for ob in meshes):
            points = np.concatenate(list(vertices([ob for ob in meshes if not ob.get("street")])))
        aim(scene.camera, points, float(row[prefix + "azimuth"]), float(row[prefix + "elevation"]), frame)
    scene.frame_set(1)
    scene.render.filepath = f"//views/{i}-"
    assert all(im.packed_file for im in bpy.data.images if im.source == "FILE")
    bpy.ops.wm.save_as_mainfile(filepath=str(blend), compress=True)
    for frame, path in enumerate(paths, 1):
        scene.frame_set(frame)
        scene.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    dest, res, *slots = sys.argv[sys.argv.index("--") + 1 :]
    output = Path(dest).resolve()
    output.mkdir(exist_ok=True, parents=True)
    with Path(__file__).with_name("town.tsv").open() as f:
        rows = {row["slot"]: row for row in csv.DictReader(f, delimiter="\t")}
    for slot in slots or rows:
        render(output, rows[slot], int(res))
