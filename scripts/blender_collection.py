"""Render painted miniatures and inventory pieces on the original sprite canvases."""

import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blender_sprites import stage, surface
from collection_manifest import specification


def smooth(values, passes):
    for _ in range(passes):
        p = np.pad(values, 1, mode="edge")
        values = (p[1:-1, :-2] + p[1:-1, 2:] + p[:-2, 1:-1] + p[2:, 1:-1] + 4 * values) / 8
    return values


def cutout(image, portrait):
    """Soften stair steps in the legacy matte, extrapolating colour under the edge."""
    w, h = image.size
    pixels = np.empty(w * h * 4, np.float32)
    image.pixels.foreach_get(pixels)
    rgba = pixels.reshape(h, w, 4)
    alpha = rgba[:, :, 3].copy()
    # Broad smoothing for portraits. Keep thin openwork on the small props.
    soft = smooth(alpha, 65 if portrait else 27)
    if not portrait:
        soft = np.maximum(soft, alpha * 0.54)
    rgba[:, :, 3] = np.clip((soft - 0.46) * 7 + 0.5, 0, 1)
    norm = np.maximum(0.001, smooth(alpha, 12))
    for channel in range(3):
        tone = rgba[:, :, channel]
        fill = smooth(alpha * tone, 12) / norm
        tone[:] = np.clip(np.where(alpha > 0.84, tone + 0.56 * (tone - fill), fill), 0, 1)
    image.pixels.foreach_set(pixels)
    image.pack()


def brushwork(mesh, used, mid, skin):
    """Comb fine strokes along the contours in the underpainting."""
    gy, gx = np.gradient(smooth(mid, 9))
    inv = 1 / np.maximum(0.00001, np.hypot(gx, gy))
    dy, dx = gx * inv, -gy * inv
    y, x = np.indices(mid.shape)
    strokes = np.random.default_rng(1400).normal(size=mid.shape)
    for _ in range(9):
        total = strokes.copy()
        for side in (-1, 1):
            a, b = x + side * dx * 1.8, y + side * dy * 1.8
            i, j = np.clip(a.astype(int), 0, x.shape[1] - 2), np.clip(b.astype(int), 0, y.shape[0] - 2)
            s, t = np.clip(a - i, 0, 1), np.clip(b - j, 0, 1)
            total += (1 - t) * ((1 - s) * strokes[j, i] + s * strokes[j, i + 1]) + t * (
                (1 - s) * strokes[j + 1, i] + s * strokes[j + 1, i + 1]
            )
        strokes = total / 3
    field = mesh.attributes.new("Brushwork", "FLOAT", "POINT")
    strength = (1 - 0.81 * skin) * np.clip(np.hypot(gx, gy) * 65 + 0.4, 0, 1)
    field.data.foreach_set("value", np.clip(0.5 + strokes * strength * 1.05, 0, 1).ravel()[used].astype(np.float32))


def relief(name, image, profile):
    portrait = profile == "portrait"
    w, h = image.size
    span = np.array([w, h]) / max(w, h)
    nx, ny = np.rint(span * (680 if profile == "setting" else 448)).astype(int)
    copy = image.copy()
    copy.scale(int(nx), int(ny))
    data = np.empty(nx * ny * 4, np.float32)
    copy.pixels.foreach_get(data)
    bpy.data.images.remove(copy)
    rgba = data.reshape(ny, nx, 4)
    red, green, blue, alpha = rgba.transpose(2, 0, 1)
    value = np.sqrt(np.maximum(0, 0.25 * red + 0.62 * green + 0.13 * blue))
    wide = smooth(value, 38)
    mid = smooth(value, 5)
    u, v = np.meshgrid(np.linspace(0, 1, nx), np.linspace(0, 1, ny))
    x, y = (2 * u - 1) * span[0], (2 * v - 1) * span[1]
    # Rolled edge on the cutout, with a small bevel on the internal paint boundaries.
    dist = np.pad((alpha > 0.37).astype(np.float32), 1)
    for _ in range(24):
        inside = dist[1:-1, 1:-1]
        inside[:] = np.where(
            inside > 0,
            np.minimum(np.minimum(dist[2:, 1:-1], dist[:-2, 1:-1]), np.minimum(dist[1:-1, 2:], dist[1:-1, :-2])) + 1,
            0,
        )
    edge = smooth(1 - np.exp(-dist[1:-1, 1:-1] / 7.5), 14)
    grain = (1, 1, 1)
    metal, rough, scale = 0.18, 0.53, 164
    z = 0.035 * edge + 0.049 * wide + 0.019 * (mid - wide)
    polish = np.clip(0.8 * mid + 0.65 * (mid - wide), 0, 1)
    if portrait:
        # Convex painted bust with a softer glaze on faces and longer strokes in hair.
        skin = smooth(np.clip((red - blue) * 8, 0, 1) * np.clip((green - 0.037) * 12, 0, 1), 12)
        visible = alpha > 0.65
        cx, cy = x[visible].mean(), y[visible].mean()
        dome = np.exp(-1.25 * ((x - cx) ** 2 * 1.7 + (y - cy) ** 2))
        z = 0.145 * dome + 0.028 * edge + 0.026 * wide + 0.011 * (mid - wide)
        polish = 0.28 + 0.3 * mid + 0.18 * skin
        grain = (1.5, 0.48, 1)
        metal, rough, scale = 0.035, 0.56, 198
    elif profile == "setting":
        z = 0.022 * wide + 0.005 * (mid - wide)
        metal, rough, scale = 0.085, 0.61, 260
    elif profile == "wood":
        grain = (0.22, 1, 1)
        metal, rough, scale = 0.08, 0.56, 185
    elif profile == "metal":
        metal, rough, scale = 0.62, 0.37, 246
    elif profile == "parchment":
        metal, rough, scale = 0.036, 0.68, 286
        z = 0.017 * edge + 0.026 * wide + 0.004 * (mid - wide)
    elif profile == "weave":
        metal, rough, scale = 0.045, 0.69, 228
        grain = (0.84, 1.45, 1)
    elif profile == "jewel":
        metal, rough, scale = 0.39, 0.25, 145
        z = 0.058 * edge + 0.055 * wide + 0.023 * (mid - wide)
    verts = np.stack((x, y, z), axis=-1).reshape(-1, 3)
    mask = np.pad(alpha > 0, 1)
    keep = np.logical_or.reduce([mask[a : a + ny - 1, b : b + nx - 1] for a in range(4) for b in range(4)])
    q = np.arange(nx * ny).reshape(ny, nx)[:-1, :-1][keep]
    faces = np.stack([q, q + 1, q + nx + 1, q + nx], axis=1)
    used, ids = np.unique(faces.ravel(), return_inverse=True)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts[used].tolist(), [], ids.reshape(-1, 4).tolist())
    uv = mesh.uv_layers.new()
    coords = np.stack([u, v], axis=2).reshape(-1, 2)
    uv.uv.foreach_set("vector", coords[faces].astype(np.float32).ravel())
    mesh.polygons.foreach_set("use_smooth", np.ones(len(faces), bool))
    field = mesh.attributes.new("Polish", "FLOAT", "POINT")
    field.data.foreach_set("value", polish.ravel()[used].astype(np.float32))
    if portrait:
        brushwork(mesh, used, mid, skin)
    ob = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(ob)
    mat = surface(profile.title(), (0.57, 0.47, 0.35), (1, 0.97, 0.93), metal, rough, scale, grain)
    mesh.materials.append(mat)
    mat.surface_render_method = "BLENDED"
    tree = mat.node_tree
    shader = tree.nodes["Principled BSDF"]
    link = tree.links.new

    def node(kind, x, y):
        n = tree.nodes.new("ShaderNode" + kind)
        n.location = (x, y)
        return n

    paint = node("TexImage", -1280, 760)
    paint.image = image
    paint.extension = "EXTEND"
    paint.interpolation = "Cubic"
    link(paint.outputs["Alpha"], shader.inputs["Alpha"])
    pigment = node("MixRGB", -355, 626)
    pigment.blend_type = "MULTIPLY"
    pigment.inputs[0].default_value = 0.29
    link(paint.outputs["Color"], pigment.inputs[1])
    link(tree.nodes["Color Ramp"].outputs[0], pigment.inputs[2])
    link(pigment.outputs[0], shader.inputs["Base Color"])
    link(pigment.outputs[0], shader.inputs["Emission Color"])
    shader.inputs["Emission Strength"].default_value = 0.24 if portrait else 0.16
    shader.inputs["Coat Weight"].default_value = 0.08 if portrait else 0.14
    shader.inputs["Coat Roughness"].default_value = 0.37
    attr = node("Attribute", -920, -420)
    attr.attribute_name = "Polish"
    wear = node("MapRange", -620, -403)
    wear.inputs["To Min"].default_value = rough + 0.17
    wear.inputs["To Max"].default_value = max(0.09, rough - 0.24)
    link(attr.outputs["Fac"], wear.inputs["Value"])
    link(wear.outputs[0], shader.inputs["Roughness"])
    burnish = node("Math", -450, -726)
    burnish.operation = "MULTIPLY"
    burnish.inputs[1].default_value = metal
    link(attr.outputs["Fac"], burnish.inputs[0])
    link(burnish.outputs[0], shader.inputs["Metallic"])
    fine = tree.nodes["Bump"]
    fine.inputs["Strength"].default_value = 0.31
    fine.inputs["Distance"].default_value = 0.00088 if portrait else 0.00142
    # Relief at thread and tool scale, in object space so the pitch survives a resize.
    if profile in {"metal", "wood", "weave", "parchment", "jewel"}:
        coords = tree.nodes["Texture Coordinate"].outputs["Object"]

        def wave(axis, freq, distortion):
            w = node("TexWave", -1410, -630 if axis == "X" else -1010)
            w.bands_direction = axis
            w.inputs["Scale"].default_value = freq
            w.inputs["Distortion"].default_value = distortion
            w.inputs["Detail Scale"].default_value = 0.94 if profile == "wood" else 4.8
            link(coords, w.inputs["Vector"])
            return w.outputs["Fac"]

        if profile == "weave":
            threads = node("Math", -1040, -735)
            threads.operation = "MAXIMUM"
            link(wave("X", 122, 0.68), threads.inputs[0])
            link(wave("Y", 141, 0.57), threads.inputs[1])
            pattern = threads.outputs[0]
        elif profile in {"metal", "jewel"}:
            dimples = node("TexVoronoi", -1380, -630)
            dimples.voronoi_dimensions = "3D"
            dimples.inputs["Scale"].default_value = 92 if profile == "metal" else 183
            link(coords, dimples.inputs["Vector"])
            pattern = dimples.outputs["Distance"]
        else:
            pattern = wave("Y", 34, 14) if profile == "wood" else wave("X", 95, 2.1)
        detail = node("MixRGB", -656, -124)
        detail.inputs[0].default_value = {"metal": 0.48, "jewel": 0.21, "wood": 0.46, "parchment": 0.26, "weave": 0.63}[
            profile
        ]
        link(tree.nodes["Noise Texture"].outputs["Fac"], detail.inputs[1])
        link(pattern, detail.inputs[2])
        link(detail.outputs[0], fine.inputs["Height"])
        fine.inputs["Distance"].default_value = 0.0026 if profile != "jewel" else 0.0015
    tooling = node("Bump", -189, -335)
    tooling.inputs["Strength"].default_value = 0.25
    tooling.inputs["Distance"].default_value = 0.006 if portrait else 0.012
    link(fine.outputs[0], tooling.inputs["Normal"])
    link(paint.outputs["Color"], tooling.inputs["Height"])
    if portrait:
        stroke = node("Attribute", -655, -970)
        stroke.attribute_name = "Brushwork"
        colour = node("MixRGB", -142, 840)
        colour.blend_type = "OVERLAY"
        colour.inputs[0].default_value = 0.57
        link(pigment.outputs[0], colour.inputs[1])
        link(stroke.outputs["Fac"], colour.inputs[2])
        link(colour.outputs[0], shader.inputs["Base Color"])
        impasto = node("Bump", -144, -739)
        impasto.inputs["Strength"].default_value = 0.42
        impasto.inputs["Distance"].default_value = 0.0115
        link(stroke.outputs["Fac"], impasto.inputs["Height"])
        link(tooling.outputs[0], impasto.inputs["Normal"])
        link(impasto.outputs[0], shader.inputs["Normal"])
    else:
        link(tooling.outputs[0], shader.inputs["Normal"])


def prop(scene, model, azimuth, elevation):
    """Frame the source model from the matching inventory angle."""
    from blender_town import ROOT, aim, carve, finish, vertices
    from mathutils import Vector

    bpy.ops.import_scene.gltf(filepath=str((ROOT / model).resolve()), import_pack_images=True)
    meshes = [o for o in scene.objects if o.type == "MESH"]
    cloud = np.concatenate(list(vertices(meshes)))
    centre = (cloud.min(0) + cloud.max(0)) * 0.5
    scale = np.ptp(cloud, axis=0).max()
    for ob in meshes:
        ob.location = Vector((np.asarray(ob.location) - centre) * 2 / scale)
        ob.scale *= 2 / scale
    bpy.context.view_layer.update()
    for ob in meshes:
        carve(ob, scale)
    for mat in bpy.data.materials:
        finish(mat, scale)
        if mat.node_tree:
            for node in mat.node_tree.nodes:
                if node.label == "Street / atlas":
                    node.inputs[0].default_value = 0
            mat.node_tree.animation_data_clear()
    bpy.ops.object.light_add(type="AREA", location=(0, 0, 0))
    fill = bpy.context.object
    fill.name = "Front fill"
    fill.data.energy = 140
    fill.data.size = 4
    scene.frame_end = 1
    aim(scene.camera, np.concatenate(list(vertices(meshes))), float(azimuth), float(elevation), 1)
    scene.frame_set(1)
    fill.location = scene.camera.location * 0.62
    fill.rotation_euler = scene.camera.rotation_euler
    assert all(im.packed_file for im in bpy.data.images if im.source == "FILE")


def render(ref, out, edge, path, profile, *params):
    if profile in {"mesh", "solid"}:
        from blender_inventory import build as build_inventory

        return build_inventory(ref, out, "\t".join((str(path), profile, *params)), edge)
    frame = out / path
    frame.parent.mkdir(exist_ok=True, parents=True)
    blend = frame.with_suffix(".blend")
    if frame.exists() or blend.exists():
        raise FileExistsError(frame)
    scene = stage(edge)
    scene.camera.data.ortho_scale = 2
    scene.eevee.taa_render_samples = 2
    scene.render.image_settings.compression = 12
    scene.world.color = (0.59, 0.59, 0.61)
    for light in bpy.data.lights:
        light.color = [0.6 + 0.4 * k for k in light.color]
    if profile == "prop":
        prop(scene, *params)
    elif profile == "model":
        from blender_workshop import build

        image = bpy.data.images.load(str(ref / path))
        image.pack()
        build(scene, int(params[0]), image)
    else:
        image = bpy.data.images.load(str(ref / path))
        w, h = image.size
        if profile == "setting":
            image.pack()
        else:
            cutout(image, profile == "portrait")
        relief(path.stem, image, profile)
        if profile == "setting":
            from blender_backdrops import fittings

            fittings(int(params[0]))
        scene.render.resolution_x = round(w * edge / max(w, h))
        scene.render.resolution_y = round(h * edge / max(w, h))
    scene.render.filepath = "//frames/" + path.name
    bpy.ops.wm.save_as_mainfile(filepath=str(blend), compress=True)
    scene.render.filepath = str(frame)
    bpy.ops.render.render(write_still=True)
    print("READY", path, flush=True)


if __name__ == "__main__":
    source, output, res, manifest = sys.argv[sys.argv.index("--") + 1 :]
    for line in Path(manifest).read_text().splitlines():
        rel, style, parameters = specification(line)
        render(Path(source).resolve(), Path(output).resolve(), int(res), rel, style, *parameters)
