"""Model painted heraldry as convex reliefs. Blender arguments: OUT EDGE PAINT.png ..."""

import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blender_sprites import finish, stage, surface


def relief(file: Path):
    image = bpy.data.images.load(str(file))
    image.pack()
    w, h = image.size
    pixels = np.empty(4 * w * h, np.float32)
    image.pixels.foreach_get(pixels)
    pixels = pixels.reshape((h, w, 4))
    # Preserve the open space between leaves, the crown and the supporting figures.
    rows = 344
    cols = round(rows * w / h)
    u, v = np.meshgrid(np.linspace(0, 1, cols), np.linspace(0, 1, rows))
    sample = pixels[np.rint(v * (h - 1)).astype(int), np.rint(u * (w - 1)).astype(int)]
    mask = sample[:, :, 3] > 0.23
    ids = np.arange(mask.size).reshape(mask.shape)
    q = ids[:-1, :-1][mask[:-1, :-1] | mask[1:, :-1] | mask[:-1, 1:] | mask[1:, 1:]]
    quads = np.stack([q, q + 1, q + 1 + cols, q + cols], axis=1)
    brightness = np.sqrt(sample[:, :, :3].mean(axis=2))
    for _ in range(4):
        brightness = (4 * brightness + sum(np.roll(brightness, n, k) for n in (-1, 1) for k in (0, 1))) / 8
    z = 0.102 * (1 - (2 * u - 1) ** 2) + 0.038 * (1 - (2 * v - 1) ** 2) + 0.036 * brightness
    vertices = np.stack([(u - 0.5) * 2 * w / h, 2 * v - 1, z], axis=2).reshape((-1, 3))
    mesh = bpy.data.meshes.new("Embossed field")
    used, local = np.unique(quads.ravel(), return_inverse=True)
    mesh.from_pydata(vertices[used].tolist(), [], local.reshape(-1, 4).tolist())
    coords = np.stack([u, v], axis=2).reshape((-1, 2))
    uv = mesh.uv_layers.new()
    uv.uv.foreach_set("vector", coords[quads].astype(np.float32).ravel())
    mesh.polygons.foreach_set("use_smooth", np.ones(len(quads), dtype=bool))
    ob = bpy.data.objects.new(file.stem, mesh)
    bpy.context.collection.objects.link(ob)
    mat = surface("Chased ornament", (0.1, 0.06, 0.025), (0.9, 0.7, 0.2), 0.19, 0.44, 385)
    tree = mat.node_tree
    shader = tree.nodes["Principled BSDF"]
    paint = tree.nodes.new("ShaderNodeTexImage")
    paint.image = image
    paint.interpolation = "Cubic"
    paint.extension = "EXTEND"
    paint.location = (-850, 630)
    link = tree.links.new
    link(paint.outputs["Color"], shader.inputs["Base Color"])
    link(paint.outputs["Alpha"], shader.inputs["Alpha"])
    # Fine chasing over a coarser stamped relief. Highlights on metal are smoother than the cloth.
    ramp = tree.nodes.get("Color Ramp")
    ramp.color_ramp.elements[0].color = (0.61, 0.61, 0.61, 1)
    ramp.color_ramp.elements[1].color = (0.24, 0.24, 0.24, 1)
    link(paint.outputs["Color"], ramp.inputs[0])
    link(ramp.outputs[0], shader.inputs["Roughness"])
    fine = tree.nodes.get("Bump")
    fine.inputs["Strength"].default_value = 0.36
    fine.inputs["Distance"].default_value = 0.0012
    bump = tree.nodes.new("ShaderNodeBump")
    bump.location = (-175, -390)
    bump.inputs["Strength"].default_value = 0.38
    bump.inputs["Distance"].default_value = 0.006
    link(fine.outputs[0], bump.inputs["Normal"])
    link(paint.outputs["Color"], bump.inputs["Height"])
    link(bump.outputs[0], shader.inputs["Normal"])
    mesh.materials.append(mat)
    bronze = surface("Bronze edge", (0.055, 0.018, 0.006), (0.38, 0.18, 0.05), 0.68, 0.45, 90)
    back = bronze.node_tree
    cutout = back.nodes.new("ShaderNodeTexImage")
    cutout.location = (-550, -480)
    cutout.image = image
    back.links.new(cutout.outputs["Alpha"], back.nodes["Principled BSDF"].inputs["Alpha"])
    mesh.materials.append(bronze)
    smooth = ob.modifiers.new("Ease the casting", "SMOOTH")
    smooth.iterations = 5
    smooth.factor = 0.75
    mod = ob.modifiers.new("Cast backing", "SOLIDIFY")
    mod.thickness = 0.026
    mod.material_offset = 1
    mod.material_offset_rim = 1
    mod.use_quality_normals = True
    return ob, w / h


def board():
    parchment = surface("Vellum", (0.49, 0.28, 0.086), (0.98, 0.84, 0.52), 0, 0.68, 12)
    gold = surface("Gold leaf", (0.3, 0.1, 0.025), (0.98, 0.62, 0.18), 0.69, 0.31, 130)
    red = surface("Garnet", (0.11, 0.002, 0.001), (0.54, 0.018, 0.006), 0.35, 0.21, 20)
    outline = [(-0.74, -1), (0.74, -1), (0.94, -0.8), (0.94, 0.8), (0.74, 1), (-0.74, 1), (-0.94, 0.8), (-0.94, -0.8)]
    for name, m, z, radius in [
        ("Backing", parchment, -0.12, 0),
        ("Gilded margin", gold, -0.10, 0.009),
        ("Tooling", red, -0.099, 0.003),
    ]:
        scale = {"Backing": 1, "Gilded margin": 0.962, "Tooling": 0.939}[name]
        pts = [(x * scale, y * scale, z) for x, y in outline]
        if radius:
            curve = bpy.data.curves.new(name, "CURVE")
            curve.dimensions = "3D"
            curve.bevel_depth = radius
            curve.bevel_resolution = 4
            spline = curve.splines.new("POLY")
            spline.points.add(7)
            for pt, pos in zip(spline.points, pts):
                pt.co = (*pos, 1)
            spline.use_cyclic_u = True
            data = curve
        else:
            data = bpy.data.meshes.new(name)
            data.from_pydata(pts, [], [tuple(range(8))])
        ob = bpy.data.objects.new(name, data)
        bpy.context.collection.objects.link(ob)
        data.materials.append(m)
        if not radius:
            ob.modifiers.new("Board thickness", "SOLIDIFY").thickness = 0.045
            edge = ob.modifiers.new("Burnished edges", "BEVEL")
            edge.width = 0.012
            edge.segments = 4
    for x in (-0.756, 0.756):
        for y in (-0.818, 0.818):
            for r, mat, z in [(0.052, gold, -0.093), (0.034, red, -0.072)]:
                bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=r, location=(x, y, z))
                finish("Cabochon", mat)


def render(dest: Path, edge: int, src: Path):
    city = src.stem.startswith("_STADTWAPPEN_")
    bank = src.stem if city else "_BANNERWAPPEN"
    out = dest / bank
    out.mkdir(parents=True, exist_ok=True)
    s = stage(edge)
    s.camera.data.ortho_scale = 2.1
    ob, ratio = relief(src)
    for i in range(2 if city else 1):
        name = f"{bank}_{i}" if city else src.stem
        if i:
            board()
            ob.scale = (min(0.79 / ratio, 0.81), 0.8, 0.64)
            ob.location.y = -0.041
        elif ratio > 1:
            s.camera.data.ortho_scale = 2.1 * ratio
        s.render.filepath = "//frames/" + name
        bpy.ops.wm.save_as_mainfile(filepath=str(out / (name + ".blend")), compress=True)
        s.render.filepath = str(out / (name + ".png"))
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    directory, size, *assets = sys.argv[sys.argv.index("--") + 1 :]
    for asset in assets:
        render(Path(directory).resolve(), int(size), Path(asset).resolve())
