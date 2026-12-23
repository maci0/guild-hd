"""Make lit, relief-cut UI panels from the approved full-size paint separations."""

import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blender_inlay import cornice, decorate, shape
from blender_mounts import mounts
from blender_sprites import stage, surface


def profile(src):
    bank = src.parent.name
    if bank in {"_TAETIGKEIT", "_EXTRA_SYMBOLS", "_MOUSE_CURSOR"}:
        return "Gilded miniature", 0.058, 0.46, 0.32, 198, (1, 1, 1)
    if bank in {"_GEBAEUDE_GRUPPEN", "_TRAINING", "_FRIEDHOF_MISC"}:
        return "Painted wood", 0.057, 0.09, 0.58, 223, (1, 1, 1)
    if bank.startswith(("_RAHMEN_", "_CANNON_PANEL_", "_PANEL_EVENTLEISTE")):
        return "Wrought moulding", 0.022, 0.31, 0.4, 156, (0.35, 2.5, 1)
    if (
        bank.startswith(("_TOOL_TIP", "_PERGA_", "_PANEL_KARTE"))
        and bank != "_TOOL_TIP_BIG"
        or bank in {"_PERGAMENT_LADEN", "_PERGAMENT_MB", "_PERGAMENT_KARTE"}
    ):
        return "Pressed leather", 0.011, 0.06, 0.69, 295, (1.2, 1, 1)
    if bank.startswith(("_PANEL_HOLZ", "_PANEL_MAMOR", "_PANEL_STEIN")) or bank in {
        "_LOADSAVE",
        "_TRANSPORT_ICONS",
        "_LAGERSLOTS",
        "_INVENTORY",
    }:
        return "Oiled timber", 0.019, 0.08, 0.46, 93, (0.32, 3.2, 1)
    if bank in {
        "_CHARACTER_RAHMEN_PERGA",
        "_COMBAT_BORDER",
        "_HANDEL_ABBAU",
        "_INFOPANEL_BUTTONS",
        "_MESSAGEFILTER",
        "_METALL_PRODUKTION",
        "_PANEL_MORE_EVENTS",
        "_ROHSTOFF_SUCHEN",
        "_CANNON_BUTTONS",
        "_COMBAT_TAKTIK",
        "_KAMMERN",
    }:
        return "Burnished iron", 0.026, 0.36, 0.39, 172, (1.1, 0.72, 1)
    if bank.startswith(("_BUCH", "_PERGAMENT", "_POKERKARTEN")) or bank == "GroundPlans":
        return "Vellum", 0.006, 0.04, 0.72, 365, (0.65, 1.45, 1)
    if bank in {"_HOLZ_RAHMEN", "_FORM_RAHMEN", "_MAIN_MENU_RAHMEN", "_OPTIONS_RAHMEN"}:
        return "Hand-carved walnut", 0.021, 0.09, 0.43, 63, (0.15, 2.8, 1)
    if bank.startswith(("_SLIDER", "_ZUSTANDSBALKEN", "_BUTTON")):
        return "Enamel and brass", 0.012, 0.26, 0.34, 135, (1, 1, 1)
    if bank == "_BERUFSWAPPEN":
        return "Oak and iron", 0.024, 0.12, 0.59, 62, (0.21, 2.45, 1)
    return "Chased gilt", 0.031, 0.38, 0.31, 185, (1, 1, 1)


def panel(src, image):
    name, depth, metal, rough, scale, grain = profile(src)
    w, h = image.size
    span = np.array([w, h]) / max(w, h)
    if w < h:
        grain = (grain[1], grain[0], 1)
    # Use a low-pass height field for the tooling, with full-resolution paint and bump.
    nx, ny = np.maximum(np.rint(span * 512).astype(int), 12)
    proxy = image.copy()
    proxy.scale(int(nx), int(ny))
    a = np.empty(nx * ny * 4, np.float32)
    proxy.pixels.foreach_get(a)
    bpy.data.images.remove(proxy)
    a = a.reshape(ny, nx, 4)
    height = a[:, :, 3] * (a[:, :, :3] @ np.array([0.26, 0.61, 0.13])) ** 0.68
    for _ in range(5):
        p = np.pad(height, 1, mode="edge")
        height = (height * 4 + p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]) / 8
    # Keep UVs and silhouette fixed, even on the narrowest repeating strips.
    u, v = np.meshgrid(np.linspace(0, 1, nx), np.linspace(0, 1, ny))
    height = shape(src.parent.name, u, v, a, height)
    if name in ("Gilded miniature", "Painted wood"):
        height = 0.65 * height + 0.48 * np.clip((height - 0.04) * 8, 0, 1)
    if not np.isfinite(height).all():
        raise ValueError(f"Invalid relief heights in {src}")
    vertices = np.stack(((u * 2 - 1) * span[0], (v * 2 - 1) * span[1], height * depth), axis=-1)
    mask = np.pad(a[:, :, 3] > 0, 1)
    keep = np.logical_or.reduce([mask[y : y + ny - 1, x : x + nx - 1] for x in range(4) for y in range(4)])
    q = np.arange(nx * ny).reshape(ny, nx)[:-1, :-1][keep]
    quads = np.stack([q, q + 1, q + nx + 1, q + nx], axis=1)
    used, local = np.unique(quads.ravel(), return_inverse=True)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices.reshape(-1, 3)[used].tolist(), [], local.reshape(-1, 4).tolist())
    uv = mesh.uv_layers.new()
    coords = np.stack([u, v], axis=2).reshape(-1, 2)
    uv.uv.foreach_set("vector", coords[quads].astype(np.float32).ravel())
    mesh.polygons.foreach_set("use_smooth", np.ones(len(q), dtype=bool))
    ob = bpy.data.objects.new(src.stem, mesh)
    bpy.context.collection.objects.link(ob)
    mat = surface(name, (0, 0, 0), (1, 1, 1), metal, rough, scale, grain)
    mat.surface_render_method = "BLENDED"
    tree = mat.node_tree
    link = tree.links.new
    shader = tree.nodes["Principled BSDF"]
    paint = tree.nodes.new("ShaderNodeTexImage")
    paint.location = (-1100, 670)
    paint.image = image
    paint.extension = "EXTEND"
    link(paint.outputs["Alpha"], shader.inputs["Alpha"])
    # Patina and variation in polish share the grain in the fine normal map.
    noise = tree.nodes["Noise Texture"]
    ramp = tree.nodes["Color Ramp"]
    for e, c in zip(ramp.color_ramp.elements, (0.68, 1.14) if name == "Hand-carved walnut" else (0.77, 1.16)):
        e.color = (c, c, c, 1)
    mix = tree.nodes.new("ShaderNodeMixRGB")
    mix.location = (-230, 550)
    mix.blend_type = "MULTIPLY"
    mix.inputs[0].default_value = 1
    if src.parent.name == "_EVENTBUTTONS":
        die = tree.nodes.new("ShaderNodeValToRGB")
        die.location = (-720, 740)
        for pos, colour in [(0.09, (0.032, 0.011, 0.003, 1)), (0.139, (0.36, 0.134, 0.026, 1))]:
            e = die.color_ramp.elements.new(pos)
            e.color = colour
        die.color_ramp.elements[0].color = (0.012, 0.007, 0.004, 1)
        die.color_ramp.elements[-1].color = (1, 0.854, 0.42, 1)
        die.color_ramp.elements.new(0.30).color = (0.78, 0.52, 0.172, 1)
        link(paint.outputs["Color"], die.inputs[0])
        link(die.outputs[0], mix.inputs[1])
    elif src.parent.name == "GroundPlans":
        ink = tree.nodes.new("ShaderNodeRGBCurve")
        ink.location = (-720, 720)
        ink.mapping.curves[3].points.new(0.10, 0.038)
        ink.mapping.curves[3].points.new(0.33, 0.36)
        ink.mapping.update()
        link(paint.outputs["Color"], ink.inputs["Color"])
        link(ink.outputs["Color"], mix.inputs[1])
    else:
        link(paint.outputs["Color"], mix.inputs[1])
    link(ramp.outputs[0], mix.inputs[2])
    link(mix.outputs[0], shader.inputs["Base Color"])
    polish = tree.nodes.new("ShaderNodeMapRange")
    polish.location = (-450, -470)
    polish.inputs["To Min"].default_value = rough + 0.2
    polish.inputs["To Max"].default_value = rough - 0.18
    link(noise.outputs["Fac"], polish.inputs["Value"])
    link(polish.outputs[0], shader.inputs["Roughness"])
    fine = tree.nodes["Bump"]
    fine.inputs["Strength"].default_value = 0.33
    fine.inputs["Distance"].default_value = 0.0008
    cut = tree.nodes.new("ShaderNodeBump")
    cut.location = (-160, -220)
    cut.inputs["Strength"].default_value = 0.32
    cut.inputs["Distance"].default_value = depth * 0.23
    link(fine.outputs[0], cut.inputs["Normal"])
    link(paint.outputs["Color"], cut.inputs["Height"])
    link(cut.outputs[0], shader.inputs["Normal"])
    if name == "Gilded miniature":
        # Polish only the raised work, leaving black cursor fields unlit.
        gloss = tree.nodes.new("ShaderNodeMapRange")
        gloss.location = (-465, 940)
        gloss.inputs["From Max"].default_value = 0.22
        gloss.inputs["To Max"].default_value = 0.59
        link(paint.outputs["Color"], gloss.inputs["Value"])
        link(gloss.outputs[0], shader.inputs["Metallic"])
        link(gloss.outputs[0], shader.inputs["Specular IOR Level"])
    mesh.materials.append(mat)
    if name in {"Pressed leather", "Oiled timber", "Burnished iron", "Gilded miniature", "Painted wood"}:
        mounts(src.parent.name, int(src.stem.rsplit("_", 1)[1]), *span, a)
    elif name == "Wrought moulding":
        if src.parent.name != "_RAHMEN_THEMEN":
            cornice(src.parent.name, *span, a)
    else:
        decorate(src, *span)


def render(out, src, edge):
    folder = out / src.parent.name
    folder.mkdir(exist_ok=True, parents=True)
    png = folder / src.name
    blend = png.with_suffix(".blend")
    if png.exists() or blend.exists():
        raise FileExistsError(png)
    scene = stage(edge)
    scene.camera.data.ortho_scale = 2
    scene.eevee.taa_render_samples = 2
    image = bpy.data.images.load(str(src))
    w, h = image.size
    image.pack()
    panel(src, image)
    if edge >= 8192:
        edge = max(edge, w, h)
    scene.render.resolution_x = round(w * edge / max(w, h))
    scene.render.resolution_y = round(h * edge / max(w, h))
    scene.render.filepath = "//frames/" + src.stem
    bpy.ops.wm.save_as_mainfile(filepath=str(blend), compress=True)
    scene.render.filepath = str(png)
    bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    dest, res, *files = sys.argv[sys.argv.index("--") + 1 :]
    for f in files:
        render(Path(dest).resolve(), Path(f).resolve(), int(res))
