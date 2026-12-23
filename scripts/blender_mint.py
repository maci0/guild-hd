"""Strike the currency icons from the previous Ultra dies, in Blender."""

import math
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blender_sprites import stage, surface

# A_Obj.dat via extract.py's AObjConverter, checked against the OBJ sheets.
# The slot for 75 contains the common red cross in this edition.
COINS = [*range(61, 75), 76]


def strike(src, index):
    # The earlier enlargement smeared the bands on the worn gold dies.
    # Sample the decoded originals directly for those fields.
    worn = index in (64, 67, 71, 72, 73, 74, 76)
    if worn:
        src = Path("original/gfx/GILDE_ADD_ON_ENGLISH") / src.parent.name / src.name
    die = bpy.data.images.load(str(src.resolve()))
    w, h = die.size
    pixels = np.empty(w * h * 4, np.float32)
    die.pixels.foreach_get(pixels)
    data = pixels.reshape(h, w, 4)
    tone = np.sqrt(data[:, :, :3] @ np.array([0.32, 0.56, 0.12]))
    lo, hi = np.percentile(tone[data[:, :, 3] > 0.95], [7, 94])
    tone = np.clip((tone - lo) / (hi - lo), 0, 1)
    if worn:
        # Smooth the field before sampling normals so the 48px grid never
        # becomes a grid of flat facets across the metal.
        tone = tone.repeat(6, axis=0).repeat(6, axis=1)
        h, w = tone.shape
    for _ in range(23 if worn else 5):
        p = np.pad(tone, 1, mode="edge")
        tone = (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, 2:] + p[1:-1, :-2] + 4 * tone) / 8
    bpy.data.images.remove(die)
    rng = np.random.default_rng(index)
    # Continuous radial surface, including the turned edge and underside.
    n = 1536
    a = np.arange(n) * math.tau / n
    r = np.r_[np.linspace(0.0001, 0.988, 512), 0.997, 1, 1, 0.993, 0.94, 0.0001][:, None]
    wobble = sum(rng.uniform(0.002, 0.006) * np.sin(k * a + rng.uniform(0, math.tau)) for k in range(2, 9))
    x, y = r * (1 + wobble) * np.array([np.cos(a), np.sin(a)])[:, None, :]

    def sample(u, v):
        ix = np.minimum(u.astype(int), w - 2)
        iy = np.minimum(v.astype(int), h - 2)
        dx, dy = u - ix, v - iy
        return (1 - dy) * ((1 - dx) * tone[iy, ix] + dx * tone[iy, ix + 1]) + dy * (
            (1 - dx) * tone[iy + 1, ix] + dx * tone[iy + 1, ix + 1]
        )

    height = sample((np.clip(x * 1.05, -1, 1) + 1) * (w - 1) * 0.5, (np.clip(y * 1.05, -1, 1) + 1) * (h - 1) * 0.5)
    amount = np.clip((0.94 - r) / 0.034, 0, 1)
    relief = (height - 0.48) * amount
    if worn:
        # Incised border between the outer legend and the central device.
        border = {64: 0.699, 67: 0.712, 71: 0.695, 72: 0.651, 73: 0.712, 74: 0.697, 76: 0.709}[index]
        relief += 0.32 * np.exp(-(((r - border) / 0.012) ** 2)) - 0.27 * np.exp(-(((r - border - 0.021) / 0.008) ** 2))
        relief += (
            0.24
            * np.exp(-(((r - border + 0.04) / 0.013) ** 2))
            * np.square(np.square(np.cos(a * (48 + index % 4 * 6))))
        )
        # Paired cuts around the edge of the legend.
        petals = np.minimum(np.abs(np.sin(a * 11)), np.abs(np.cos(a * 11)))
        relief += 0.22 * np.exp(-(((r - 0.872 + 0.024 * np.cos(a * 44)) / 0.011) ** 2))
        relief += 0.21 * np.exp(-(((r - 0.783) / 0.026) ** 2)) * np.exp(-((petals / 0.17) ** 2))
        if index in (64, 73, 72):
            relief += 0.29 * np.exp(-(((y + 0.036) / 0.017) ** 2)) * np.clip((border - r) * 60, 0, 1)
        if index in (71, 72):
            relief += 0.26 * np.exp(-((x / 0.024) ** 2)) * np.clip((0.53 - r) * 70, 0, 1)
            relief += 0.22 * np.exp(-(((y - 0.246) / 0.024) ** 2)) * np.clip((0.42 - r) * 70, 0, 1)
            for side in (-1, 1):
                relief += 0.26 * np.exp(-((x - side * 0.263) ** 2 + (y - 0.019) ** 2) / 0.0023)
    z = 0.047 + relief * 0.032 + 0.0021 * np.sin(19 * x + 7 * y) * np.cos(15 * y - 3 * x)
    # The outer bead positions follow the uneven flan, with a narrow polished lip.
    beads = 72 + index % 6 * 8
    bead = (np.mod(a * beads / math.tau + 0.5, 1) - 0.5) * math.tau / beads
    z += np.sqrt(np.maximum(0, 0.016**2 - (r - 0.955) ** 2 - bead**2))
    z += 0.012 * np.exp(-(((r - 0.982) / 0.006) ** 2)) + 0.008 * np.exp(-(((r - 0.928) / 0.004) ** 2))
    z[-6:] = np.array([0.043, 0.034, -0.036, -0.044, -0.046, -0.046])[:, None]
    vertices = np.stack([x, y, z], axis=-1).reshape(-1, 3)
    assert np.isfinite(vertices).all()
    q = np.arange((len(r) - 1) * n)
    next_q = q - q % n + (q + 1) % n
    faces = np.stack([q, q + n, next_q + n, next_q], axis=1)
    mesh = bpy.data.meshes.new("Struck flan")
    mesh.from_pydata(
        vertices.tolist(),
        [],
        faces.tolist() + [list(range(n)), list(range(len(vertices) - 1, len(vertices) - n - 1, -1))],
    )
    mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), bool))
    attr = mesh.attributes.new("Polish", "FLOAT", "POINT")
    attr.data.foreach_set(
        "value", np.clip(0.55 + relief * 1.5 + np.maximum(z - 0.05, 0) * 15, 0, 1).astype(np.float32).ravel()
    )
    ob = bpy.data.objects.new(src.stem, mesh)
    bpy.context.scene.collection.objects.link(ob)
    ob.rotation_euler = (math.radians(-5), math.radians(4), 0)
    silver = index in (62, 65, 66, 68, 69)
    if silver:
        dark, light = (0.027, 0.034, 0.04), (0.91, 0.93, 0.98)
    elif index == 70:
        dark, light = (0.072, 0.012, 0.005), (0.94, 0.354, 0.135)
    else:
        dark, light = (0.115, 0.037, 0.004), (0.99, 0.594, 0.122)
    mat = surface("Hammered alloy", dark, light, 0.81, 0.39, 184)
    mesh.materials.append(mat)
    tree = mat.node_tree
    link = tree.links.new
    shader = tree.nodes["Principled BSDF"]
    attr = tree.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "Polish"
    attr.location = (-995, 690)
    mix = tree.nodes.new("ShaderNodeMixRGB")
    mix.location = (-705, 650)
    mix.inputs[0].default_value = 0.22
    link(attr.outputs["Fac"], mix.inputs[1])
    link(tree.nodes["Noise Texture"].outputs["Fac"], mix.inputs[2])
    ramp = tree.nodes["Color Ramp"]
    ramp.color_ramp.elements[0].position = 0.21
    ramp.color_ramp.elements[1].position = 0.88
    link(mix.outputs[0], ramp.inputs[0])
    wear = tree.nodes.new("ShaderNodeMapRange")
    wear.location = (-417, -440)
    wear.inputs["To Min"].default_value = 0.68
    wear.inputs["To Max"].default_value = 0.313
    link(mix.outputs[0], wear.inputs[0])
    link(wear.outputs[0], shader.inputs["Roughness"])
    tree.nodes["Bump"].inputs["Distance"].default_value = 0.0018


if __name__ == "__main__":
    ref, out, edge, *ids = sys.argv[sys.argv.index("--") + 1 :]
    for i in map(int, ids or COINS):
        if i not in COINS:
            raise ValueError(i)
        bank = "OBJ" if i < 64 else "OBJ+64"
        name = Path(bank) / f"{bank}_{i % 64}.png"
        frame = Path(out).resolve() / name
        frame.parent.mkdir(exist_ok=True, parents=True)
        blend = frame.with_suffix(".blend")
        if frame.exists() or blend.exists():
            raise FileExistsError(frame)
        scene = stage(int(edge))
        scene.world.color = (0.71, 0.66, 0.59)
        scene.eevee.taa_render_samples = 6
        strike(Path(ref).resolve() / name, i)
        scene.render.filepath = "//" + name.name
        bpy.ops.wm.save_as_mainfile(filepath=str(blend), compress=True)
        scene.render.filepath = str(frame)
        bpy.ops.render.render(write_still=True)
