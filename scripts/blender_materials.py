"""Build hd/ultra/Guild.blend from the shared colour, normal, height and ORM maps.

PATH=/usr/bin:/bin blender -b --factory-startup --python-exit-code 1 -P scripts/blender_materials.py
"""

from array import array
from pathlib import Path

import bpy

ROOT = Path(__file__).resolve().parents[1] / "hd"
ULTRA = ROOT / "ultra"


def material(path: Path) -> bpy.types.Material:
    rel = path.relative_to(ULTRA)
    maps = ULTRA / "maps" / rel
    height = maps.with_name(path.stem + "_height.png")
    kind = path.parent.name.lower()
    mat = bpy.data.materials.new(path.stem)
    mat.use_nodes = True
    mat.asset_mark()
    mat.asset_data.tags.new(path.parent.name)
    mat.asset_data.description = str(rel)
    swatch = ROOT.parent / ".scratch/swatches" / rel.with_suffix(".rgba")
    if swatch.is_file():
        pixels = array("i", swatch.read_bytes())
        preview = mat.preview_ensure()
        preview.image_size = 128, 128
        # Blender stores preview rows from the bottom up.
        preview.image_pixels = [p for y in reversed(range(128)) for p in pixels[y * 128 : (y + 1) * 128]]
    tree = mat.node_tree
    nodes, link = tree.nodes, tree.links.new
    bsdf = nodes.get("Principled BSDF")
    bsdf.location = (480, 300)
    nodes.get("Material Output").location = (850, 300)

    def node(name, x, y):
        n = nodes.new("ShaderNode" + name)
        n.location = (x, y)
        return n

    def texture(file, y):
        if not file.is_file():
            raise FileNotFoundError(file)
        n = node("TexImage", -1100, y)
        # Keep 3,002 maps lazy. Loading pixels for the entire catalog would exceed RAM.
        image = bpy.data.images.new(file.stem, 1, 1)
        image.source = "FILE"
        image.filepath_raw = "//" + file.relative_to(ULTRA).as_posix()
        image.colorspace_settings.name = "sRGB" if file == path else "Non-Color"
        n.image = image
        return n.outputs

    colour = texture(path, 600)
    link(colour["Color"], bsdf.inputs["Base Color"])
    link(colour["Alpha"], bsdf.inputs["Alpha"])
    split = node("SeparateColor", -670, 220)
    link(texture(maps.with_name(path.stem + "_orm.png"), 220)["Color"], split.inputs[0])
    link(split.outputs["Green"], bsdf.inputs["Roughness"])
    link(split.outputs["Blue"], bsdf.inputs["Metallic"])
    normal = node("NormalMap", -670, -180)
    link(texture(maps.with_name(path.stem + "_normal.png"), -180)["Color"], normal.inputs["Color"])
    bump = node("Bump", -360, -440)
    bump.inputs["Distance"].default_value = 0.035 if kind in ("stein", "grounds", "stuck") else 0.012
    bump.inputs["Strength"].default_value = 0.24
    link(texture(height, -560)["Color"], bump.inputs["Height"])
    link(normal.outputs[0], bump.inputs["Normal"])
    if kind in ("holz", "stein", "stoffe", "metalle", "stuck", "pergamente", "grounds"):
        fine = node("Bump", 0, -240)
        fine.inputs["Distance"].default_value = 0.004
        fine.inputs["Strength"].default_value = 0.18
        link(colour["Color"], fine.inputs["Height"])
        link(bump.outputs[0], fine.inputs["Normal"])
        bump = fine
    link(bump.outputs[0], bsdf.inputs["Normal"])
    if kind == "stoffe":
        bsdf.inputs["Sheen Weight"].default_value = 0.32
    elif kind == "holz":
        bsdf.inputs["Coat Weight"].default_value = 0.08
        bsdf.inputs["Coat Roughness"].default_value = 0.38
    elif kind == "metalle":
        bsdf.inputs["Anisotropic"].default_value = 0.22
    return mat


def main() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    paths = sorted((ULTRA / "resources/textures").rglob("*.png"))
    if not paths:
        raise SystemExit("run detail.py and surfaces.py first")
    materials = {material(path) for path in paths}
    assert len(materials) == len(paths)
    output = ULTRA / "Guild.blend"
    if output.exists():
        raise FileExistsError(output)
    bpy.data.libraries.write(str(output), materials, fake_user=True, compress=True)
    print(f"{len(materials)} materials in {output}")


if __name__ == "__main__":
    main()
