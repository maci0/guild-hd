"""Build non-destructive, subdivided Blender companions to animations.py's glTF clips."""

import sys
from pathlib import Path

import bpy


def convert(src: Path, dest: Path, hd: Path) -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = 30
    bpy.ops.import_scene.gltf(filepath=str(src), merge_vertices=True, import_pack_images=False)
    for image in bpy.data.images:
        if image.source == "FILE":
            path = hd / "ultra" / Path(bpy.path.abspath(image.filepath)).resolve().relative_to(hd)
            if not path.is_file():
                raise FileNotFoundError(path)
            image.filepath_raw = str(path)
    objects = [obj for obj in scene.objects if obj.type == "MESH"]
    if not objects:
        raise ValueError(f"{src}: missing mesh")
    for obj in objects:
        keys = obj.data.shape_keys
        if not keys or not keys.animation_data or not keys.animation_data.action:
            raise ValueError(f"{src}: missing keyframes")
        scene.frame_start = 0
        scene.frame_end = round(keys.animation_data.action.frame_range[1])
        for face in obj.data.polygons:
            face.use_smooth = True
        # Keep the modifier after the shape keys so the source indices still animate.
        mod = obj.modifiers.new("Animated subdivision", "SUBSURF")
        mod.levels, mod.render_levels = 2, 3
        mod.uv_smooth = "PRESERVE_BOUNDARIES"
        mod.boundary_smooth = "PRESERVE_CORNERS"
    scene.frame_set(0)
    dest.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(dest), compress=True, relative_remap=True)


if __name__ == "__main__":
    hd = Path(__file__).resolve().parents[1] / "hd"
    for file in sys.argv[sys.argv.index("--") + 1 :]:
        path = Path(file).resolve()
        dest = hd / "ultra" / path.relative_to(hd).with_suffix(".blend")
        if not dest.exists():
            convert(path, dest, hd)
