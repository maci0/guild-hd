"""Reopen a staged inventory batch in Blender and validate saved geometry and resources."""

import math
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blender_inventory import geometry, headroom
from collection_manifest import specification


def check(root: Path, spec: str):
    path, kind, _ = specification(spec)
    if kind not in {"mesh", "solid"}:
        raise ValueError(kind)
    headroom(root)
    bpy.ops.wm.open_mainfile(filepath=str(root / path.with_suffix(".blend")), load_ui=False)
    scene = bpy.context.scene
    if scene.get("inventory_source") != str(path) or scene.get("inventory_spec") != spec:
        raise ValueError(f"Mismatched source for {path}")
    if (
        not scene.camera
        or max(scene.render.resolution_x, scene.render.resolution_y) != 8192
        or scene.render.resolution_percentage != 100
    ):
        raise ValueError(f"Invalid camera or resolution for {path}")
    for image in bpy.data.images:
        if image.source == "FILE" and not image.packed_file:
            raise ValueError(f"Unpacked image {image.name} in {path}")
    for mesh in bpy.data.meshes:
        if paint := mesh.color_attributes.get("Enamel"):
            colors = np.empty(4 * len(paint.data), np.float32)
            paint.data.foreach_get("color", colors)
            if not np.isfinite(colors).all():
                raise ValueError(f"Invalid pigment in {path}")
    _, count, ratio = geometry(scene)
    if count != scene["evaluated_faces"] or not math.isclose(ratio, scene["principal_radius_ratio"], rel_tol=0.001):
        raise ValueError(f"Changed geometry for {path}: {count} faces, radius ratio {ratio}")
    print("VERIFIED", path, count, ratio, flush=True)


if __name__ == "__main__":
    folder, manifest = sys.argv[sys.argv.index("--") + 1 :]
    for row in Path(manifest).read_text().splitlines():
        check(Path(folder).resolve(), row)
