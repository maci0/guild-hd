"""Render the public gallery from procedural recipes on an empty stage, without inventory inputs."""

import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blender_inventory import draw, geometry, headroom, position
from blender_solid import make
from blender_sprites import stage


def require_procedural():
    if bpy.data.libraries or any(image.type != "RENDER_RESULT" for image in bpy.data.images):
        raise ValueError("Gallery artwork must not depend on images or linked libraries")
    if bpy.data.fonts or bpy.data.sounds or bpy.data.movieclips or any(m.color_attributes for m in bpy.data.meshes):
        raise ValueError("Unexpected font, media or vertex paint")


def render(root, number, recipe, expected):
    headroom(root)
    scene = stage(1600)
    scene.world.color = (0.41, 0.43, 0.5)
    for light in bpy.data.lights:
        light.color = [0.46 + 0.54 * c for c in light.color]
    # No reference path, imported scene, original sprite bounds or packed artwork.
    make(number, recipe, None)
    require_procedural()
    cloud, count, _ = geometry(scene)
    if count != expected:
        raise ValueError(f"Unexpected geometry for {number}: {count} instead of {expected}")
    for name, edge, angle in (("front", 1600, 0), ("side", 560, 90), ("back", 560, 180)):
        scene.eevee.taa_render_samples = 4 if name == "front" else 2
        rotation = Matrix.Rotation(np.deg2rad(angle), 3, "Y")
        extent = np.ptp(cloud @ np.asarray(rotation), axis=0)[:2]
        half = extent * (0.466 / max(extent))
        position(scene, cloud, rotation, (edge, edge), 0.5 - half, 0.5 + half)
        draw(scene, root / f"{number}-{name}.png")
    print("RENDERED", number, recipe, count, flush=True)


if __name__ == "__main__":
    directory, *ids = sys.argv[sys.argv.index("--") + 1 :]
    destination = Path(directory).resolve(strict=True)
    manifest = json.loads((destination.parent / "models.json").read_text())
    for key in ids:
        recipe, count = manifest[key]
        if recipe not in {"garden", "building", "room", "vessel", "workshop", "textiles", "figures", "desk"}:
            raise ValueError(recipe)
        if int(key) in {134, 245}:
            raise ValueError("Image-based sculpt")
        render(destination, int(key), recipe, count)
