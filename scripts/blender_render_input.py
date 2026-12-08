"""Blender batch step of scripts/props3d.py (image-to-3D inputs) and browser_media.py (thumbnails).

Run: blender -b --factory-startup -P scripts/blender_render_input.py -- MANIFEST.json [PX]
MANIFEST is [[in_glb, out_png], ...] or [[in_glb, out_png, frame_glb], ...]. Each model is
rendered textured with EEVEE, three-quarter view from above (the view image-to-3D models are
trained on), PX (default RENDER_PX) square, transparent background, framed to the bounding sphere of
frame_glb if given (so an aligned regeneration renders in the original's exact view), else
its own. Prints "OK\tin" or "FAIL\tin\terror".
"""

import json
import math
import sys
import traceback

import bpy
import mathutils

RENDER_PX = 1024
VIEW_DIR = (1.0, -1.3, 0.9)  # camera direction from the object centre
FRAME_MARGIN = 1.15  # bounding-sphere radius multiplier for the field of view
LENS_MM = 50.0


def mesh_corners(path: str) -> list[mathutils.Vector]:
    """Import path; return its meshes' world bounding-box corners."""
    bpy.ops.import_scene.gltf(filepath=path)
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if not meshes:
        raise ValueError(f"no mesh in {path}")
    return [o.matrix_world @ mathutils.Vector(c) for o in meshes for c in o.bound_box]


def render(src: str, dst: str, frame: str | None = None, *, px: int = RENDER_PX) -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if frame is not None:
        pts = mesh_corners(frame)
        for o in list(bpy.context.scene.objects):
            bpy.data.objects.remove(o, do_unlink=True)
        mesh_corners(src)
    else:
        pts = mesh_corners(src)
    lo = mathutils.Vector([min(p[i] for p in pts) for i in range(3)])
    hi = mathutils.Vector([max(p[i] for p in pts) for i in range(3)])
    centre, radius = (lo + hi) / 2, max((hi - lo).length / 2, 1e-6)
    scene = bpy.context.scene
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    scene.collection.objects.link(cam)
    cam.data.lens = LENS_MM
    half_fov = cam.data.angle / 2
    dist = radius * FRAME_MARGIN / math.sin(half_fov)
    cam.location = centre + mathutils.Vector(VIEW_DIR).normalized() * dist
    cam.rotation_euler = (centre - cam.location).to_track_quat("-Z", "Y").to_euler()
    cam.data.clip_end = dist * 10
    scene.camera = cam
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy = 3.0
    sun.rotation_euler = (math.radians(50), 0, math.radians(30))
    scene.collection.objects.link(sun)
    world = bpy.data.worlds.new("w")
    world.use_nodes = True
    bg = next(n for n in world.node_tree.nodes if n.type == "BACKGROUND")
    bg.inputs[1].default_value = 1.0  # strength
    scene.world = world
    try:
        scene.render.engine = "BLENDER_EEVEE"
    except TypeError:
        scene.render.engine = "BLENDER_EEVEE_NEXT"
    scene.render.film_transparent = True
    scene.render.resolution_x = scene.render.resolution_y = px
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.filepath = dst
    bpy.ops.render.render(write_still=True)


def main() -> None:
    args = sys.argv[sys.argv.index("--") + 1 :]
    with open(args[0]) as fh:
        manifest = json.load(fh)
    px = int(args[1]) if len(args) > 1 else RENDER_PX
    for entry in manifest:
        src = entry[0]
        try:
            render(*entry, px=px)
            print(f"OK\t{src}", flush=True)
        except Exception as exc:  # noqa: BLE001 - one bad model must not stop the batch; reported
            print(f"FAIL\t{src}\t{type(exc).__name__}: {exc}".replace("\n", " "), flush=True)
            traceback.print_exc()


if __name__ == "__main__":
    main()
