"""Blender batch step of scripts/props3d.py: render each model as an image-to-3D input.

Run: blender -b --factory-startup -P scripts/blender_render_input.py -- MANIFEST.json
MANIFEST is [[in_glb, out_png], ...]. Each model is rendered textured with EEVEE, three-
quarter view from above (the view image-to-3D models are trained on), RENDER_PX square,
transparent background, framed to its bounding sphere. Prints "OK\tin" or "FAIL\tin\terror".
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


def render(src: str, dst: str) -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=src)
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if not meshes:
        raise ValueError("no mesh")
    pts = [o.matrix_world @ mathutils.Vector(c) for o in meshes for c in o.bound_box]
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
    scene.render.resolution_x = scene.render.resolution_y = RENDER_PX
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.filepath = dst
    bpy.ops.render.render(write_still=True)


def main() -> None:
    with open(sys.argv[sys.argv.index("--") + 1]) as fh:
        manifest = json.load(fh)
    for src, dst in manifest:
        try:
            render(src, dst)
            print(f"OK\t{src}", flush=True)
        except Exception as exc:  # noqa: BLE001 - one bad model must not stop the batch; reported
            print(f"FAIL\t{src}\t{type(exc).__name__}: {exc}".replace("\n", " "), flush=True)
            traceback.print_exc()


main()
