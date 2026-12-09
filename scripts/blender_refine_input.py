"""Blender batch step of scripts/refine3d.py: TRELLIS.2 inputs from an existing model.

Run: blender -b --factory-startup -P scripts/blender_refine_input.py -- MANIFEST.json R [STRETCH]
MANIFEST is [[in_glb, out_prefix], ...]. The model is centred on its bounding box and scaled so
its largest extent is FILL of the unit cube; with STRETCH > 1 each shorter axis is scaled up
further, to at most FILL and at most STRETCH times the largest axis' scale, so thin parts span
more voxels (refine3d.py check undoes it). The frame is that of ComfyUI's TRELLIS.2 nodes
(comfy/ldm/trellis2/model.py, _coords_to_proj_world with mesh_scale 1: world Z up, the front
camera on -Y). Writes:

  <out_prefix>.<view>.png  front/left/back/right, 1024 px RGBA, EEVEE, from the orbit rig of
                           Pixal3DMultiViewConditioning (comfy_extras/nodes_trellis2.py:
                           azimuth 0/90/180/270, FOV_DEG, distance 1.1 * 0.5 / tan(fov / 2))
  <out_prefix>.vox.npy     uint8 [R, R, R] surface occupancy grown by DILATE, indexed [x, y, z] like the structure
                           VOXEL: voxel i sits at world (i / (R - 1) - 0.5), grid y is world Z
                           and grid z is world -Y
Prints "OK\tin\tcx,cy,cz\tsx,sy,sz" (world = (blender - c) * s per axis) or "FAIL\tin\terror".
"""

import json
import math
import sys
import traceback
from pathlib import Path

import bpy
import mathutils
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blender_align import surface_points  # Blender adds no script dir to sys.path
from blender_render_input import mesh_corners

FILL = 0.95  # largest extent in the unit cube; the voxel grid spans exactly the cube
FOV_DEG = 20.0  # Pixal3DMultiViewConditioning default
VIEW_PAD = 1.1  # its _VIEW_PAD
VIEWS = {"front": 0.0, "left": 90.0, "back": 180.0, "right": 270.0}
RENDER_PX = 1024
VOXEL_SAMPLES = 400_000
SEED = 7
# Rounded surface samples give a one-voxel shell with the surface on its boundary, and TRELLIS.2
# reconstructs only inside active voxels (holes, 2026-12-08 barrel test), so the shell grows by this.
DILATE = 1


def prepare(src: str, res: int, prefix: str, stretch: float) -> tuple[mathutils.Vector, mathutils.Vector]:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    pts = mesh_corners(src)
    lo = mathutils.Vector([min(p[i] for p in pts) for i in range(3)])
    hi = mathutils.Vector([max(p[i] for p in pts) for i in range(3)])
    ext = [max(e, 1e-6) for e in hi - lo]
    uniform = FILL / max(ext)
    scale = mathutils.Vector([min(FILL / e, stretch * uniform) for e in ext])
    centre = (lo + hi) / 2
    norm = mathutils.Matrix.Diagonal((*scale, 1.0)) @ mathutils.Matrix.Translation(-centre)
    for o in [o for o in bpy.context.scene.objects if o.parent is None]:
        o.matrix_world = norm @ o.matrix_world
    bpy.context.view_layer.update()

    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    p = surface_points(meshes, VOXEL_SAMPLES, np.random.default_rng(SEED))
    grid = np.stack([p[:, 0], p[:, 2], -p[:, 1]], axis=1)  # world -> grid axes
    idx = np.clip(np.rint((grid + 0.5) * (res - 1)), 0, res - 1).astype(np.int64)
    occ = np.zeros((res, res, res), np.uint8)
    occ[idx[:, 0], idx[:, 1], idx[:, 2]] = 1
    for axis in range(3):
        grown = occ.copy()
        for step in range(1, DILATE + 1):
            grown |= np.roll(occ, step, axis) | np.roll(occ, -step, axis)
        occ = grown  # per axis in turn: a (2 * DILATE + 1)^3 box; samples never touch the wrapped faces (FILL < 1)
    np.save(f"{prefix}.vox.npy", occ)

    scene = bpy.context.scene
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    scene.collection.objects.link(cam)
    cam.data.sensor_fit = "HORIZONTAL"
    cam.data.angle = math.radians(FOV_DEG)
    dist = VIEW_PAD * 0.5 / math.tan(math.radians(FOV_DEG) / 2)
    cam.data.clip_end = dist * 4
    scene.camera = cam
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy = 3.0
    sun.rotation_euler = (math.radians(50), 0, math.radians(30))
    scene.collection.objects.link(sun)
    world = bpy.data.worlds.new("w")
    world.use_nodes = True
    next(n for n in world.node_tree.nodes if n.type == "BACKGROUND").inputs[1].default_value = 1.0
    scene.world = world
    try:
        scene.render.engine = "BLENDER_EEVEE"
    except TypeError:
        scene.render.engine = "BLENDER_EEVEE_NEXT"
    scene.render.film_transparent = True
    scene.render.resolution_x = scene.render.resolution_y = RENDER_PX
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    for name, az_deg in VIEWS.items():
        az = math.radians(az_deg)
        cam.location = mathutils.Vector((math.sin(az), -math.cos(az), 0.0)) * dist
        cam.rotation_euler = (-cam.location).to_track_quat("-Z", "Y").to_euler()
        scene.render.filepath = f"{prefix}.{name}.png"
        bpy.ops.render.render(write_still=True)
    return centre, scale


def main() -> None:
    args = sys.argv[sys.argv.index("--") + 1 :]
    with open(args[0]) as fh:
        manifest = json.load(fh)
    res = int(args[1])
    stretch = float(args[2]) if len(args) > 2 else 1.0
    for src, prefix in manifest:
        try:
            c, s = prepare(src, res, prefix, stretch)
            print(f"OK\t{src}\t{c.x:.6f},{c.y:.6f},{c.z:.6f}\t{s.x:.6f},{s.y:.6f},{s.z:.6f}", flush=True)
        except Exception as exc:  # noqa: BLE001 - one bad model must not stop the batch; reported
            print(f"FAIL\t{src}\t{type(exc).__name__}: {exc}".replace("\n", " "), flush=True)
            traceback.print_exc()


if __name__ == "__main__":
    main()
