"""Blender batch step of scripts/models.py: raise polygon count, keep hard edges.

Run: blender -b --factory-startup -P scripts/blender_subdivide.py -- MANIFEST.json
MANIFEST is [[in_glb, out_glb], ...]. Each mesh gets vertices merged, edges sharper
than SHARP_ANGLE creased, Catmull-Clark subdivision applied, smooth-by-angle
shading, and is exported as GLB with materials but no images (models.py links
the shared HD textures). Failures print as "FAIL<TAB>in<TAB>error"; done files as "OK<TAB>in".
"""

import json
import math
import sys
import traceback

import bmesh
import bpy

SUBDIV_LEVELS = 2
SHARP_ANGLE = math.radians(35)  # dihedral angle above which an edge stays hard
MERGE_DISTANCE = 1e-5  # glTF import splits vertices at UV/normal seams; rejoin them


def refine(obj: bpy.types.Object) -> None:
    mesh = obj.data
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=MERGE_DISTANCE)
    crease = bm.edges.layers.float.get("crease_edge") or bm.edges.layers.float.new("crease_edge")
    for edge in bm.edges:
        sharp = not edge.is_manifold or edge.calc_face_angle(math.pi) > SHARP_ANGLE
        edge[crease] = 1.0 if sharp else 0.0
    bm.to_mesh(mesh)
    bm.free()
    mod = obj.modifiers.new("subdiv", "SUBSURF")
    mod.levels = mod.render_levels = SUBDIV_LEVELS
    mod.use_creases = True
    mod.boundary_smooth = "PRESERVE_CORNERS"
    mod.uv_smooth = "PRESERVE_BOUNDARIES"
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.modifier_apply(modifier=mod.name)
    for poly in mesh.polygons:
        poly.use_smooth = True
    bpy.ops.object.shade_smooth_by_angle(angle=SHARP_ANGLE)


def convert(src: str, dst: str) -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=src)
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if not meshes:
        raise ValueError("no mesh")
    for obj in meshes:
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        refine(obj)
    bpy.ops.export_scene.gltf(
        filepath=dst, export_format="GLB", export_image_format="NONE", export_materials="EXPORT", export_yup=True
    )


def main() -> None:
    with open(sys.argv[sys.argv.index("--") + 1]) as fh:
        manifest = json.load(fh)
    for src, dst in manifest:
        try:
            convert(src, dst)
            print(f"OK\t{src}", flush=True)
        except Exception as exc:  # noqa: BLE001 - one bad mesh must not stop the batch; reported to models.py
            msg = f"{type(exc).__name__}: {exc}".replace("\n", " ").replace("\t", " ")
            print(f"FAIL\t{src}\t{msg}", flush=True)
            traceback.print_exc()


main()
