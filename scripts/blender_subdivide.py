"""Blender batch step of scripts/models.py: raise polygon count, keep hard edges.

Run: blender -b --factory-startup -P scripts/blender_subdivide.py -- MANIFEST.json
MANIFEST is [[in_glb, out_glb, ultra], ...]. Per mesh: merge vertices, crease edges sharper
than SHARP_ANGLE and the corners where creases meet or turn, apply Catmull-Clark,
shade smooth by angle; export GLB with materials, no images (models.py links the
shared HD textures). Prints "OK<TAB>in" per done file, "FAIL<TAB>in<TAB>error" per failure.
"""

import json
import math
import sys
import traceback

import bmesh
import bpy

SHARP_ANGLE = math.radians(35)  # dihedral angle above which an edge stays hard
MERGE_DISTANCE = 1e-5  # glTF import splits vertices at UV/normal seams; rejoin them


def refine(obj: bpy.types.Object, ultra: bool) -> None:
    mesh = obj.data
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=MERGE_DISTANCE)
    crease = bm.edges.layers.float.get("crease_edge") or bm.edges.layers.float.new("crease_edge")
    for edge in bm.edges:
        sharp = not edge.is_manifold or edge.calc_face_angle(math.pi) > SHARP_ANGLE
        edge[crease] = 1.0 if sharp else 0.0
    # a creased chain is still smoothed into a spline along its length: without a corner, a
    # pentagon rim subdivides into an ellipse and a picture frame into a pillow
    corner = bm.verts.layers.float.get("crease_vert") or bm.verts.layers.float.new("crease_vert")
    for vert in bm.verts:
        sharp_edges = [e for e in vert.link_edges if e[crease] > 0]
        turn = 0.0
        if len(sharp_edges) == 2:
            d0 = vert.co - sharp_edges[0].other_vert(vert).co
            d1 = sharp_edges[1].other_vert(vert).co - vert.co
            turn = d0.angle(d1, 0.0)  # 0 for a straight run; 0.0 fallback for a zero-length edge
        vert[corner] = 1.0 if len(sharp_edges) > 2 or turn > SHARP_ANGLE else 0.0
    closed = all(e.is_manifold for e in bm.edges)
    bm.to_mesh(mesh)
    bm.free()
    mod = obj.modifiers.new("subdiv", "SUBSURF")
    mod.levels = mod.render_levels = 3 if ultra else 2
    mod.use_creases = True
    mod.boundary_smooth = "PRESERVE_CORNERS"
    mod.uv_smooth = "PRESERVE_BOUNDARIES"
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.modifier_apply(modifier=mod.name)
    # Give closed solids a narrow highlight without pulling apart open panels or foliage cards.
    if ultra and closed:
        bevel = obj.modifiers.new("edge highlight", "BEVEL")
        bevel.limit_method = "ANGLE"
        bevel.angle_limit = SHARP_ANGLE
        bevel.width = min(obj.dimensions) * 0.004
        bevel.segments = 3
        bevel.use_clamp_overlap = True
        bpy.ops.object.modifier_apply(modifier=bevel.name)
    for poly in mesh.polygons:
        poly.use_smooth = True
    bpy.ops.object.shade_smooth_by_angle(angle=SHARP_ANGLE)


def convert(src: str, dst: str, ultra: bool) -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=src)
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if not meshes:
        raise ValueError("no mesh")
    for obj in meshes:
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        refine(obj, ultra)
    bpy.ops.export_scene.gltf(
        filepath=dst, export_format="GLB", export_image_format="NONE", export_materials="EXPORT", export_yup=True
    )


def main() -> None:
    with open(sys.argv[sys.argv.index("--") + 1]) as fh:
        manifest = json.load(fh)
    for src, dst, ultra in manifest:
        try:
            convert(src, dst, ultra)
            print(f"OK\t{src}", flush=True)
        except Exception as exc:  # noqa: BLE001 - one bad mesh must not stop the batch; reported to models.py
            msg = f"{type(exc).__name__}: {exc}".replace("\n", " ").replace("\t", " ")
            print(f"FAIL\t{src}\t{msg}", flush=True)
            traceback.print_exc()


main()
