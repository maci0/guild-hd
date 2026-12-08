"""Blender batch step of scripts/refine3d.py: the HD model's colours onto its refined mesh.

Run: blender -b --factory-startup -P scripts/blender_bake_hd.py -- MANIFEST.json
MANIFEST is [[refined_glb, source_glb, out_glb], ...]; refined_glb is already aligned onto
source_glb (blender_align.py). TRELLIS.2 paints its own base colour from the four rig renders
(lit, so shading is baked in); this replaces it with the source's textures, Cycles diffuse
colour baked selected-to-active along the refined surface's normals, TEX_PX square, into the
refined mesh's own UV atlas. Its normal, roughness and metallic maps stay. Prints
"OK\trefined" or "FAIL\trefined\terror".
"""

import json
import sys
import traceback

import bpy

TEX_PX = 4096  # the template's texture size (PrimitiveInt node 288)
RAY_FRACTION = 0.04  # cage extrusion; max ray distance twice it; share of the source's largest extent
SAMPLES = 1


def import_meshes(path: str) -> list[bpy.types.Object]:
    before = set(bpy.context.scene.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    return [o for o in bpy.context.scene.objects if o not in before and o.type == "MESH"]


def bake(refined: str, source: str, out: str) -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    src = import_meshes(source)
    tgt = import_meshes(refined)
    if len(tgt) != 1:
        raise ValueError(f"expected one refined mesh, got {len(tgt)}")
    target = tgt[0]
    # cage distances are in the target's object space, and blender_align scales the object
    bpy.ops.object.select_all(action="DESELECT")
    target.select_set(True)
    bpy.context.view_layer.objects.active = target
    bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    extent = max(max(o.dimensions) for o in src)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = SAMPLES
    img = bpy.data.images.new("hd_base_color", TEX_PX, TEX_PX, alpha=False)
    for mat in target.data.materials:
        nodes = mat.node_tree.nodes
        node = nodes.new("ShaderNodeTexImage")
        node.image = img
        nodes.active = node
    bpy.ops.object.select_all(action="DESELECT")
    for o in src:
        o.select_set(True)
    target.select_set(True)
    bpy.context.view_layer.objects.active = target
    bpy.ops.object.bake(
        type="DIFFUSE",
        pass_filter={"COLOR"},
        use_selected_to_active=True,
        cage_extrusion=extent * RAY_FRACTION,
        max_ray_distance=extent * RAY_FRACTION * 2,
        margin=8,
    )
    img.pack()
    for mat in target.data.materials:
        nodes, links = mat.node_tree.nodes, mat.node_tree.links
        bsdf = next(n for n in nodes if n.type == "BSDF_PRINCIPLED")
        tex = next(n for n in nodes if n.type == "TEX_IMAGE" and n.image == img)
        links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    for o in src:
        bpy.data.objects.remove(o, do_unlink=True)
    bpy.ops.export_scene.gltf(filepath=out, export_format="GLB", export_yup=True)


def main() -> None:
    with open(sys.argv[sys.argv.index("--") + 1]) as fh:
        manifest = json.load(fh)
    for refined, source, out in manifest:
        try:
            bake(refined, source, out)
            print(f"OK\t{refined}", flush=True)
        except Exception as exc:  # noqa: BLE001 - one bad model must not stop the batch; reported
            print(f"FAIL\t{refined}\t{type(exc).__name__}: {exc}".replace("\n", " "), flush=True)
            traceback.print_exc()


if __name__ == "__main__":
    main()
