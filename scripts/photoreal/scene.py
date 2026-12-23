"""Build the goldsmith's bench from its parts, then render tiles or save the scene for the Sortie profile.

    blender -b --factory-startup --python-exit-code 1 -P scene.py -- render JOB.json OUT_DIR FIRST LAST
    blender -b --factory-startup --python-exit-code 1 -P scene.py -- bake JOB.json OUT_DIR SCENE.blend

Job keys: parts (list), width, height, columns, rows, samples, and optionally camera, light, region, hide.
Parts missing from `parts` appear as grey boxes unless `hide` is true.
"""

import hashlib
import importlib
import json
import sys
from pathlib import Path

import bpy
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True

import blockout
import look
import tiles
from layout import BOXES


def build(job: dict) -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    unknown = set(job["parts"]) - set(BOXES)
    if unknown:
        raise SystemExit(f"scene: unknown parts {sorted(unknown)}")
    look.render_settings()
    bpy.context.scene.cycles.samples = job["samples"]
    look.camera(job.get("camera", {}))
    look.daylight(job.get("light", {}))
    for part in BOXES:
        collection = bpy.data.collections.new(part)
        bpy.context.scene.collection.children.link(collection)
        if part in job["parts"]:
            importlib.import_module(f"parts.{part}").build(collection)
        elif not job.get("hide"):
            blockout.build(collection, part)
    bpy.context.view_layer.update()


def shape(item: bpy.types.Object) -> tuple[int, str]:
    """Triangles (curve segments for hair) and a digest of an evaluated object's points."""
    if item.type == "CURVES":
        source = item.data.attributes["position"].data
        points = np.empty(len(source) * 3, np.float32)
        source.foreach_get("vector", points)
        count = len(source) - len(item.data.curves)
    else:
        mesh = item.data if item.type == "MESH" else item.to_mesh()
        if mesh is None:
            return 0, ""
        points = np.empty(len(mesh.vertices) * 3, np.float32)
        mesh.vertices.foreach_get("co", points)
        count = len(mesh.loops) - 2 * len(mesh.polygons)
    return count, hashlib.sha256(np.round(points, 4).tobytes()).hexdigest()


def report() -> None:
    """Print objects, primitives and a geometry digest per part. Workers must agree on the digests."""
    scene = bpy.context.scene
    owner = {item.name: child.name for child in scene.collection.children for item in child.all_objects}
    seen: dict[tuple, tuple[int, str]] = {}
    totals: dict[str, list] = {}
    for instance in bpy.context.evaluated_depsgraph_get().object_instances:
        item = instance.object
        if item.type not in {"MESH", "CURVE", "CURVES", "FONT", "SURFACE", "META"}:
            continue
        part = owner.get((instance.parent if instance.is_instance else item).original.name, "?")
        key = item.type, item.data.name, item.original.name
        if key not in seen:
            seen[key] = shape(item)
        count, digest = seen[key]
        matrix = np.round(np.asarray(instance.matrix_world, np.float32), 4).tobytes()
        entry = totals.setdefault(part, [0, 0, []])
        entry[0] += 1
        entry[1] += count
        entry[2].append(hashlib.sha256(matrix + digest.encode()).hexdigest())
    for part, (objects, primitives, digests) in sorted(totals.items()):
        digest = hashlib.sha256("".join(sorted(digests)).encode()).hexdigest()[:12]
        print(f"PART {part} objects={objects} primitives={primitives} digest={digest}", flush=True)


def main() -> None:
    mode, job_path, out, *rest = sys.argv[sys.argv.index("--") + 1 :]
    job = json.loads(Path(job_path).read_text())
    build(job)
    report()
    Path(out).mkdir(parents=True, exist_ok=True)
    tiles.prepare(job, out)
    if mode == "bake":
        bpy.ops.wm.save_as_mainfile(filepath=rest[0], compress=True, relative_remap=False)
    elif mode == "render":
        for frame in range(int(rest[0]), int(rest[1]) + 1):
            bpy.context.scene.frame_set(frame)
            bpy.ops.render.render()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
