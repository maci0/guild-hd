"""Verify saved gallery models against independent builds with no artwork inputs."""

import csv
import json
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blender_gallery import geometry, headroom, make, require_procedural, stage
from fire_motion import HEARTHS


def inspect(key, recipe, faces, spec, folder):
    row = spec.split("\t")
    if row[1:] != ["solid", key, recipe] or recipe == "sculpt" or key in ("134", "245"):
        raise ValueError("Unapproved recipe")
    number = int(key)
    scene = stage(224)
    make(number, recipe, None)
    require_procedural()
    expected, total, _ = geometry(scene)
    if total != faces:
        raise ValueError((total, faces))
    path = Path(row[0])
    if not path.is_relative_to("gfx/GILDE_ADD_ON_ENGLISH") or ".." in path.parts:
        raise ValueError(path)
    origin = Path("hd/ultra")
    for rel, saved in [
        (path, origin / "masters" / path),
        (path.with_suffix(".blend"), origin / path.with_suffix(".blend")),
    ]:
        if not (folder / rel).samefile(saved):
            raise ValueError(f"Unverified archived candidate {rel}")
    for side in ("side", "back"):
        if not (folder / side / path).is_file():
            raise ValueError(side)
    saved = folder / path.with_suffix(".blend")
    bpy.ops.wm.open_mainfile(filepath=str(saved.resolve()), load_ui=False, use_scripts=False)
    require_procedural()
    scene = bpy.context.scene
    if scene["inventory_spec"] != spec or scene["evaluated_faces"] != faces:
        raise ValueError("Model mismatch")
    points, actual, _ = geometry(scene)
    if actual != total or expected.shape != points.shape or not np.allclose(expected, points, atol=0.00001):
        raise ValueError(f"Different geometry {points.shape} vs {expected.shape}")
    if number in HEARTHS:
        motion = Path("reports/Gilde-Firelight") / f"{number}.blend"
        bpy.ops.wm.open_mainfile(filepath=str(motion.resolve()), load_ui=False, use_scripts=False)
        require_procedural()
        if bpy.context.scene["inventory_spec"] != spec:
            raise ValueError("Mismatched motion")
    return str(folder / path)


def audit(folder):
    manifest = json.loads((folder / "models.json").read_text())
    specs = {r.split("\t")[2]: r for r in Path("scripts/collection.tsv").read_text().splitlines() if "\tsolid\t" in r}
    with Path("reports/Gilde-Solid.tsv").open() as fp:
        jobs = {row["path"]: row["batch"] for row in csv.DictReader(fp, delimiter="\t")}
    for key, (kind, faces) in manifest.items():
        headroom(folder)
        spec = specs[key]
        job = jobs[spec.split("\t")[0]]
        source = (
            "2026-12-20-bench-tools"
            if job.startswith("bench-")
            else "2026-12-16-hearth" if job.startswith("hearth-") else "2026-12-16-solid"
        )
        group = Path("archive") / source / "candidates" / job
        try:
            path = inspect(key, kind, faces, spec, group)
        except (ValueError, KeyError, OSError, RuntimeError) as exc:
            print("REJECT", key, repr(exc), flush=True)
        else:
            print("CHECKED", key, path, flush=True)


if __name__ == "__main__":
    audit(Path(sys.argv[-1]))
