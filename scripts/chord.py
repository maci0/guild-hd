"""PBR maps for the tiling textures with Ubisoft CHORD on a remote ComfyUI (research use only).

CHORD (ubisoft/ComfyUI-Chord, weights Ubisoft/ubisoft-laforge-chord, "Ubisoft Machine Learning
License (Research-Only - Copyleft)") decomposes one texture into base colour, normal,
roughness and metalness; ChordNormalToHeight integrates the normal into height. The model works
at 1024 px with circular padding, so tiling is kept.

Stages:

  prep     local: uv run scripts/chord.py prep
           writes .scratch/chord/in/<id>.png (HD texture at INPUT_PX) for every catalog row whose
           tool is the PBR material generator, plus .scratch/chord/manifest.tsv (id, path).
           Push in/ to the GPU host.
  remote   on the GPU host, stdlib python3, from the ComfyUI checkout's parent dir:
           python3 scripts/chord.py remote --inputs chord-in --out chord-out
           writes <out>/<id>_<map>.png for MAPS; finished ids are skipped.
  install  local: uv run scripts/chord.py install --host H --remote-out DIR
           pulls the maps into hd/<path>_chord_<map>.png, beside the derived
           _height/_normal maps (pbr_maps.py), which stay for comparison.
"""

import argparse
import sqlite3
import subprocess
import time
from pathlib import Path

from comfy import Comfy

INPUT_PX = 1024  # CHORD's working size; it resizes any input to this
CKPT = "chord_v1.safetensors"
MAPS = ("basecolor", "normal", "roughness", "metalness", "height")


def project_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    raise SystemExit("pyproject.toml not found above scripts/")


def graph(image_name: str, pid: str) -> dict[str, dict[str, object]]:
    g: dict[str, dict[str, object]] = {
        "img": {"class_type": "LoadImage", "inputs": {"image": image_name}},
        "model": {"class_type": "ChordLoadModel", "inputs": {"ckpt_name": CKPT}},
        "est": {"class_type": "ChordMaterialEstimation", "inputs": {"chord_model": ["model", 0], "image": ["img", 0]}},
        "h": {"class_type": "ChordNormalToHeight", "inputs": {"normal": ["est", 1]}},
    }
    for i, name in enumerate(MAPS[:4]):
        g[name] = {
            "class_type": "SaveImage",
            "inputs": {"images": ["est", i], "filename_prefix": f"chord/{pid}_{name}"},
        }
    g["height"] = {"class_type": "SaveImage", "inputs": {"images": ["h", 0], "filename_prefix": f"chord/{pid}_height"}}
    return g


def stage_prep(root: Path) -> None:
    from PIL import Image  # local stage only; the remote stage runs on stdlib python3

    work = root / ".scratch/chord"
    (work / "in").mkdir(parents=True, exist_ok=True)
    rows = (
        sqlite3.connect(root / "reports/catalog.sqlite")
        .execute("select path from assets where action = 'ai_regen' and tool like 'PBR%' order by path")
        .fetchall()
    )
    ids = {f"t{i:04d}": rel for i, (rel,) in enumerate(rows)}
    (work / "manifest.tsv").write_text("".join(f"{k}\t{v}\n" for k, v in ids.items()))
    for k, rel in ids.items():
        dest = work / "in" / f"{k}.png"
        if not dest.exists():
            with Image.open(root / "hd" / Path(rel).with_suffix(".png")) as im:
                im.convert("RGB").resize((INPUT_PX, INPUT_PX), Image.Resampling.LANCZOS).save(dest)
    print(f"{len(ids)} inputs in {work / 'in'}")


def stage_remote(args: argparse.Namespace) -> None:
    comfy = Comfy(args.url)
    args.out.mkdir(parents=True, exist_ok=True)
    for png in sorted(args.inputs.glob("*.png")):
        pid = png.stem
        if all((args.out / f"{pid}_{m}.png").exists() for m in MAPS):
            continue
        t0 = time.monotonic()
        files = comfy.run_many(graph(comfy.upload(png), pid), list(MAPS))
        for name, data in files.items():
            tmp = args.out / f"{pid}_{name}.png.part"
            tmp.write_bytes(data)
            tmp.replace(args.out / f"{pid}_{name}.png")
        (args.comfy / "input" / png.name).unlink(missing_ok=True)
        for made in (args.comfy / "output/chord").glob(f"{pid}_*"):
            made.unlink()
        print(f"{pid}\t{time.monotonic() - t0:.0f}s", flush=True)


def stage_install(root: Path, args: argparse.Namespace) -> None:
    work = root / ".scratch/chord"
    # rsync is the transport to the GPU host; no in-process equivalent is installed
    subprocess.run(["rsync", "-a", "--exclude=*.part", f"{args.host}:{args.remote_out}/", f"{work}/out/"], check=True)
    ids = dict(line.split("\t") for line in (work / "manifest.tsv").read_text().splitlines())
    placed = 0
    for pid, rel in ids.items():
        maps = {m: work / "out" / f"{pid}_{m}.png" for m in MAPS}
        if not all(p.exists() for p in maps.values()):
            continue
        base = root / "hd" / Path(rel).with_suffix("")
        for m, p in maps.items():
            (base.parent / f"{base.name}_chord_{m}.png").write_bytes(p.read_bytes())
        placed += 1
    print(f"{placed}/{len(ids)} textures have CHORD maps")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    sub.add_parser("prep")
    r = sub.add_parser("remote")
    r.add_argument("--inputs", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--comfy", type=Path, default=Path("comfyui"))
    r.add_argument("--url", default="http://127.0.0.1:8188")
    i = sub.add_parser("install")
    i.add_argument("--host", required=True)
    i.add_argument("--remote-out", required=True)
    args = ap.parse_args()
    if args.stage == "prep":
        stage_prep(project_root())
    elif args.stage == "remote":
        stage_remote(args)
    else:
        stage_install(project_root(), args)


if __name__ == "__main__":
    main()
