"""Higher-poly versions of existing models: TRELLIS.2 conditioned on the model's own shape and look.

Unlike props3d.py (one edited image, shape invented), the shape stage here starts from the
model's own surface voxels and four renders from the rig Pixal3DMultiViewConditioning expects,
so the result keeps the original's silhouette and parts.

Stages (each skips finished items):

  render   local: uv run scripts/refine3d.py render --ids FILE [--res 32|64] [--stretch S]
           FILE lists props3d ids (.scratch/props/manifest.tsv); the source is hd/<path>.glb.
           blender_refine_input.py writes the rig views and surface voxels; this stage
           composites the views on black and tiles the voxels into <id>.vox.png
           (comfy_nodes/guild_voxel layout) in .scratch/refine/in<res>/ (in<res>s<S>/ with
           --stretch: short axes scaled up to S times, so posts and boards span more voxels),
           with <id>.norm.txt: centre and per-axis scale.
  remote   on the GPU host, stdlib python3, ComfyUI with comfy_nodes/guild_voxel installed:
           python3 scripts/refine3d.py remote --inputs DIR --out DIR --object-info FILE
           runs the props3d TRELLIS.2 template with its structure stage and single-image
           conditioning replaced by those inputs; writes <out>/<id>.glb and <id>.done
           (or <id>.failed). scripts/refine_runner.sh runs it detached on a Spark over
           ~/guild-hd-work/<IN> (default refine-in; inputs pushed with rsync -L), after the queue
           empties. ComfyUI saves 3d/refine_<IN>_<id>_*.glb.
  check    local: uv run scripts/refine3d.py check --gen DIR [--inputs DIR]
           every <DIR>/<id>.glb is aligned onto its HD source (blender_align.py; a stretch
           recorded in <inputs>/<id>.norm.txt is undone first), given the
           source's textures (blender_bake_hd.py) and rendered beside the source from the
           input camera into <DIR>/render/<id>.{src,baked}.png; alignment distance and the
           prop_check scores go to <DIR>/check.tsv with a gate verdict. Read the renders:
           the gate sees one view and misses lumpy faces and torn shelves.
  install  local: uv run scripts/refine3d.py install --gen DIR --ids FILE --archive DIR
           for each id in FILE (reviewed; gate passed, or gate-rejected with --allow-gated,
           never failed) moves hd/<path>.glb to <archive>/replaced/hd/<path>.glb, installs
           <DIR>/baked/<id>.glb there and appends a row to reports/refine3d.tsv.
"""

import argparse
import json
import shutil
import time
import urllib.error
from pathlib import Path
from typing import TYPE_CHECKING

from comfy import Comfy
from comfy_workflow import ui_to_api
from props3d import (
    DECIMATE_FACES,
    MAX_ALIGN_DISTANCE,
    NODE_DECIMATE,
    NODE_SAVE,
    WORKFLOW,
    project_root,
    run_blender,
)

if TYPE_CHECKING:  # numpy is local-only; the remote stage runs on stdlib python3
    import numpy as np
    import numpy.typing as npt

VIEWS = ("front", "left", "back", "right")  # blender_refine_input.VIEWS
TILE_COLS = 8  # comfy_nodes/guild_voxel.TILE_COLS
FOV_DEG = 20.0  # blender_refine_input.FOV_DEG
NODE_SHAPE, NODE_CLIP_VISION = "91", "15"  # Trellis2ShapeStage, CLIPVisionLoader in WORKFLOW


def tile_voxels(vox: "npt.NDArray[np.uint8]", res: int) -> "npt.NDArray[np.uint8]":
    """[x, y, z] occupancy -> 2-D slice image, TILE_COLS slices per row."""
    import numpy as np

    rows = -(-res // TILE_COLS)
    pad = np.zeros((rows * TILE_COLS, res, res), np.uint8)
    pad[:res] = vox
    return pad.reshape(rows, TILE_COLS, res, res).transpose(0, 2, 1, 3).reshape(rows * res, TILE_COLS * res) * np.uint8(
        255
    )


def unstretch(norm: str) -> str:
    """<id>.norm.txt -> blender_align prescale "sx,sy,sz" undoing a per-axis stretch; "" if uniform."""
    s = [float(v) for v in norm.split("\t")[1].split(",")]
    return "" if len(set(s)) == 1 else ",".join(f"{min(s) / v:.6f}" for v in s)


def stage_render(root: Path, ids_file: Path, res: int, stretch: float) -> None:
    import numpy as np
    from PIL import Image

    work = root / ".scratch/refine"
    out = work / (f"in{res}" if stretch == 1 else f"in{res}s{stretch:g}")  # finished ids are skipped
    out.mkdir(parents=True, exist_ok=True)
    manifest = dict(line.split("\t") for line in (root / ".scratch/props/manifest.tsv").read_text().splitlines())
    ids = ids_file.read_text().split()
    todo = [
        [str(root / "hd" / Path(manifest[i]).with_suffix(".glb")), str(out / i)]
        for i in ids
        if not (out / f"{i}.vox.png").exists()
    ]
    results = run_blender("blender_refine_input.py", todo, work, str(res), str(stretch)) if todo else []
    for r in results:
        if r[0] != "OK":
            print("FAIL\t" + "\t".join(r[1:]))
            continue
        prefix = out / Path(next(t[1] for t in todo if t[0] == r[1])).name
        for v in VIEWS:
            p = Path(f"{prefix}.{v}.png")
            with Image.open(p) as im:
                rgba = np.asarray(im.convert("RGBA"), np.float32) / 255
            Image.fromarray((rgba[..., :3] * rgba[..., 3:] * 255 + 0.5).astype(np.uint8)).save(p)
        vox = Path(f"{prefix}.vox.npy")
        Image.fromarray(tile_voxels(np.load(vox), res)).save(f"{prefix}.vox.png")
        vox.unlink()
        (Path(f"{prefix}.norm.txt")).write_text("\t".join(r[2:]) + "\n")  # centre, scale
    print(f"{len(ids)} ids, {len(todo)} rendered now, {sum(r[0] != 'OK' for r in results)} failed")


def refine_graph(
    template: dict[str, dict[str, object]], uploads: dict[str, str], res: int, prefix: str
) -> dict[str, dict[str, object]]:
    graph: dict[str, dict[str, object]] = json.loads(json.dumps(template))
    for name in (*VIEWS, "vox"):
        graph[f"in_{name}"] = {"class_type": "LoadImage", "inputs": {"image": uploads[name]}}
    graph["voxel"] = {
        "class_type": "GuildImageToVoxel",
        "inputs": {"image": ["in_vox", 0], "resolution": str(res)},
    }
    graph["views"] = {
        "class_type": "Pixal3DMultiViewConditioning",
        "inputs": {"clip_vision_model": [NODE_CLIP_VISION, 0], "fov": FOV_DEG, **{v: [f"in_{v}", 0] for v in VIEWS}},
    }
    graph[NODE_SHAPE]["inputs"] = {"positive": ["views", 0], "negative": ["views", 1], "voxel": ["voxel", 0]}
    graph[NODE_DECIMATE]["inputs"]["target_face_count"] = DECIMATE_FACES  # ty: ignore[invalid-assignment]
    graph[NODE_SAVE]["inputs"]["filename_prefix"] = f"3d/{prefix}"  # ty: ignore[invalid-assignment]
    return graph


def stage_remote(args: argparse.Namespace) -> None:
    here = Path(__file__).resolve().parent
    template = ui_to_api(json.loads((here / WORKFLOW).read_text()), json.loads(args.object_info.read_text()))
    comfy = Comfy(args.url)
    args.out.mkdir(parents=True, exist_ok=True)
    for vox in sorted(args.inputs.glob("*.vox.png")):
        pid = vox.name.removesuffix(".vox.png")
        if (args.out / f"{pid}.done").exists() or (args.out / f"{pid}.failed").exists():
            continue
        t0 = time.monotonic()
        try:
            uploads = {name: comfy.upload(args.inputs / f"{pid}.{name}.png") for name in (*VIEWS, "vox")}
            prefix = f"refine_{args.inputs.name}_{pid}"  # refine_runner.sh adopts leftovers by this
            data = comfy.run(refine_graph(template, uploads, args.res, prefix), NODE_SAVE, output_key="3d")
        except (RuntimeError, TimeoutError, OSError) as exc:  # one model's failure must not stop the run
            if isinstance(exc, urllib.error.URLError) and not isinstance(exc, urllib.error.HTTPError):
                raise  # server unreachable, not a bad model
            (args.out / f"{pid}.failed").write_text(f"{type(exc).__name__}: {exc}\n")
            print(f"{pid}\tFAILED {type(exc).__name__}", flush=True)
            continue
        tmp = args.out / f"{pid}.glb.part"
        tmp.write_bytes(data)
        tmp.replace(args.out / f"{pid}.glb")
        (args.out / f"{pid}.done").touch()
        print(f"{pid}\t{time.monotonic() - t0:.0f}s", flush=True)


def sources(root: Path) -> dict[str, Path]:
    """props3d id -> hd/<path>.glb"""
    manifest = (root / ".scratch/props/manifest.tsv").read_text().splitlines()
    return {i: root / "hd" / Path(p).with_suffix(".glb") for i, p in (line.split("\t") for line in manifest)}


def stage_check(root: Path, gen: Path, inputs: Path | None) -> None:
    from prop_check import measure, passes  # numpy/PIL: the remote stage runs on stdlib python3

    src = sources(root)
    for d in ("aligned", "baked", "render"):
        (gen / d).mkdir(exist_ok=True)
    ids = [g.stem for g in sorted(gen.glob("*.glb")) if not (gen / "render" / f"{g.stem}.baked.png").exists()]
    if not ids:
        return
    work = root / ".scratch/refine"
    aligned = {
        r[1]: r
        for r in run_blender(
            "blender_align.py",
            [
                [str(gen / f"{i}.glb"), str(src[i]), str(gen / "aligned" / f"{i}.glb")]
                + ([unstretch((inputs / f"{i}.norm.txt").read_text().strip())] if inputs else [])
                for i in ids
            ],
            work,
        )
    }
    fit = [i for i in ids if aligned.get(str(gen / f"{i}.glb"), ["FAIL"])[0] == "OK"]
    run_blender(
        "blender_bake_hd.py",
        [[str(gen / "aligned" / f"{i}.glb"), str(src[i]), str(gen / "baked" / f"{i}.glb")] for i in fit],
        work,
    )
    baked = [i for i in fit if (gen / "baked" / f"{i}.glb").exists()]
    renders = [[str(src[i]), str(gen / "render" / f"{i}.src.png")] for i in baked]
    renders += [[str(gen / "baked" / f"{i}.glb"), str(gen / "render" / f"{i}.baked.png"), str(src[i])] for i in baked]
    run_blender("blender_render_input.py", renders, work)
    with (gen / "check.tsv").open("a") as fh:
        for i in ids:
            r = aligned.get(str(gen / f"{i}.glb"), ["FAIL", "", "blender did not report"])
            a, b = gen / "render" / f"{i}.src.png", gen / "render" / f"{i}.baked.png"
            if r[0] != "OK" or not b.exists():
                fh.write(f"{i}\tfail\t{r[2]}\t\t\t\n")
                continue
            m = measure(a, b)
            ok = float(r[2]) <= MAX_ALIGN_DISTANCE and passes(*m)
            fh.write(f"{i}\t{'pass' if ok else 'gate'}\t{r[2]}\t" + "\t".join(f"{v:.3f}" for v in m) + "\n")
    print(f"{len(ids)} checked; see {gen / 'check.tsv'}")


def stage_install(root: Path, gen: Path, ids_file: Path, archive: Path, allow_gated: bool) -> None:
    src = sources(root)
    gate = {line.split("\t")[0]: line.split("\t")[1] for line in (gen / "check.tsv").read_text().splitlines()}
    ids = ids_file.read_text().split()
    ok = ("pass", "gate") if allow_gated else ("pass",)
    failed = [i for i in ids if gate.get(i) not in ok]
    if failed:
        raise SystemExit(f"not installable in {gen / 'check.tsv'}: {' '.join(failed)}")
    report = root / "reports/refine3d.tsv"
    new = not report.exists()
    with report.open("a") as fh:
        if new:
            fh.write("id\tpath\tstatus\tgen\n")
        for i in ids:
            rel = src[i].relative_to(root)
            kept = archive / "replaced" / rel
            if kept.exists():
                raise SystemExit(f"{kept} exists: one archive per replaced file")
            kept.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(src[i], kept)
            shutil.copy2(gen / "baked" / f"{i}.glb", src[i])
            fh.write(f"{i}\t{rel.relative_to('hd')}\tinstalled\t{gen}\n")
    print(f"{len(ids)} installed; replaced models in {archive}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    r = sub.add_parser("render")
    r.add_argument("--ids", type=Path, required=True)
    r.add_argument("--res", type=int, choices=(32, 64), default=32)
    r.add_argument("--stretch", type=float, default=1.0, help="max per-axis stretch of short axes (default 1: none)")
    m = sub.add_parser("remote")
    m.add_argument("--inputs", type=Path, required=True)
    m.add_argument("--out", type=Path, required=True)
    m.add_argument("--object-info", type=Path, required=True, help="saved /object_info JSON of that server")
    m.add_argument("--url", default="http://127.0.0.1:8188")
    m.add_argument("--res", type=int, choices=(32, 64), default=32)
    c = sub.add_parser("check")
    c.add_argument("--gen", type=Path, required=True, help="remote stage output with <id>.glb")
    c.add_argument("--inputs", type=Path, help="render stage output with <id>.norm.txt, to undo --stretch")
    i = sub.add_parser("install")
    i.add_argument("--gen", type=Path, required=True)
    i.add_argument("--ids", type=Path, required=True, help="reviewed ids to install")
    i.add_argument("--archive", type=Path, required=True, help="archive/<date>-<reason>/ for the replaced models")
    i.add_argument(
        "--allow-gated",
        action="store_true",
        help="also install reviewed ids the prop_check gate rejected (never failed ones)",
    )
    args = ap.parse_args()
    if args.stage == "render":
        stage_render(project_root(), args.ids, args.res, args.stretch)
    elif args.stage == "remote":
        stage_remote(args)
    elif args.stage == "check":
        stage_check(project_root(), args.gen.resolve(), args.inputs.resolve() if args.inputs else None)
    else:
        stage_install(project_root(), args.gen.resolve(), args.ids, args.archive.resolve(), args.allow_gated)


if __name__ == "__main__":
    main()
