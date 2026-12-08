"""Repaint unique-layout textures and painted 2D art with Qwen-Image-Edit-2511, then ESRGAN to size.

ESRGAN alone invents most detail past 16x and smooths painted brushwork (docs/catalog.md).
Here Qwen repaints the current HD image at ~1 MP with the layout locked (qwen_edit.REPAINT_PROMPT),
then Real-ESRGAN x4 and Lanczos bring it to the hd/ size; alpha is the existing HD alpha.

Stages:

  prep     local: uv run scripts/repaint.py prep
           catalog rows: textures whose tool is layout-locked img2img (732), painted sprites and UI
           bitmaps whose tool is the diffusion repaint (148), colour-keyed foliage (97; the RGB is
           repainted, the HD cutout alpha kept). Writes .scratch/repaint/in/<id>.png
           (RGB of the hd/ PNG, long side WORK_PX) and manifest.tsv (id, path). Push in/.
  remote   GPU host, stdlib python3:
           python3 scripts/repaint.py remote --inputs repaint-in --out repaint-out --up repaint-up [--denoise D]
           repaints every input, then Real-ESRGAN x4 (UPSCALE_MODEL) of every repaint, via ComfyUI.
           --denoise below 1 samples from the input's own latent, so layout and colours come from
           its pixels (default 1.0: full regeneration, the input only as reference).
  install  local: uv run scripts/repaint.py install --host H --remote-out DIR --remote-up DIR
           gates each repaint against the original game image (see GATE_PX), checks its upscale
           (upscale.check_upscale) and installs passes into hd/<path>.png (previous version kept
           in .scratch/repaint/esrgan/), logs reports/repaint.tsv. Failures keep the ESRGAN version.
"""

import argparse
import shutil
import sqlite3
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

from comfy import Comfy, upscale_graph
from qwen_edit import REPAINT_PROMPT, edit

WORK_PX = 1024
# xinntao/Real-ESRGAN release v0.1.0 (BSD-3-Clause; sha256
# 4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1), the model
# realesrgan-ncnn-vulkan ships as realesrgan-x4plus; in ComfyUI models/upscale_models/.
UPSCALE_MODEL = "RealESRGAN_x4plus.pth"
# Gate, both images box-downscaled to GATE_PX (layout, not added detail): luminance correlation
# >= MIN_CORR (moved, added or dropped content), and at most MAX_RECOLOURED of cells whose chroma
# (rgb minus luminance, median shift removed) moved > CHROMA_STEP. Set on an 8-image pilot:
# faithful repaints corr 0.83-0.97, recoloured 0-0.4%; a cream-to-green infill repaint 2.3%.
GATE_PX = 16
MIN_CORR = 0.80
CHROMA_STEP = 30.0
MAX_RECOLOURED = 0.01


def project_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    raise SystemExit("pyproject.toml not found above scripts/")


def stage_prep(root: Path) -> None:
    from PIL import Image  # local stages only; remote runs on stdlib python3

    work = root / ".scratch/repaint"
    (work / "in").mkdir(parents=True, exist_ok=True)
    rows = (
        sqlite3.connect(root / "reports/catalog.sqlite")
        .execute(
            "select path from assets where action = 'ai_regen'"
            " and (tool like 'diffusion img2img%' or tool like 'alpha-aware foliage%') order by path"
        )
        .fetchall()
    )
    manifest = work / "manifest.tsv"
    # existing ids keep their paths (finished repaints are keyed by id); new rows are appended
    ids = dict(line.split("\t") for line in manifest.read_text().splitlines()) if manifest.exists() else {}
    known = set(ids.values())
    for (rel,) in rows:
        if rel not in known:
            ids[f"r{len(ids):04d}"] = rel
    manifest.write_text("".join(f"{k}\t{v}\n" for k, v in ids.items()))
    for k, rel in ids.items():
        dest = work / "in" / f"{k}.png"
        if not dest.exists():
            with Image.open(root / "hd" / Path(rel).with_suffix(".png")) as im:
                rgb = im.convert("RGB")
                rgb.thumbnail((WORK_PX, WORK_PX), Image.Resampling.LANCZOS)
                rgb.save(dest)
    print(f"{len(ids)} inputs")


def run_each(inputs: Path, out: Path, comfy_dir: Path, prefix: str, make: Callable[[Path], bytes]) -> None:
    """out/<name> = make(inputs/<name>) for each PNG not yet done; clears what ComfyUI kept."""
    out.mkdir(parents=True, exist_ok=True)
    for png in sorted(inputs.glob("*.png")):
        dest = out / png.name
        if dest.exists():
            continue
        t0 = time.monotonic()
        tmp = dest.with_name(dest.name + ".part")
        tmp.write_bytes(make(png))
        tmp.replace(dest)
        (comfy_dir / "input" / png.name).unlink(missing_ok=True)
        for made in (comfy_dir / "output").glob(f"{prefix}_*.png"):
            made.unlink()
        print(f"{prefix} {png.stem}\t{time.monotonic() - t0:.0f}s", flush=True)


def stage_remote(args: argparse.Namespace) -> None:
    comfy = Comfy(args.url)
    run_each(
        args.inputs,
        args.out,
        args.comfy,
        "qwen_edit",
        lambda png: edit(comfy, png, REPAINT_PROMPT, denoise=args.denoise),
    )
    run_each(
        args.out,
        args.up,
        args.comfy,
        "esrgan",
        lambda png: comfy.run(upscale_graph(comfy.upload(png), UPSCALE_MODEL), "out"),
    )


def gate(original: Path, repaint: Path, alpha: Path | None = None) -> tuple[float, float]:
    """(luminance correlation, recoloured cell share) of repaint vs original at GATE_PX.

    Both are composited onto black first: the original through its own alpha, the repaint
    through alpha's (the HD RGBA it replaces), so transparent and colour-keyed areas compare equal.
    """
    import numpy as np
    from PIL import Image

    def on_black(im: Image.Image, mask: Image.Image | None) -> Image.Image:
        black = Image.new("RGB", im.size)
        black.paste(im.convert("RGB"), mask=mask.resize(im.size) if mask is not None else None)
        return black

    with Image.open(original) as o, Image.open(repaint) as r:
        size = (GATE_PX, GATE_PX)
        ao = o.getchannel("A") if o.mode == "RGBA" else None
        if alpha is not None:
            with Image.open(alpha) as al:
                ar = al.getchannel("A") if al.mode == "RGBA" else None
        else:
            ar = None
        a = np.asarray(on_black(o, ao).resize(size, Image.Resampling.BOX)).astype(np.float64)
        b = np.asarray(on_black(r, ar).resize(size, Image.Resampling.BOX)).astype(np.float64)
    weights = np.array([0.299, 0.587, 0.114])
    la, lb = a @ weights, b @ weights
    corr = float(np.corrcoef(la.ravel(), lb.ravel())[0, 1]) if la.std() > 0 and lb.std() > 0 else 0.0
    shift = (b - lb[..., None]) - (a - la[..., None])
    moved = np.abs(shift - np.median(shift, axis=(0, 1))).max(axis=2)
    return corr, float((moved > CHROMA_STEP).mean())


def stage_install(root: Path, args: argparse.Namespace) -> None:
    import numpy as np
    from PIL import Image

    from upscale import check_upscale  # local only: pulls numpy/PIL

    work = root / ".scratch/repaint"
    for remote, local in ((args.remote_out, "out"), (args.remote_up, "up")):
        # rsync: transport, no in-process equivalent
        subprocess.run(["rsync", "-a", "--exclude=*.part", f"{args.host}:{remote}/", f"{work}/{local}/"], check=True)
    ids = dict(line.split("\t") for line in (work / "manifest.tsv").read_text().splitlines())
    report = root / "reports/repaint.tsv"
    done = {line.split("\t")[0] for line in report.read_text().splitlines()[1:]} if report.exists() else set()
    with report.open("a") as fh:
        if not done:
            fh.write("id\tpath\tstatus\tcorr\trecoloured\n")
        for pid, rel in ids.items():
            rep = work / "out" / f"{pid}.png"
            if pid in done or not rep.exists():
                continue
            corr, recoloured = gate(root / "original" / rel, rep, root / "hd" / Path(rel).with_suffix(".png"))
            ok = corr >= MIN_CORR and recoloured <= MAX_RECOLOURED
            if ok:
                up = work / "up" / f"{pid}.png"
                if not up.exists():
                    continue  # remote upscale pending; a later run installs it
                hd = root / "hd" / Path(rel).with_suffix(".png")
                keep = work / "esrgan" / Path(rel).with_suffix(".png")
                keep.parent.mkdir(parents=True, exist_ok=True)
                if not keep.exists():
                    shutil.copy2(hd, keep)
                with Image.open(keep) as prev, Image.open(up) as big, Image.open(rep) as small:
                    check_upscale(np.asarray(small.convert("RGB")), np.asarray(big.convert("RGB")), rel)
                    out = big.convert("RGB").resize(prev.size, Image.Resampling.LANCZOS)
                    if prev.mode == "RGBA":
                        out.putalpha(prev.getchannel("A"))
                    tmp = hd.with_name(hd.name + ".part")
                    out.save(tmp, format="PNG")
                    tmp.replace(hd)
            fh.write(f"{pid}\t{rel}\t{'ok' if ok else 'rejected'}\t{corr:.3f}\t{recoloured:.3f}\n")
            fh.flush()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    sub.add_parser("prep")
    r = sub.add_parser("remote")
    r.add_argument("--inputs", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--up", type=Path, required=True, help="x4 upscales of --out")
    r.add_argument("--comfy", type=Path, default=Path("comfyui"))
    r.add_argument(
        "--denoise",
        type=float,
        default=1.0,
        help="share of the sampling schedule run from the input latent (1.0 = full regeneration, default)",
    )
    r.add_argument("--url", default="http://127.0.0.1:8188")
    i = sub.add_parser("install")
    i.add_argument("--host", required=True)
    i.add_argument("--remote-out", required=True)
    i.add_argument("--remote-up", required=True)
    args = ap.parse_args()
    if args.stage == "prep":
        stage_prep(project_root())
    elif args.stage == "remote":
        stage_remote(args)
    else:
        stage_install(project_root(), args)


if __name__ == "__main__":
    main()
