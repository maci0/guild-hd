"""Rebuild every image in original/ as a lossless PNG in hd/, same relative path.

Usage: uv run scripts/upscale.py [--comfy URL] [--model NAME] [--out DIR] [--only PREFIX | --paths FILE] [--limit N]

x4 passes run through a ComfyUI server (UpscaleModelLoader + ImageUpscaleWithModel), e.g. a DGX
Spark through `ssh -N -L 18188:127.0.0.1:8188 spark2` and `--comfy http://127.0.0.1:18188`;
--model names a file in its models/upscale_models/. An output that fails check_upscale is dropped:
the image finishes with Lanczos from its last good pass and gets a row in reports/upscale-fallback.tsv.
Image classes:

  resources/textures/**.bmp  3D textures. Long side becomes TEXTURE_LONG_SIDE.
                             In textures of colour-keyed materials (materials.py)
                             pixels whose brightest channel is <= KEY_TOLERANCE
                             are transparent (the engine keys pure black only):
                             they are filled from neighbours before upscaling, the key mask is
                             scaled separately, and a texture with keyed pixels
                             is written RGBA with binary alpha. Wrap padding
                             keeps tiling textures seamless.
  gfx/<GFX>/**.png           Decoded 2D sprites (RGBA). Scaled by UI_SCALE with alpha.
  everything else *.bmp/png  UI bitmaps, maps, portraits. Scaled by UI_SCALE.

Existing outputs are skipped, so an interrupted run resumes.
"""

import argparse
import io
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
from PIL import Image, ImageFile

from comfy import Comfy, upscale_graph
from materials import color_keyed_textures

ESRGAN_FACTOR = 4
DEFAULT_MODEL = "RealESRGAN_x4plus.pth"  # xinntao/Real-ESRGAN v0.1.0, see repaint.UPSCALE_MODEL
TEXTURE_LONG_SIDE = 4096
UI_SCALE = 4
# shortcut: no ESRGAN pass on inputs above this, Lanczos finishes the scale; a 3rd pass on
# 2048px inputs costs hours for invented detail. Raise it if 32x textures look soft.
MAX_ESRGAN_INPUT = 1024
FINISH_THREADS = 8
KEY_THRESHOLD = 128  # upscaled key mask >= this is opaque
# Keyed foliage was painted over black; its near-black rim reads as a thick outline at
# 32x, so keyed textures also drop pixels whose brightest channel is <= this.
KEY_TOLERANCE = 24
IMAGE_SUFFIXES = {".bmp", ".png"}
FALLBACK_REPORT = Path("reports/upscale-fallback.tsv")  # images finished with Lanczos after a failed check
# realesrgan-ncnn-vulkan wrote black and exited 0 when its Vulkan device was lost, so every output
# is checked against its input (luminance of the output shrunk back). On 59 good x4plus repaint
# upscales (2026-12-06): mean shift <= 2.4, std ratio 0.92-1.05, correlation >= 0.97 for input std
# >= 16 but 0.944 at std 4.6, where removing the repaint's fine grid dominates. Black output has
# std ratio 0. Correlation is checked only from CORR_MIN_STD; the std ratio from FLAT_STD.
MAX_MEAN_SHIFT = 8.0
MIN_STD_RATIO = 0.5
MAX_STD_RATIO = 2.0
FLAT_STD = 1.0
CORR_MIN_STD = 10.0
UPSCALE_MIN_CORR = 0.90
# Shipped TEXTURES.bin has one truncated BMP (_DYNAMIC/Boden/Erde_high_2.bmp, 26 bytes
# short); its missing tail decodes as black. See docs/provenance.md.
ImageFile.LOAD_TRUNCATED_IMAGES = True

U8 = npt.NDArray[np.uint8]


@dataclass
class Job:
    src: Path
    dest: Path
    kind: str  # "texture" | "sprite" | "ui"
    rgb: U8  # current working image, HxWx3 uint8
    alpha: U8 | None  # source-resolution opacity, HxW uint8, None if fully opaque
    target: tuple[int, int]  # final (width, height)
    passes: int = 0
    fallback: str = ""  # why an x4 output failed check_upscale; the job then finishes with Lanczos


def project_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    raise SystemExit("pyproject.toml not found above scripts/")


def fill_transparent(rgb: U8, opaque: npt.NDArray[np.bool_], wrap: bool) -> U8:
    """Fill transparent pixels from opaque neighbours so upscaling does not bleed the key colour."""
    if opaque.all() or not opaque.any():
        return rgb
    filled = np.where(opaque[..., None], rgb, 0).astype(np.float64)
    known = opaque.copy()
    shifts = ((0, 1), (0, -1), (1, 1), (1, -1))
    while not known.all():
        total = np.zeros_like(filled)
        count = np.zeros(known.shape)
        for axis, step in shifts:
            k = np.roll(known, step, axis)
            v = np.roll(filled, step, axis)
            if not wrap:  # np.roll wraps; mask the wrapped edge for non-tiling images
                edge = [slice(None)] * 2
                edge[axis] = slice(0, 1) if step == 1 else slice(-1, None)
                k = k.copy()
                k[tuple(edge)] = False
            total += np.where(k[..., None], v, 0)
            count += k
        grow = ~known & (count > 0)
        filled[grow] = total[grow] / count[grow][:, None]
        known |= grow
    return filled.round().astype(np.uint8)


def load_job(src: Path, rel: Path, hd: Path, keyed: set[str]) -> Job:
    image = Image.open(src)
    image.load()
    rel_parts = [p.lower() for p in rel.parts]
    if rel_parts[:2] == ["resources", "textures"]:
        rgb = np.asarray(image.convert("RGB"))
        opaque = rgb.max(axis=2) > KEY_TOLERANCE if src.stem.lower() in keyed else np.ones(rgb.shape[:2], bool)
        w, h = image.size
        s = TEXTURE_LONG_SIDE / max(w, h)
        target = (round(w * s), round(h * s))
        return Job(
            src,
            hd / rel.with_suffix(".png"),
            "texture",
            fill_transparent(rgb, opaque, wrap=True),
            None if opaque.all() else np.where(opaque, 255, 0).astype(np.uint8),
            target,
        )
    rgba = np.asarray(image.convert("RGBA"))
    alpha = rgba[..., 3]
    opaque = alpha > 0
    target = (image.size[0] * UI_SCALE, image.size[1] * UI_SCALE)
    kind = "sprite" if rel_parts[0] == "gfx" and src.suffix.lower() == ".png" else "ui"
    return Job(
        src,
        hd / rel.with_suffix(".png"),
        kind,
        fill_transparent(rgba[..., :3], opaque, wrap=False),
        None if (alpha == 255).all() else alpha.copy(),
        target,
    )


def pad_for(job: Job) -> int:
    return max(4, max(job.rgb.shape[:2]) // 16) if job.kind == "texture" else 0


def check_upscale(src: npt.NDArray[np.uint8], out: npt.NDArray[np.uint8], name: str) -> None:
    """Raise unless out (an ESRGAN upscale of src, both RGB) shrunk back to src's size matches src."""
    weights = np.array([0.299, 0.587, 0.114])
    a = src.astype(np.float64) @ weights
    small = Image.fromarray(out).resize((src.shape[1], src.shape[0]), Image.Resampling.BOX)
    b = np.asarray(small).astype(np.float64) @ weights
    ok = abs(a.mean() - b.mean()) <= MAX_MEAN_SHIFT
    if a.std() >= FLAT_STD:
        ok = ok and MIN_STD_RATIO <= b.std() / a.std() <= MAX_STD_RATIO
    if a.std() >= CORR_MIN_STD:
        ok = ok and np.corrcoef(a.ravel(), b.ravel())[0, 1] >= UPSCALE_MIN_CORR
    if not ok:
        raise RuntimeError(f"ESRGAN output for {name} does not match its input")


def esrgan_pass(jobs: list[Job], comfy: Comfy, model: str, work: Path) -> None:
    """One x4 pass of every job through ComfyUI."""
    work.mkdir(parents=True, exist_ok=True)
    for job in jobs:
        p = pad_for(job)
        img = np.pad(job.rgb, ((p, p), (p, p), (0, 0)), mode="wrap") if p else job.rgb
        src = work / f"upscale_{os.getpid()}.png"  # unique upload name per local run
        Image.fromarray(img).save(src, compress_level=1)
        with Image.open(io.BytesIO(comfy.run(upscale_graph(comfy.upload(src), model), "out"))) as im:
            out = np.asarray(im.convert("RGB"))
        p = pad_for(job) * ESRGAN_FACTOR
        out = out[p : out.shape[0] - p, p : out.shape[1] - p] if p else out
        try:
            check_upscale(job.rgb, out, f"{job.dest} ({model})")
        except RuntimeError as exc:
            job.fallback = str(exc)
            print(f"  fallback to Lanczos: {exc}", flush=True)
            continue
        job.rgb = out
        job.passes += 1


def finish(job: Job) -> None:
    rgb = np.asarray(Image.fromarray(job.rgb).resize(job.target, Image.Resampling.LANCZOS))
    alpha = None
    if job.alpha is not None:
        alpha = np.asarray(Image.fromarray(job.alpha).resize(job.target, Image.Resampling.BICUBIC))
    job.dest.parent.mkdir(parents=True, exist_ok=True)
    if job.kind == "texture" and alpha is not None:
        alpha = np.where(alpha >= KEY_THRESHOLD, 255, 0).astype(np.uint8)  # colour key is binary
    image = Image.fromarray(np.dstack([rgb, alpha]), "RGBA") if alpha is not None else Image.fromarray(rgb, "RGB")
    tmp = job.dest.with_name(job.dest.name + ".part")  # resume treats any existing dest as done
    image.save(tmp, format="PNG")
    tmp.replace(job.dest)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--comfy", default="http://127.0.0.1:8188", help="ComfyUI server URL")
    ap.add_argument("--model", default=DEFAULT_MODEL, help=f"x4 model in ComfyUI (default {DEFAULT_MODEL})")
    ap.add_argument("--out", type=Path, default=None, help="output root (default hd/)")
    ap.add_argument("--batch", type=int, default=64, help="images loaded and finished together (default 64)")
    ap.add_argument("--limit", type=int, default=0, help="stop after N images (0 = all)")
    ap.add_argument("--only", default="", help="relative path prefix inside original/, e.g. resources/textures")
    ap.add_argument("--paths", type=Path, help="file of original/-relative image paths, one per line")
    args = ap.parse_args()
    root = project_root()
    original, work = root / "original", root / ".scratch" / "upscale-work"
    hd = args.out.resolve() if args.out else root / "hd"
    comfy = Comfy(args.comfy)
    if not original.is_dir():
        raise SystemExit("original/ missing; run scripts/extract.py first")

    if args.paths:
        srcs = [original / line for line in args.paths.read_text().splitlines() if line]
        if missing := [str(s) for s in srcs if not s.is_file()]:
            raise SystemExit(f"--paths: not in original/: {missing[:5]}")
    else:
        srcs = [s for s in sorted((original / args.only).rglob("*")) if s.is_file()]
    pending = []
    for src in srcs:
        if src.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        rel = src.relative_to(original)
        if not (hd / rel.with_suffix(".png")).exists():
            pending.append((src, rel))
    if args.limit:
        pending = pending[: args.limit]
    print(f"{len(pending)} images to build")
    keyed, unreadable = color_keyed_textures(original)
    print(f"{len(keyed)} colour-keyed textures; {len(unreadable)} BGFs unreadable for material flags")
    for path, err in unreadable:
        print(f"  {path.relative_to(original)}: {err}")

    for start in range(0, len(pending), args.batch):
        jobs = [load_job(src, rel, hd, keyed) for src, rel in pending[start : start + args.batch]]
        while todo := [
            j
            for j in jobs
            if not j.fallback
            and (j.passes == 0 or max(j.rgb.shape[:2]) <= MAX_ESRGAN_INPUT)
            and max(j.rgb.shape[:2]) < max(j.target)
        ]:
            esrgan_pass(todo, comfy, args.model, work)
        with ThreadPoolExecutor(FINISH_THREADS) as pool:  # Pillow resize and PNG encode release the GIL
            list(pool.map(finish, jobs))
        if failed := [j for j in jobs if j.fallback]:
            new = not (root / FALLBACK_REPORT).exists()
            with (root / FALLBACK_REPORT).open("a") as fh:
                if new:
                    fh.write("dest\tmodel\tesrgan_passes\treason\n")
                for j in failed:
                    fh.write(f"{j.dest.relative_to(root)}\t{args.model}\t{j.passes}\t{j.fallback}\n")
        print(f"  {min(start + args.batch, len(pending))}/{len(pending)}", flush=True)


if __name__ == "__main__":
    main()
