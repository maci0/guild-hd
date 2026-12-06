"""Rebuild every image in original/ as a lossless PNG in hd/, same relative path.

Usage: uv run scripts/upscale.py ESRGAN_BIN [--gpus 0,1] [--only PREFIX] [--limit N]

ESRGAN_BIN is realesrgan-ncnn-vulkan (models/ next to it). Image classes:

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
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
from PIL import Image, ImageFile

from materials import color_keyed_textures

ESRGAN_FACTOR = 4
ESRGAN_MODEL = "realesrgan-x4plus"
TEXTURE_LONG_SIDE = 4096
UI_SCALE = 4
# shortcut: no ESRGAN pass on inputs above this, Lanczos finishes the scale; a 3rd pass on
# 2048px inputs costs hours for invented detail. Raise it if 32x textures look soft.
MAX_ESRGAN_INPUT = 1024
# ncnn OpenMP threads spin on the CPU during GPU work; inference needs few (shared host).
ESRGAN_CPU_THREADS = 2
FINISH_THREADS = 8
KEY_THRESHOLD = 128  # upscaled key mask >= this is opaque
# Keyed foliage was painted over black; its near-black rim reads as a thick outline at
# 32x, so keyed textures also drop pixels whose brightest channel is <= this.
KEY_TOLERANCE = 24
IMAGE_SUFFIXES = {".bmp", ".png"}
# realesrgan-ncnn-vulkan writes black and exits 0 when its Vulkan device is lost, so every output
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
        raise RuntimeError(f"ESRGAN output for {name} does not match its input (lost Vulkan device? check -g)")


def esrgan_pass(jobs: list[Job], esrgan: Path, gpus: str, work: Path) -> None:
    """One x4 pass over all jobs in a single process, so the model loads once."""
    src_dir, dst_dir = work / "in", work / "out"
    for d in (src_dir, dst_dir):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
    for i, job in enumerate(jobs):
        p = pad_for(job)
        img = np.pad(job.rgb, ((p, p), (p, p), (0, 0)), mode="wrap") if p else job.rgb
        Image.fromarray(img).save(src_dir / f"{i}.png", compress_level=1)
    n = len(gpus.split(","))
    subprocess.run(
        [
            str(esrgan),
            "-i",
            str(src_dir),
            "-o",
            str(dst_dir),
            "-n",
            ESRGAN_MODEL,
            "-m",
            str(esrgan.parent / "models"),
            "-g",
            gpus,
            "-j",
            f"2:{','.join(['2'] * n)}:2",
            "-f",
            "png",
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env={**os.environ, "OMP_NUM_THREADS": str(ESRGAN_CPU_THREADS)},
    )
    for i, job in enumerate(jobs):
        out = np.asarray(Image.open(dst_dir / f"{i}.png").convert("RGB"))
        p = pad_for(job) * ESRGAN_FACTOR
        out = out[p : out.shape[0] - p, p : out.shape[1] - p] if p else out
        check_upscale(job.rgb, out, str(job.dest))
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
    ap.add_argument("esrgan", type=Path, help="realesrgan-ncnn-vulkan binary")
    ap.add_argument("--gpus", default="0", help="Vulkan device ids, comma separated (default 0)")
    ap.add_argument("--batch", type=int, default=64, help="images per ESRGAN invocation (default 64)")
    ap.add_argument("--limit", type=int, default=0, help="stop after N images (0 = all)")
    ap.add_argument("--only", default="", help="relative path prefix inside original/, e.g. resources/textures")
    args = ap.parse_args()
    esrgan = args.esrgan.resolve()
    if not esrgan.is_file():
        raise SystemExit(f"not found: {esrgan}")
    root = project_root()
    original, hd, work = root / "original", root / "hd", root / ".scratch" / "upscale-work"
    if not original.is_dir():
        raise SystemExit("original/ missing; run scripts/extract.py first")

    pending = []
    for src in sorted((original / args.only).rglob("*")):
        if src.suffix.lower() not in IMAGE_SUFFIXES or not src.is_file():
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
            if (j.passes == 0 or max(j.rgb.shape[:2]) <= MAX_ESRGAN_INPUT) and max(j.rgb.shape[:2]) < max(j.target)
        ]:
            esrgan_pass(todo, esrgan, args.gpus, work)
        with ThreadPoolExecutor(FINISH_THREADS) as pool:  # Pillow resize and PNG encode release the GIL
            list(pool.map(finish, jobs))
        print(f"  {min(start + args.batch, len(pending))}/{len(pending)}", flush=True)


if __name__ == "__main__":
    main()
