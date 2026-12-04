"""Height and normal maps for the tiling textures, derived from the HD colour textures.

Usage: uv run scripts/pbr_maps.py [--limit N]     (needs reports/catalog.sqlite)

Inputs: catalog rows whose tool is the PBR material generator (tiling materials), read from
hd/<path>.png. Height is the texture's luminance with low frequencies removed (a Gaussian
high-pass of HIGHPASS_SIGMA px, done by FFT so it wraps like the tiling texture): lighting
gradients and large colour patches are not relief. The normal map is the height's wrapped
central-difference gradient, tangent space, OpenGL / glTF convention (green = up).

Assumes darker means deeper. Dark stains and painted patterns become false dents; that is the
known limit of this method (docs/regen.md). Writes hd/<path>_height.png (16-bit grey) and
hd/<path>_normal.png (8-bit RGB) at WORK_PX; existing outputs are skipped.
"""

import argparse
import sqlite3
from pathlib import Path

import numpy as np
import numpy.typing as npt
from PIL import Image

WORK_PX = 2048  # normal maps rarely need full 4096; halves memory and disk
HIGHPASS_SIGMA = 48.0  # px at WORK_PX: features wider than ~1/40 of the tile are shading, not relief
HEIGHT_CLIP = (1.0, 99.0)  # percentiles mapped to height 0..1
STRENGTH = 6.0  # gradient scale: test materials tilt a median 0-19 deg, p95 14-53 deg (docs/regen.md)

F = npt.NDArray[np.float64]


def project_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    raise SystemExit("pyproject.toml not found above scripts/")


def height_from_colour(rgb: npt.NDArray[np.uint8]) -> F:
    lum = rgb.astype(np.float64) @ np.array([0.2126, 0.7152, 0.0722]) / 255.0
    fy = np.fft.fftfreq(lum.shape[0])[:, None]
    fx = np.fft.fftfreq(lum.shape[1])[None, :]
    lowpass = np.exp(-2 * (np.pi * HIGHPASS_SIGMA) ** 2 * (fx**2 + fy**2))
    detail = np.real(np.fft.ifft2(np.fft.fft2(lum) * (1 - lowpass)))
    lo, hi = np.percentile(detail, HEIGHT_CLIP)
    return np.asarray(np.clip((detail - lo) / max(hi - lo, 1e-9), 0, 1), np.float64)


def normal_from_height(h: F) -> npt.NDArray[np.uint8]:
    dcol = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) / 2
    drow = (np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)) / 2
    # tangent space n ~ (-dh/du, -dh/dv, 1) with v up; image rows run down, so dh/dv = -dh/drow
    n = np.dstack([-dcol * STRENGTH, drow * STRENGTH, np.ones_like(h)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    return np.asarray(np.round((n + 1) * 127.5), np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    root = project_root()
    rows = (
        sqlite3.connect(root / "reports/catalog.sqlite")
        .execute("select path from assets where action = 'ai_regen' and tool like 'PBR%' order by path")
        .fetchall()
    )
    done = 0
    for (rel,) in rows[: args.limit or None]:
        src = root / "hd" / Path(rel).with_suffix(".png")
        normal = src.with_name(src.stem + "_normal.png")
        height = src.with_name(src.stem + "_height.png")
        if normal.exists() and height.exists():
            continue
        with Image.open(src) as im:
            rgb = np.asarray(im.convert("RGB").resize((WORK_PX, WORK_PX), Image.Resampling.LANCZOS))
        h = height_from_colour(rgb)
        Image.fromarray(np.round(h * 65535).astype(np.uint16)).save(height)
        Image.fromarray(normal_from_height(h), "RGB").save(normal)
        done += 1
        if done % 100 == 0:
            print(f"  {done}", flush=True)
    print(f"{done} written of {len(rows)}")


if __name__ == "__main__":
    main()
