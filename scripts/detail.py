"""Build shared 8K colour masters and a double-resolution UI from the HD catalog."""

import argparse
import sqlite3
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from controls import BANKS, draw
from masters import sprite_scene
from PIL import Image, ImageFilter

from models import project_root


def enlarge(im: Image.Image, tile: bool) -> Image.Image:
    # Filter through the opposite edge on repeating materials. Sprite edges never wrap.
    pad = 8 if tile else 0
    w, h = im.size
    if pad:
        im = Image.fromarray(np.pad(np.asarray(im), ((pad, pad), (pad, pad), (0, 0)), mode="wrap"))
    rgb = im.convert("RGB").filter(ImageFilter.UnsharpMask(radius=1.8, percent=45, threshold=3))
    rgb = rgb.resize((2 * im.width, 2 * im.height), Image.Resampling.BICUBIC)
    if im.mode == "RGBA":
        # The game uses a binary colour key on textures. UI alpha has antialiased edges.
        mode = Image.Resampling.NEAREST if tile else Image.Resampling.BICUBIC
        rgb.putalpha(im.getchannel("A").resize(rgb.size, mode))
    if pad:
        return rgb.crop((2 * pad, 2 * pad, 2 * (w + pad), 2 * (h + pad)))
    return rgb


def surface(rgb: Image.Image, path: Path) -> Image.Image:
    """Fine fibres, weave or mineral grain on identified materials, neutral on painted art."""
    kind = path.parent.name.lower()
    if kind not in ("holz", "stein", "stoffe", "metalle", "pergamente", "stuck", "grounds"):
        return rgb
    rng = np.random.default_rng(zlib.crc32(path.name.encode()))
    noise = rng.standard_normal((1024, 1024), dtype=np.float32)
    if kind == "holz":
        # Follow the dominant grain direction instead of running across the boards.
        sample = np.asarray(rgb.resize((256, 256)).convert("L"), dtype=float)
        axis = int(np.abs(np.diff(sample, axis=0)).mean() > np.abs(np.diff(sample, axis=1)).mean())
        for step in (1, 2, 4, 8):
            noise = (noise + np.roll(noise, step, axis=axis)) * 0.7071
    elif kind == "stoffe":
        y, x = np.ogrid[:1024, :1024]
        noise += np.cos(x * np.pi / 4) * np.cos(y * np.pi / 4) * 2
    elif kind == "metalle":
        noise *= 0.5
    else:
        noise += 0.5 * (np.roll(noise, 1, 0) + np.roll(noise, 1, 1))
    grain = np.rint(noise * 2).astype(np.int16)
    px = np.array(rgb)
    for y in range(0, rgb.height, 1024):
        for x in range(0, rgb.width, 1024):
            block = px[y : y + 1024, x : x + 1024, :3]
            block[:] = np.clip(block + grain[: block.shape[0], : block.shape[1], None], 0, 255)
    return Image.fromarray(px)


def finish(rel: str) -> None:
    root = project_root()
    path = Path(rel).with_suffix(".png")
    dest = root / "hd/ultra" / path
    if dest.exists():
        return
    with Image.open(root / "hd" / path) as im:
        tile = path.parts[0] == "resources"
        if not tile and sprite_scene(dest).is_file():
            with Image.open(root / "hd/ultra/masters" / path) as master:
                out = master.resize((2 * im.width, 2 * im.height), Image.Resampling.LANCZOS)
        elif path.parent.name in BANKS:
            draw(dest, (2 * im.width, 2 * im.height))
            return
        else:
            out = enlarge(im, tile)
        if tile:
            out = surface(out, path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(".part")
    out.save(part, format="PNG", compress_level=1)
    part.replace(dest)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    db = sqlite3.connect(project_root() / "reports/catalog.sqlite")
    rows = db.execute(
        "select path from assets where kind in ('texture','sprite','ui_bitmap') order by used_by_models desc, path"
    )
    with ProcessPoolExecutor(args.workers) as pool:
        for i, _ in enumerate(pool.map(finish, [r[0] for r in rows]), 1):
            if i % 100 == 0:
                print(i, flush=True)


if __name__ == "__main__":
    main()
