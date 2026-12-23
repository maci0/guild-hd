"""Pack glTF tangent normals and occlusion/roughness/metalness for the entire texture library."""

import argparse
import shutil
import sqlite3
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from models import project_root
from pbr_maps import normal_from_height


def blur(im: Image.Image, radius: int) -> Image.Image:
    pad = radius * 4
    padded = Image.fromarray(np.pad(np.asarray(im), pad, mode="wrap"))
    return padded.filter(ImageFilter.GaussianBlur(radius)).crop((pad, pad, pad + im.width, pad + im.height))


def build(src: Path, dest: Path) -> None:
    normal = dest.with_name(dest.stem + "_normal.png")
    orm = dest.with_name(dest.stem + "_orm.png")
    dest.parent.mkdir(parents=True, exist_ok=True)
    maps = {k: src.with_name(f"{src.stem}_chord_{k}.png") for k in ("height", "normal", "roughness", "metalness")}
    relief = dest.with_name(dest.stem + "_height.png")
    if normal.exists() and orm.exists() and relief.exists():
        return
    if all(p.exists() for p in maps.values()):
        if not relief.exists():
            part = relief.with_suffix(".part")
            shutil.copyfile(maps["height"], part)
            part.replace(relief)
        if normal.exists() and orm.exists():
            return
        with Image.open(maps["normal"]) as im:
            n = np.array(im.convert("RGB"))
        n[..., 1] = 255 - n[..., 1]  # CHORD DirectX to glTF, as in models.chord_maps
        height, rough, metal = [Image.open(maps[k]).convert("L") for k in ("height", "roughness", "metalness")]
    else:
        with Image.open(src) as im:
            im.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
            lum = im.convert("L")
        # Subtle local relief only. Broad changes in albedo are usually painted illumination.
        detail = np.asarray(lum, dtype=float) - np.asarray(blur(lum, 6))
        h = np.clip(0.5 + detail / 510, 0, 1)
        height = Image.fromarray(np.rint(h * 255).astype(np.uint8))
        n = normal_from_height(h)
        rough = Image.fromarray(np.clip(185 - detail * 0.45, 130, 235).astype(np.uint8))
        metal = Image.new("L", lum.size)
        height.save(relief)
    cavity = np.asarray(blur(height, 4), dtype=float) - np.asarray(height)
    ao = Image.fromarray(np.clip(255 - cavity * 1.5, 196, 255).astype(np.uint8))
    for image, path in ((Image.fromarray(n), normal), (Image.merge("RGB", (ao, rough, metal)), orm)):
        part = path.with_suffix(".part")
        image.save(part, format="PNG", compress_level=1)
        part.replace(path)


def finish(rel: str) -> None:
    hd = project_root() / "hd"
    path = Path(rel).with_suffix(".png")
    build(hd / path, hd / "ultra/maps" / path)
    swatch = hd.parent / ".scratch/swatches" / path.with_suffix(".rgba")
    if not swatch.is_file():
        swatch.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(hd / path) as im:
            im.thumbnail((128, 128), Image.Resampling.BOX)
            tile = Image.new("RGBA", (128, 128))
            tile.paste(im, ((128 - im.width) // 2, (128 - im.height) // 2))
            swatch.write_bytes(tile.tobytes())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    db = sqlite3.connect(project_root() / "reports/catalog.sqlite")
    paths = db.execute("select path from assets where kind = 'texture' order by used_by_models desc, path")
    with ProcessPoolExecutor(args.workers) as pool:
        for i, _ in enumerate(pool.map(finish, [r[0] for r in paths]), 1):
            if i % 100 == 0:
                print(i, flush=True)


if __name__ == "__main__":
    main()
