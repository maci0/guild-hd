"""Place native Blender frames into the inventory, portrait and background banks."""

import argparse
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from collection_manifest import specification
from masters import SHARED_CELLS, dimensions, sprite_scene, target
from PIL import Image
from rendered_ui import GFX, fit

from models import project_root


def link(src: Path, dest: Path):
    dest.parent.mkdir(exist_ok=True, parents=True)
    try:
        os.link(src, dest)
    except FileExistsError:
        raise
    except OSError:
        with src.open("rb") as source, dest.open("xb") as copy:
            shutil.copyfileobj(source, copy)


def stage(raw: Path, reference: Path, dest: Path, row: str):
    p, style, _ = specification(row)
    if sprite_scene(p) != p.with_suffix(".blend"):
        raise ValueError(f"No independent scene for {p}")
    frame = raw / p
    hd = Path("hd")
    ultra = hd / "ultra"
    master = ultra / "masters"
    blend = ultra / sprite_scene(p)
    if not frame.with_suffix(".blend").is_file():
        raise FileNotFoundError(frame.with_suffix(".blend"))
    originals = project_root() / "original"
    size = target(dimensions(reference / ultra / p))
    if size != dimensions(reference / master / p) or max(dimensions(frame)) != 8192:
        raise ValueError(f"Unexpected size for {p}")
    aliases = [GFX / key.rsplit("_", 1)[0] / (key + ".png") for key, value in SHARED_CELLS.items() if value == p.stem]
    for other in aliases:
        if (originals / p).read_bytes() != (originals / other).read_bytes():
            raise ValueError(f"Distinct original {other}")
        if any(
            dimensions(reference / root / p) != dimensions(reference / root / other) for root in (hd, ultra, master)
        ):
            raise ValueError(f"Distinct cell size {other}")
    if style in {"prop", "model"}:
        if dimensions(frame) != (8192, 8192):
            raise ValueError(frame)
        fit(originals / p, frame, dest)
    else:
        if dimensions(frame) != size:
            raise ValueError(frame)
        with Image.open(frame) as render:
            if render.mode != "RGBA" or not render.getbbox():
                raise ValueError(f"Invalid frame {frame}")
            link(frame, dest / master / p)
            for folder in (ultra, hd):
                result = render.resize(dimensions(reference / folder / p), Image.Resampling.LANCZOS, reducing_gap=3)
                path = dest / folder / p
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as fp:
                    result.save(fp, "PNG", compress_level=1)
    for other in aliases:
        for folder in (master, ultra, hd):
            link(dest / folder / p, dest / folder / other)
    link(frame.with_suffix(".blend"), dest / blend)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    with ProcessPoolExecutor(5) as pool:
        jobs = [
            pool.submit(stage, args.raw, args.reference, args.dest, row)
            for row in args.manifest.read_text().splitlines()
        ]
        for job in jobs:
            job.result()
