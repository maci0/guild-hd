"""Fit paired Blender building views and their duplicate cells into a review tree."""

import argparse
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from masters import TOWN_MARKERS, dimensions, sprite_scene, town_slot
from PIL import Image, ImageFilter, ImageOps
from rendered_ui import GFX, fit

from models import project_root


def atlas(render: Image.Image) -> Image.Image:
    """Print warm ink and a two-tone keyline around the rendered map silhouette."""
    alpha = render.getchannel("A")
    size = (render.width // 4, render.height // 4)
    # Work at quarter resolution for the outer curves. Keep the interior at
    # render resolution so individual tiles and windows survive the ink pass.
    mask = alpha.resize(size, Image.Resampling.BOX)

    def stroke(radius: int) -> Image.Image:
        grown = mask.filter(ImageFilter.MaxFilter(2 * radius + 1)).filter(ImageFilter.GaussianBlur(1.2))
        return grown.resize(render.size, Image.Resampling.BICUBIC)

    print_layer = Image.new("RGBA", render.size, "#e9c784")
    print_layer.putalpha(stroke(18))
    print_layer.paste("#20160e", (0, 0, *render.size), stroke(8))
    grey = render.convert("L").filter(ImageFilter.UnsharpMask(radius=5, percent=128, threshold=4))
    tone = ImageOps.colorize(grey, "#150f0b", "#ffe2a4", mid="#bd925a", blackpoint=31, midpoint=106, whitepoint=224)
    print_layer.paste(tone, mask=alpha)
    return print_layer


def cell(bank: str, i: int) -> Path:
    folder = bank if i < 64 else bank + "+64"
    return GFX / folder / f"{folder}_{i % 64}.png"


def cells():
    for bank in ("GEB", "MAP"):
        for i in range(88):
            if bank == "GEB" and i in TOWN_MARKERS:
                continue
            yield bank, i, town_slot(bank, i)


def stage(raw: Path, dest: Path, slots: set[int]) -> None:
    original = project_root() / "original"
    scenes = {}
    frames = []
    unknown = slots - {s for _, _, s in cells()}
    if unknown:
        raise ValueError(f"No independent scene for {unknown}")
    for bank, i, slot in cells():
        if slots and slot not in slots:
            continue
        rel = cell(bank, i)
        src = original / rel
        if i != slot and src.read_bytes() != (original / cell(bank, slot)).read_bytes():
            raise ValueError(f"Distinct artwork in {rel}")
        frame = raw / f"{slot}-{bank}.png"
        if dimensions(frame) != (8192, 8192):
            raise ValueError(f"Expected square 8K frame {frame}")
        frames.append((src, frame))
        path = dest / "hd/ultra" / sprite_scene(rel)
        if path.exists():
            raise FileExistsError(path)
        scenes[path] = raw / f"{slot}.blend"
    with ProcessPoolExecutor(4) as pool:
        jobs = [
            pool.submit(fit, src, frame, dest, atlas if src.parent.name.startswith("MAP") else None)
            for src, frame in frames
        ]
        for job in jobs:
            job.result()
    for path, scene in scenes.items():
        shutil.copy2(scene, path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("slots", nargs="*", type=int)
    args = parser.parse_args()
    stage(args.raw, args.dest, set(args.slots))
