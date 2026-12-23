"""Individual full-resolution 2D masters. Retain the same-scale sprite banks for layout."""

import argparse
import os
import sqlite3
import struct
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cairosvg
from PIL import Image

from models import project_root

ULTRA = project_root() / "hd/ultra"
EDGE = 8192


def dimensions(p: Path) -> tuple[int, int]:
    # Some existing background images exceed Pillow's safe decode size.
    with p.open("rb") as f:
        head = f.read(24)
    if head[:8] != b"\x89PNG\r\n\x1a\n" or head[12:16] != b"IHDR":
        raise ValueError(f"Invalid PNG: {p}")
    return struct.unpack(">II", head[16:])


def target(size: tuple[int, int]) -> tuple[int, int]:
    w, h = size
    if min(w, h) < 1:
        raise ValueError("empty image dimension")
    if max(size) >= EDGE:
        return size
    return max(1, round(w * EDGE / max(size))), max(1, round(h * EDGE / max(size)))


# Slot order follows extract.py's AGebConverter. Aliases are byte-identical
# decoded cells in each bank. The five red crosses only occur in GEB.
TOWN_MARKERS = {0, 40, 68, 69, 70}


def town_slot(bank: str, i: int) -> int:
    if bank == "MAP" and i in TOWN_MARKERS:
        return 4
    if 59 <= i <= 67:
        return 56 + (i - 56) % 3
    return 29 if i == 87 else i


# Byte-identical OBJ and portrait cells in the decoded English banks.
SHARED_CELLS = {
    "OBJ+128_19": "OBJ+128_18",
    "OBJ+128_20": "OBJ+128_18",
    "OBJ+128_21": "OBJ+128_18",
    "OBJ+128_22": "OBJ+128_18",
    "OBJ+128_23": "OBJ+128_18",
    "OBJ+128_34": "OBJ+128_16",
    "OBJ+192_38": "OBJ+192_37",
    "OBJ+192_56": "OBJ+192_19",
    "OBJ+256_18": "OBJ+256_17",
    "OBJ+256_19": "OBJ+256_17",
    "OBJ+256_53": "OBJ+256_52",
    "OBJ+256_54": "OBJ+256_52",
    "OBJ+320_3": "OBJ+192_19",
    "OBJ+384_16": "OBJ+320_9",
    "OBJ+64_23": "OBJ+192_17",
    "OBJ+64_34": "OBJ+320_16",
    "OBJ+64_35": "OBJ+64_17",
    "OBJ+64_36": "OBJ+128_56",
    "OBJ+732_1": "OBJ+320_45",
    "OBJ+732_11": "OBJ+448_25",
    "OBJ+732_14": "OBJ+320_60",
    "OBJ+732_15": "OBJ+320_61",
    "OBJ+732_2": "OBJ+320_48",
    "OBJ+732_23": "OBJ+320_63",
    "OBJ+732_24": "OBJ+384_0",
    "OBJ+732_25": "OBJ+384_1",
    "OBJ+732_26": "OBJ+384_2",
    "OBJ+732_27": "OBJ+384_3",
    "OBJ+732_29": "OBJ+384_5",
    "OBJ+732_30": "OBJ+384_6",
    "OBJ+732_31": "OBJ+384_7",
    "OBJ+732_32": "OBJ+384_8",
    "OBJ+732_34": "OBJ+384_10",
    "OBJ+732_4": "OBJ+320_53",
    "OBJ+732_48": "OBJ+384_18",
    "OBJ+732_49": "OBJ+384_19",
    "OBJ+732_51": "OBJ+384_21",
    "OBJ+732_52": "OBJ+384_22",
    "OBJ_25": "OBJ+64_46",
    "OBJ_42": "OBJ+256_22",
    "OBJ_50": "OBJ+256_17",
    "OBJ_9": "OBJ+256_16",
    "_CHARACTER_ICONS+64_48": "_CHARACTER_ICONS+128_6",
    "_CHARACTER_ICONS+64_62": "_CHARACTER_ICONS+128_7",
}


def sprite_scene(src: Path) -> Path:
    if (shared := SHARED_CELLS.get(src.stem)) and src.parent.name == src.stem.rsplit("_", 1)[0]:
        return src.parent.parent / shared.rsplit("_", 1)[0] / (shared + ".blend")
    if src.parent.name in ("GEB", "MAP", "GEB+64", "MAP+64"):
        bank = src.parent.name
        index = int(src.stem.rsplit("_", 1)[1]) + (64 if "+" in bank else 0)
        slot = town_slot(bank[:3], index)
        folder = "GEB+64" if slot >= 64 else "GEB"
        return src.parent.parent / folder / f"{folder}_{slot % 64}.blend"
    if src.parent.name == "_MISC":
        i = int(src.stem.rsplit("_", 1)[1])
        if 2 <= i < 32:
            return src.with_name(f"_MISC_{i - i % 2}.blend")
    if src.parent.name in (
        "_HAMMER",
        "_SPITZHACKE",
        "_PANEL_KOMPASS",
        "_PANEL_MINUTEN",
        "_PANEL_STUNDEN",
        "_LUPE",
        "_FRAGEZEICHEN",
    ):
        return src.with_name(src.parent.name + ".blend")
    return src.with_suffix(".blend")


def master(rel: Path) -> None:
    src = ULTRA / rel
    dest = ULTRA / "masters" / rel
    w, h = dimensions(src)
    size = target((w, h))
    if dest.exists():
        if dimensions(dest) != size:
            raise ValueError(f"Wrong master size: {dest}")
        return
    if sprite_scene(src).is_file():
        raise FileNotFoundError(f"Rebuild {dest} from {sprite_scene(src)} following docs/regen.md")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if size == (w, h):
        os.link(src, dest)
        return
    part = dest.with_suffix(".part")
    if src.parent.name.startswith("_FONT"):
        from fonts import render_cell

        stem = src.parent.name
        bank = int(stem.split("+")[1]) if "+" in stem else 0
        font = ULTRA / "gfx/fonts" / (stem.replace("+", "_") + "_Gold.otf")
        render_cell(project_root() / "original" / rel, part, size, font, bank)
    elif src.with_suffix(".svg").is_file():
        cairosvg.svg2png(
            url=str(src.with_suffix(".svg")), write_to=str(part), output_width=size[0], output_height=size[1]
        )
    else:
        with Image.open(src) as im:
            # Pillow filters RGBA in premultiplied form to keep hidden RGB out of edges.
            im.resize(size, Image.Resampling.LANCZOS).save(part, "PNG", compress_level=1)
    if dimensions(part) != size:
        raise ValueError(f"Wrong output size: {part}")
    part.replace(dest)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--skip-fonts", action="store_true")
    args = ap.parse_args()
    db = sqlite3.connect(project_root() / "reports/catalog.sqlite")
    files = [
        Path(p).with_suffix(".png")
        for (p,) in db.execute("select path from assets where kind in ('sprite','ui_bitmap') order by path")
        if not (args.skip_fonts and "/_FONT" in p)
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        for i, _ in enumerate(pool.map(master, files), 1):
            if i % 100 == 0:
                print(f"{i}/{len(files)}", flush=True)


if __name__ == "__main__":
    main()
