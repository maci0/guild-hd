"""Stage full-cell Blender renders alongside the approved layout references."""

import argparse
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from masters import dimensions, sprite_scene, target
from PIL import Image
from rendered_ui import GFX, fit

from models import project_root

TILED = (
    "_RAHMEN_",
    "_PANEL_EVENTLEISTE",
    "_CANNON_PANEL_",
    "_BUTTON_",
    "_SLIDER_",
    "_WIN_BORDER",
    "_FORM_RAHMEN",
    "_HOLZ_RAHMEN",
    "_PERGAMENT_",
    "_ZUSTANDSBALKEN",
    "_TOOL_TIP_BIG",
)


# Thin trim sits above text and inventory slots. Keep each existing opening exact.
CUTOUTS = (
    "_PERGA_AUFTRAG",
    "_INFOPANEL_BUTTONS",
    "_PANEL_HOLZ",
    "_PANEL_STEIN",
    "_PANEL_MAMOR",
    "_COMBAT_TAKTIK",
    "_TOOL_TIP_GREEN",
)
MODELED = {
    "_EXTRA_SYMBOLS_1",
    "_EXTRA_SYMBOLS_2",
    "_EXTRA_SYMBOLS_8",
    "_EXTRA_SYMBOLS_10",
    "_INFOPANEL_BUTTONS_14",
    "_INFOPANEL_BUTTONS_15",
    "_INFOPANEL_BUTTONS_16",
}


def match_edges(art: Image.Image, original: Image.Image) -> Image.Image:
    """Fade the lighting at joins so separately lit corners and repeating strips still meet."""
    w, h = art.size
    feather = max(2, round(min(w, h) * 0.035))
    x = np.minimum(np.arange(w), np.arange(w)[::-1]).clip(max=feather)
    y = np.minimum(np.arange(h), np.arange(h)[::-1]).clip(max=feather)
    mask = Image.fromarray(
        np.minimum((255 * x // feather).astype("uint8"), (255 * y[:, None] // feather).astype("uint8"))
    )
    return Image.composite(art, original.convert("RGBA"), mask)


def stage(frame: Path, reference: Path, dest: Path) -> None:
    bank = frame.parent.name
    rel = (Path("gfx/BMP") if bank == "GroundPlans" else GFX) / bank / frame.name
    ultra = Path("hd/ultra") / rel
    master = Path("hd/ultra/masters") / rel
    if bank == "_WUERFELSEITE" or frame.stem in MODELED:
        if min(dimensions(frame)) < 8192:
            raise ValueError(f"Expected 8K render {frame}")
        fit(project_root() / "original" / rel, frame, dest)
        return
    size = target(dimensions(reference / ultra))
    if dimensions(frame) != size or dimensions(reference / master) != size:
        raise ValueError(f"Wrong cell size for {rel}")
    with Image.open(frame) as art:
        if art.mode != "RGBA" or not (box := art.getchannel("A").getbbox()):
            raise ValueError(f"Invalid render {frame}")
        if bank in {"_PANEL_KOMPASS", "_PANEL_STUNDEN", "_PANEL_MINUTEN"} and (
            min(box[:2]) == 0 or box[2] == art.width or box[3] == art.height
        ):
            raise ValueError(f"Clipped hand {frame}")
        for path in (master, ultra, Path("hd") / rel):
            out = dest / path
            if out.exists():
                raise FileExistsError(out)
            out.parent.mkdir(parents=True, exist_ok=True)
            if path == master and not bank.startswith(TILED + CUTOUTS):
                shutil.copyfile(frame, out)
                continue
            with Image.open(reference / path) as old:
                result = art if path == master else art.resize(old.size, Image.Resampling.LANCZOS, reducing_gap=3)
                if bank.startswith(TILED):
                    result = match_edges(result, old)
                if bank.startswith(CUTOUTS) and "A" in old.getbands():
                    if result is art:
                        result = art.copy()
                    result.putalpha(old.getchannel("A"))
                part = out.with_suffix(".part")
                result.save(part, "PNG", compress_level=1)
                part.replace(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dest", type=Path)
    ap.add_argument("frames", nargs="+", type=Path)
    ap.add_argument("--reference", type=Path, default=project_root())
    args = ap.parse_args()
    scenes = {sprite_scene(p) for p in args.frames}
    for scene in scenes:
        if not scene.is_file():
            raise FileNotFoundError(scene)
    with ProcessPoolExecutor(6) as pool:
        jobs = [pool.submit(stage, p, args.reference, args.dest) for p in args.frames]
        for job in jobs:
            job.result()
    for scene in scenes:
        root = Path("gfx/BMP") if scene.parent.name == "GroundPlans" else GFX
        out = args.dest / "hd/ultra" / root / scene.parent.name / scene.name
        if out.exists():
            raise FileExistsError(out)
        shutil.copyfile(scene, out)


if __name__ == "__main__":
    main()
