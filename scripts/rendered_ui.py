"""Fit the Blender stills to their decoded cells. Stage outside hd/ for review."""

import argparse
import shutil
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from masters import dimensions, sprite_scene, target
from PIL import Image

from models import project_root

EMBLEMS = {
    "_ANTIPP",
    "_AUSWAHL",
    "_SYSTEM_ICONS",
    "_INFOPANEL_SYMBOLE",
    "_PANEL_KARTE_SYMBOLS",
    "_SPIELERINFOS",
    "_INFOZEICHEN",
    "_SIEGEL",
}
BANKS = (
    EMBLEMS
    | {"OBJ", "OBJ+64"}
    | {"_MISC", "_EXCHANGE", "_PANEL_BUTTONS", "_RAUMICONS", "_KAMMERN", "_TAETIGKEIT"}
    | {"_BANNERWAPPEN", "_SPITZHACKE", "_HAMMER", "_LUPE", "_FRAGEZEICHEN"}
    | {
        "_STADTWAPPEN_" + city
        for city in ("BERLIN", "INNSBRUCK", "LONDON", "MADRID", "MAILAND", "MUENCHEN", "NUERNBERG", "PARIS", "ZUERICH")
    }
)
GFX = Path("gfx/GILDE_ADD_ON_ENGLISH")


def fit(src: Path, frame: Path, dest: Path, finish: Callable[[Image.Image], Image.Image] | None = None) -> None:
    with Image.open(src) as cell:
        bounds = cell.getchannel("A").getbbox()
        w, h = cell.size
    if not bounds:
        raise ValueError(f"Empty sprite {src}")
    sizes = {"hd/ultra/masters": target((w * 8, h * 8)), "hd/ultra": (w * 8, h * 8), "hd": (w * 4, h * 4)}
    with Image.open(frame) as render:
        if finish is not None:
            render = finish(render)
        box = render.getchannel("A").getbbox()
        if not box or min(box[:2]) <= 0 or box[2] >= render.width or box[3] >= render.height:
            raise ValueError(f"Empty or clipped render {frame}")
        art = render.crop(box)
        if src.parent.name == "_MISC" and src.stem != frame.stem:
            # Half ratings are left crops. Some cells extend one pixel past the centre.
            full_width = dimensions(src.with_name(frame.name))[0]
            art = art.crop((0, 0, round(art.width * w / full_width), art.height))
    master = None
    rel = GFX / src.parent.name / src.name
    for folder, size in sizes.items():
        path = dest / folder / rel
        path.parent.mkdir(exist_ok=True, parents=True)
        if path.exists():
            raise FileExistsError(path)
        if master is None:
            width, height = size
            x, y, r, b = bounds
            x, r = round(x * width / w), round(r * width / w)
            y, b = round(y * height / h), round(b * height / h)
            master = Image.new("RGBA", size)
            master.paste(art.resize((r - x, b - y), Image.Resampling.LANCZOS), (x, y))
            result = master
        else:
            result = master.resize(size, Image.Resampling.LANCZOS, reducing_gap=3)
        part = path.with_suffix(".part")
        result.save(part, "PNG", compress_level=1)
        if dimensions(part) != size:
            raise ValueError(part)
        part.replace(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", type=Path)
    ap.add_argument("stage", type=Path)
    ap.add_argument("banks", nargs="+", choices=sorted(BANKS))
    a = ap.parse_args()
    sources = []
    scenes = set()
    for name in dict.fromkeys(a.banks):
        bank = sorted((project_root() / "original" / GFX / name).glob("*.png"))
        if name in {"OBJ", "OBJ+64"}:
            # A_Obj.dat currency slots. OBJ+64_11 is the red cross.
            indices = [61, 62, 63] if name == "OBJ" else [*range(11), 12]
            bank = [project_root() / "original" / GFX / name / f"{name}_{i}.png" for i in indices]
        if not bank:
            raise FileNotFoundError(f"No decoded frames for {name}")
        for src in bank:
            # The same lens travels across differently cropped cells.
            raw = a.input / name / ("_LUPE_0.png" if name == "_LUPE" else src.name)
            if name == "_MISC":
                raw = sprite_scene(raw).with_suffix(".png")
            if min(dimensions(raw)) < 8192:
                raise ValueError(f"Expected 8K render {raw}")
            scenes.add(sprite_scene(raw))
            sources.append((src, raw))
    for scene in scenes:
        if not scene.is_file():
            raise FileNotFoundError(scene)
        if (a.stage / "hd/ultra" / GFX / scene.parent.name / scene.name).exists():
            raise FileExistsError(scene.name)
    with ProcessPoolExecutor(4) as pool:
        jobs = [pool.submit(fit, src, raw, a.stage) for src, raw in sources]
        for job in jobs:
            job.result()
    for scene in scenes:
        shutil.copy2(scene, a.stage / "hd/ultra" / GFX / scene.parent.name / scene.name)


if __name__ == "__main__":
    main()
