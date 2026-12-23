"""Export re-encoded transparent views from the verified Blender gallery subset."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from collection_packages import headroom
from fire_motion import HEARTHS
from PIL import Image

FEATURED = {21, 117, 218, 307, 238, 16, 5, 353, 663}
VIEWS = {"front": 1600, "side": 560, "back": 560, "thumb": 400}
# The path-traced picture from scripts/photoreal, the only opaque work.
STILL = {"id": 3001, "name": "The goldsmith’s bench", "group": "still", "faces": 0}
STILL_SOURCE = Path("reports/Gilde-Goldsmith-8K.png")


def checked(log):
    records = {}
    for line in log.read_text().splitlines():
        if line.startswith("CHECKED "):
            _, key, path = line.split()
            p = Path(path)
            if (
                not key.isdecimal()
                or not p.is_relative_to("archive")
                or ".." in p.parts
                or "candidates" not in p.parts
                or p.suffix != ".png"
                or key in records
            ):
                raise ValueError(line)
            records[key] = p
    flute = log.parent / "flute.log"
    if flute.is_file() and "RENDERED 663 workshop " in flute.read_text():
        records["663"] = log.parent.parent / "raw/663-front.png"
    return records


def save(image, dest, edge):
    if image.mode != "RGBA" or image.getchannel("A").getextrema() != (0, 255):
        raise ValueError(f"Invalid transparency for {dest}")
    # Fit inside the gallery tile without copying source metadata or hidden colours.
    image.info.clear()
    image.thumbnail((edge, edge), Image.Resampling.LANCZOS, reducing_gap=2)
    image.save(dest, "WEBP", quality=93 if edge > 400 else 87, method=4)
    with Image.open(dest) as result:
        result.load()
        if result.size != image.size or result.mode != "RGBA" or result.info.keys() & {"exif", "xmp", "icc_profile"}:
            raise ValueError(dest)
    return image.size


def export(job):
    root, key, path = job
    headroom(root)
    number = int(key)
    output = root / "site/art"
    info = root / "records" / (key + ".json")
    if info.exists():
        return
    sizes = {}
    for view in ("front", "side", "back"):
        headroom(root)
        if number in FEATURED:
            src = root / "raw" / f"{key}-{view}.png"
        elif view == "front":
            src = path
        else:
            group = path.parents[3]
            src = group / view / path.relative_to(group)
        with Image.open(src) as im:
            if im.mode != "RGBA":
                raise ValueError(src)
            if view == "front" and max(im.size) != (1600 if number in FEATURED else 8192):
                raise ValueError(src)
            if view == "front" and number not in FEATURED:
                im.thumbnail((1820, 1820), Image.Resampling.LANCZOS, reducing_gap=2)
                picture = im.crop(im.getbbox())
            else:
                picture = im.copy()
            sizes[view] = save(picture, output / f"{key}-{view}.webp", VIEWS[view])
            if view == "front":
                save(picture, output / f"{key}-thumb.webp", VIEWS["thumb"])
    if number in HEARTHS:
        headroom(root)
        source = Path("reports/Gilde-Firelight") / f"{key}.webp"
        frames = []
        times = []
        with Image.open(source) as animation:
            if animation.n_frames != 48:
                raise ValueError(source)
            for i in range(48):
                animation.seek(i)
                frame = animation.convert("RGBA").resize((640, 640), Image.Resampling.LANCZOS)
                frame.info.clear()
                frames.append(frame)
                times.append(animation.info["duration"])
        dest = output / f"{key}-loop.webp"
        frames[0].save(
            dest, "WEBP", append_images=frames[1:], save_all=True, loop=0, duration=times, quality=85, method=4
        )
        with Image.open(dest) as anim:
            if anim.n_frames != 48 or sum(times) != 2000:
                raise ValueError((dest, anim.n_frames, sum(times)))
            for i, t in enumerate(times):
                anim.seek(i)
                anim.load()
                if anim.info["duration"] != t or anim.mode != "RGBA":
                    raise ValueError(dest)
        sizes["loop"] = [640, 640]
    info.write_text(json.dumps(sizes))
    print("EXPORTED", key, flush=True)


def export_still(root, source=STILL_SOURCE):
    """Write the full picture, the viewer's copy and the thumbnail, without metadata."""
    headroom(root)
    sizes = {}
    with Image.open(source) as im:
        picture = im.convert("RGB")
    picture.info.clear()
    for view, edge, quality in (("full", max(picture.size), 92), ("front", VIEWS["front"], 93), ("thumb", 640, 87)):
        image = picture.copy()
        image.thumbnail((edge, edge), Image.Resampling.LANCZOS)
        image.save(root / f"site/art/{STILL['id']}-{view}.webp", "WEBP", quality=quality, method=6)
        sizes[view] = image.size
    del sizes["thumb"]
    (root / f"records/{STILL['id']}.json").write_text(json.dumps(sizes))


def build(root, partial):
    headroom(root)
    records = checked(root / "log/audit.log")
    models = json.loads((root / "models.json").read_text())
    if not partial and set(records) != set(models):
        raise ValueError(set(records) ^ set(models))
    for parent in ("records", "site/art"):
        (root / parent).mkdir(exist_ok=True, parents=True)
    jobs = [(root, k, p) for k, p in records.items() if not partial or int(k) not in FEATURED]
    with ProcessPoolExecutor(4) as pool:
        for j in range(0, len(jobs), 12):
            headroom(root)
            list(pool.map(export, jobs[j : j + 12]))
    if not partial:
        export_still(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--still", action="store_true", help="export only the goldsmith's bench")
    args = parser.parse_args()
    if args.still:
        export_still(args.root)
    else:
        build(args.root, args.partial)
