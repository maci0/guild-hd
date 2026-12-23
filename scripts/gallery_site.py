"""Build only the public viewer, licensed UI fonts and a positive list of verified renders."""

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

from collection_packages import headroom
from fire_motion import HEARTHS
from gallery_assets import FEATURED, STILL, VIEWS, checked
from PIL import Image

FONTS = (
    "almendra-700.woff2",
    "almendra-LICENSE.txt",
    "plex-sans.woff2",
    "plex-sans-LICENSE.txt",
    "mono.woff2",
    "mono-LICENSE.txt",
)
UI = ("index.html", "style.css", "app.js", "mark.svg", "status.js", "status.html", "fonts.js", "fonts.html")


def models():
    with Path("gallery/catalog.tsv").open() as fp:
        items = {key: (group, int(faces), name) for key, group, faces, name in csv.reader(fp, delimiter="\t")}
    if len(items) != 306 or not all(key.isdecimal() and name and faces > 0 for key, (_, faces, name) in items.items()):
        raise ValueError("Invalid gallery catalogue")
    return items


def render_plan(root):
    headroom(root)
    plan = {k: [g, f] for k, (g, f, _) in models().items()}
    (root / "models.json").write_text(json.dumps(plan, indent=1))


def load_catalogue(root, preview):
    manifest = models()
    audit = checked(root / "log/audit.log")
    if json.loads((root / "models.json").read_text()) != {k: [g, f] for k, (g, f, n) in manifest.items()}:
        raise ValueError("Render plan differs from gallery catalogue")
    if set(manifest) != set(audit):
        raise ValueError("Archive audit incomplete")
    builds = set()
    for filename in ("pilot", "flute"):
        for line in (root / f"log/{filename}.log").read_text().splitlines():
            if line.startswith("RENDERED "):
                _, key, group, count = line.split()
                if manifest[key][:2] != (group, int(count)):
                    raise ValueError(line)
                builds.add(int(key))
    if builds != FEATURED:
        raise ValueError("Missing featured renders")
    items = []
    for key, (group, faces, name) in manifest.items():
        record = root / "records" / (key + ".json")
        if preview and not record.exists():
            continue
        sizes = json.loads(record.read_text())
        angles = ["front", "side", "back"]
        if int(key) in HEARTHS:
            angles.append("loop")
        if list(sizes) != angles:
            raise ValueError(record)
        items.append({"id": int(key), "name": name, "group": group, "faces": faces, "sizes": sizes})
    return items


def supplement(root):
    extra = json.loads((root / "coverage/extra.json").read_text())
    checked_ids = {n: faces for n, faces in extra.values()}
    if len(checked_ids) != 875:
        raise ValueError("Unverified artwork")
    items = []
    with Path("gallery/extra.tsv").open() as f:
        for key, group, faces, name, vector in csv.reader(f, delimiter="\t"):
            number = int(key)
            if (int(faces) or None) != checked_ids.pop(number):
                raise ValueError(number)
            sizes = {"front": json.loads((root / f"coverage/more/{key}.json").read_text())}
            items.append(
                {
                    "id": number,
                    "name": name,
                    "faces": int(faces),
                    "group": group,
                    "sizes": sizes,
                    "vector": bool(int(vector)),
                }
            )
    if checked_ids or sum(1 for item in items if item["vector"]) != 491:
        raise ValueError("Incomplete art supplement")
    for number, name in [(2001, "Project shield"), (2002, "Wordmark on light"), (2003, "Wordmark on dark")]:
        items.append(
            {
                "id": number,
                "name": name,
                "faces": 0,
                "group": "marks",
                "sizes": {"front": [256, 256] if number == 2001 else [420, 112]},
                "vector": True,
            }
        )
    return items


def still(root):
    sizes = json.loads((root / f"records/{STILL['id']}.json").read_text())
    return {**STILL, "full": sizes.pop("full"), "sizes": sizes}


def paths(items):
    names = set(UI) | {"art.json", ".nojekyll"} | {"fonts/" + s for s in FONTS}
    names.update({"type/chars.json", "status.json"})
    names.update(f"type/hand-{bank}{edition}.otf" for bank in range(6) for edition in ("", "-gold"))
    for item in items:
        if item.get("vector"):
            names.add(f"vectors/{item['id']}.svg")
        if item["group"] == "marks":
            continue
        for angle in [*item["sizes"], "thumb", *(["full"] if "full" in item else [])]:
            names.add(f"art/{item['id']}-{angle}.webp")
    return names


def verify(site, items):
    expected = paths(items)
    actual = set()
    for p in site.rglob("*"):
        if p.is_symlink():
            raise ValueError(f"Unexpected link {p}")
        if p.is_file():
            actual.add(p.relative_to(site).as_posix())
    if actual != expected:
        raise ValueError(f"Site paths differ {actual ^ expected}")
    for index, item in enumerate(items):
        if index % 12 == 0:
            headroom(site)
        if item["group"] == "marks":
            continue
        sizes = item["sizes"] | ({"full": item["full"]} if "full" in item else {})
        for view in [*sizes, "thumb"]:
            file = site / f"art/{item['id']}-{view}.webp"
            with Image.open(file, formats=["WEBP"]) as im:
                if im.mode not in ("RGBA", "RGB") or im.info.keys() & {"exif", "xmp", "icc_profile"}:
                    raise ValueError(file)
                if view != "thumb" and list(im.size) != sizes[view]:
                    raise ValueError(file)
                limit = max(item["full"]) if "full" in item else VIEWS.get(view, 640)
                if max(im.size) > limit or im.n_frames != (48 if view == "loop" else 1):
                    raise ValueError(file)
    hashes = []
    for rel in sorted(expected):
        with (site / rel).open("rb") as fp:
            hashes.append(f"{hashlib.file_digest(fp, 'sha256').hexdigest()}  {rel}\n")
    (site.parent / "verified.sha256").write_text("".join(hashes))
    print("Verified", len(items), "works and", len(expected), "public files")


def attach_references(items, report):
    """Use the canonical cell for the artwork link, retaining aliases in the status list."""
    by_id = {item["id"]: item for item in items}
    pairs = zip(report["items"], report["references"], strict=True)
    for slot, (row, (ref, name, art_id)) in enumerate(pairs, 1):
        if not art_id:
            continue
        if row[3]:
            raise ValueError(f"Placeholder with public preview at {slot}")
        if report["reasons"][row[2]] == "Shared gallery design":
            continue
        if art_id not in by_id:
            raise ValueError(f"Unknown or duplicate artwork {art_id}")
        item = by_id.pop(art_id)
        item.update(slot=slot, ref=ref, label=name)
    if any(item["group"] not in ("marks", "still") for item in by_id.values()):
        raise ValueError("Artwork missing a catalogue reference")


def build(root, fonts, preview=False):
    headroom(root)
    site = root / "site"
    items = [still(root), *load_catalogue(root, preview), *supplement(root)]
    if len({x["id"] for x in items}) != len(items):
        raise ValueError("Duplicate artwork ID")
    if not preview:
        attach_references(items, json.loads((site / "status.json").read_text()))
    for name in UI:
        shutil.copyfile(Path("gallery") / name, site / name)
    (site / ".nojekyll").touch()
    (site / "fonts").mkdir(exist_ok=True)
    for name in FONTS:
        shutil.copyfile(fonts / name, site / "fonts" / name)
    (site / "art.json").write_text(json.dumps(items, ensure_ascii=False, separators=(",", ":")))
    if preview:
        print("Preview", len(items))
    else:
        verify(site, items)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--fonts", type=Path, default=Path.home() / "Projects/guild-rebrew/tools/fsm-atlas/dist/fonts")
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    if args.plan:
        render_plan(args.root)
    else:
        build(args.root, args.fonts, args.preview)
