"""Stage and verify local ZIPs containing the collection catalogue. Run from the project root."""

import argparse
import csv
import hashlib
import os
import shutil
import time
from pathlib import Path
from zipfile import ZipFile, ZipInfo

from masters import dimensions, sprite_scene

REPORTS = Path("reports")
ULTRA = Path("hd/ultra")
PREVIEWS = Path("archive/2026-12-16-collection")
GIB = 1024**3
PACKAGES = ("Collection", "Inventory-8K", "UI", "Rendered-UI", "Portraits-8K", "Settings-8K")


def headroom(dest: Path):
    # Keep a margin beyond the 75 GiB reserve, including while streaming a large member.
    for base in {Path.home(), Path.cwd(), dest}:
        if shutil.disk_usage(base).free < 80 * GIB:
            print("Waiting for space on", base, flush=True)
            while shutil.disk_usage(base).free < 83 * GIB:
                time.sleep(10)


def rows(filename: str):
    with (REPORTS / filename).open() as fp:
        return list(csv.DictReader(fp, delimiter="\t"))


def groups() -> dict[str, set[Path]]:
    masters = {
        Path(r["master"]).relative_to(ULTRA / "masters") for r in rows("8k-masters.tsv") if r["method"] == "blender"
    }
    scenes = {sprite_scene(p) for p in masters}
    collection = rows("Gilde-Collection.tsv")
    images = {Path(r["png_8x"]).relative_to(ULTRA) for r in collection}
    inventory = {p for p in images if p.stem.startswith("OBJ")}
    portraits = {p for p in images if p.stem.startswith("_CHARACTER_ICONS")}
    settings = images - inventory - portraits
    if (
        (len(masters), len(scenes), len(images), len(inventory), len(portraits), len(settings))
        != (2085, 1694, 833, 683, 142, 8)
        or not images <= masters
        or len(collection) != len(images)
    ):
        raise ValueError("Unexpected collection coverage")
    for row in collection:
        p = Path(row["png_8x"]).relative_to(ULTRA)
        if Path(row["scene"]) != ULTRA / sprite_scene(p) or Path(row["master"]) != ULTRA / "masters" / p:
            raise ValueError(p)
    return {
        "Collection": images,
        "Inventory-8K": inventory,
        "Portraits-8K": portraits,
        "Settings-8K": settings,
        "UI": masters,
        "Rendered-UI": masters | scenes,
    }


def sources(name: str, assets: set[Path]) -> dict[str, Path]:
    base = ULTRA / "masters" if name.endswith("-8K") else ULTRA
    files = {}
    for path in assets:
        if not path.is_relative_to("gfx") or ".." in path.parts:
            raise ValueError(path)
        if name.endswith("-8K") and max(dimensions(base / path)) != 8192:
            raise ValueError(f"Invalid master size for {path}")
        files[str(path)] = base / path
    with ZipFile(REPORTS / f"Gilde-{name}.zip") as previous:
        names = previous.namelist()
        if len(set(names)) != len(names) or {p for p in names if p.startswith("gfx/")} != set(files):
            raise ValueError(f"Unexpected member list for {name}")
        for key in set(names) - files.keys():
            if Path(key).name != key or key in {".", ".."}:
                raise ValueError(key)
            files[key] = PREVIEWS / key
    files["collection.tsv"] = REPORTS / "Gilde-Collection.tsv"
    for key in ("comparison.jpg", "preview.png", "details.png"):
        files[key] = REPORTS / f"Gilde-{key}"
    if name not in ("Portraits-8K", "Settings-8K"):
        files.update({"solid.jpg": REPORTS / "Gilde-Solid.jpg", "solid.tsv": REPORTS / "Gilde-Solid.tsv"})
    return files


def signature(path: Path):
    s = path.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def verify(path: Path, expected: dict[str, str]):
    with ZipFile(path) as z:
        if sorted(z.namelist()) != sorted(expected):
            raise ValueError(f"Missing, duplicate or extra entries in {path}")
        for i, key in enumerate(expected):
            if i % 16 == 0:
                headroom(path.parent)
            with z.open(key) as fp:
                digest = hashlib.sha256()
                while block := fp.read(4 * 1024**2):
                    digest.update(block)
                if digest.hexdigest() != expected[key]:
                    raise ValueError(f"Content mismatch in {path} for {key}")


def stage(dest: Path, files: dict[str, Path]):
    """Write beside the staging target, then read back each entry including its ZIP CRC."""
    headroom(dest.parent)
    if dest.exists():
        raise FileExistsError(dest)
    before = {key: signature(p) for key, p in files.items()}
    total = sum(s[2] for s in before.values())
    if shutil.disk_usage(dest.parent).free < total + 83 * GIB:
        raise OSError("Insufficient space for package plus reserve")
    partial = dest.with_suffix(".part")
    expected = {}
    done = 0
    print("Building", dest, len(files), "entries", total, "bytes", flush=True)
    with ZipFile(partial, "x", allowZip64=True) as z:
        for key, path in sorted(files.items()):
            headroom(dest.parent)
            digest = hashlib.sha256()
            with path.open("rb") as src, z.open(ZipInfo.from_file(path, key), "w") as out:
                while block := src.read(4 * 1024**2):
                    if (done + len(block)) // (GIB // 2) != done // (GIB // 2):
                        headroom(dest.parent)
                    out.write(block)
                    digest.update(block)
                    done += len(block)
            expected[key] = digest.hexdigest()
    with partial.open("rb") as fp:
        os.fsync(fp.fileno())
    print("Checking", dest, flush=True)
    verify(partial, expected)
    if done != total or before != {key: signature(p) for key, p in files.items()}:
        raise ValueError(f"Input changed during packaging of {dest}")
    with dest.with_suffix(".sha256").open("x") as fp:
        for key, value in expected.items():
            print(value, key, sep="  ", file=fp)
    os.link(partial, dest)
    partial.unlink()
    print("Verified", dest, len(expected), "entries", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("packages", nargs="+", choices=PACKAGES)
    args = parser.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)
    banks = groups()
    for name in args.packages:
        stage(args.dest / f"Gilde-{name}.zip", sources(name, banks[name]))
