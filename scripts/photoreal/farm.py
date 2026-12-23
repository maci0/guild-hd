#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["OpenEXR==3.5.5", "numpy", "pillow"]
# ///
"""Render the goldsmith's bench on Sortie workers.

farm.py pin TEXTURE                       pin a Poly Haven texture (1k, 2k, 4k maps) for kit.maps
farm.py preview NAME --workers 1-5 ...    build on each worker, split the tiles, stitch and denoise
farm.py bake --workers 1-50 ...           save the final scene on each worker and compare digests
farm.py final --workers 1-50              restart the workers' Sortie blender profiles
farm.py collect NAME --workers 1-50       fetch finished tiles, list the missing ones, stitch when complete
farm.py fill NAME --workers 1-50          render the missing tiles on workers that are done
"""

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import OpenEXR
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True
import tiles
from layout import BOXES

WORK = HERE.parents[1] / ".scratch/photoreal"
KINDS = {"Diffuse", "Rough", "nor_gl", "Displacement", "arm", "AO", "Metal"}
# The launch gave worker n the frames 24n-23 to 24n of a 40x30 grid.
FINAL = {"width": 7680, "height": 4320, "columns": 40, "rows": 30}


def sortie(*arguments: str, timeout: float) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["sortie", *arguments], capture_output=True, text=True, check=False, timeout=timeout, stdin=subprocess.DEVNULL
    )


def workers(text: str) -> list[str]:
    names = []
    for piece in text.split(","):
        first, _, last = piece.partition("-")
        names += [f"gh-{n:02d}" for n in range(int(first), int(last or first) + 1)]
    return names


def slug(text: str) -> str:
    if not re.fullmatch(r"[a-z0-9-]+", text):
        raise argparse.ArgumentTypeError("use lower-case letters, digits and hyphens")
    return text


def pin(name: str) -> None:
    request = urllib.request.Request(
        f"https://api.polyhaven.com/files/{name}", headers={"User-Agent": "asset-fetch/1.0"}
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        files = json.load(response)
    pinned = {
        kind: {
            size: {"url": f["jpg"]["url"], "md5": f["jpg"]["md5"]}
            for size, f in files[kind].items()
            if size in ("1k", "2k", "4k") and "jpg" in f
        }
        for kind in sorted(KINDS & files.keys())
    }
    (HERE / "textures").mkdir(exist_ok=True)
    (HERE / "textures" / f"{name}.json").write_text(json.dumps(pinned, indent=1) + "\n")
    print(name, *pinned)


def stage(job: dict, name: str) -> Path:
    """A frozen copy of the sources and the job, so later edits cannot reach a running render."""
    folder = WORK / "farm" / name
    shutil.rmtree(folder, ignore_errors=True)
    shutil.copytree(HERE, folder, ignore=shutil.ignore_patterns("__pycache__", "*.sh", "farm.py"))
    (folder / "job.json").write_text(json.dumps(job))
    return folder


def upload(worker: str, name: str) -> None:
    for attempt in range(3):
        done = sortie("sync", worker, str(WORK / "farm" / name), f"/srv/farm/jobs/{name}", timeout=240)
        if done.returncode == 0:
            return
        time.sleep(3)
    raise RuntimeError(f"{worker}: sync failed: {done.stderr[-500:]}")


def blender(worker: str, name: str, tail: str, timeout: float) -> str:
    base = f"/srv/farm/jobs/{name}"
    command = f"blender -b --factory-startup --python-exit-code 1 -P {base}/scene.py -- {tail}"
    done = sortie(
        "exec",
        worker,
        f"mkdir -p {base}/out && {command} > {base}/log 2>&1; code=$?; grep -E '^(PART|NOTE)|Error|Traceback|line [0-9]+' {base}/log | grep -v '^EGL' | tail -40; grep -oE 'Mem: *[0-9.]+[MG]' {base}/log | sort -t: -k2 -h | tail -1; exit $code",
        timeout=timeout,
    )
    if done.returncode:
        raise RuntimeError(f"{worker}: exit {done.returncode}\n{done.stdout[-3000:]}\n{done.stderr[-600:]}")
    return done.stdout


def fetch(worker: str, remote: str, local: Path) -> None:
    """Stream finished tiles through tar; partial frames never carry the final name."""
    local.mkdir(parents=True, exist_ok=True)
    script = f"cd {remote} && tar -cf - $(ls | grep -E '^tile-[0-9]+\\.exr$')"
    for attempt in range(3):
        with subprocess.Popen(
            ["sortie", "exec", worker, script],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL,
        ) as source:
            unpacked = subprocess.run(
                ["tar", "-xf", "-", "-C", str(local)],
                stdin=source.stdout,
                capture_output=True,
                check=False,
                timeout=900,
            )
        if unpacked.returncode == 0 and source.returncode == 0:
            return
        time.sleep(3)
    raise RuntimeError(f"{worker}: could not fetch {remote}")


def stitch(job: dict, folder: Path, target: Path) -> None:
    grid = tiles.boxes(job["width"], job["height"], job["columns"], job["rows"])
    planes = {name: np.zeros((job["height"], job["width"], 3), np.float32) for name in ("color", "albedo", "normal")}
    for frame, tile in enumerate(tiles.order(len(grid)), start=1):
        x0, y0, x1, y1 = grid[tile]
        with OpenEXR.File(str(folder / f"tile-{frame:06d}.exr"), separate_channels=True) as source:
            channels = {}
            for part in source.parts:
                channels |= {
                    f"{part.name()}.{key}" if "." not in key else key: value.pixels
                    for key, value in part.channels.items()
                }
        for name, plane in planes.items():
            for index, letters in enumerate(("RX", "GY", "BZ")):
                pixels = next(v for k, v in channels.items() if name in k.split(".") and k.rsplit(".", 1)[1] in letters)
                plane[y0:y1, x0:x1, index] = pixels
    for name, plane in planes.items():
        if not np.isfinite(plane).all():
            print(f"NOTE {name}: {np.count_nonzero(~np.isfinite(plane))} non-finite values set to zero")
            plane = np.nan_to_num(plane, nan=0, posinf=0, neginf=0)
        header = {"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage}
        OpenEXR.File(header, {"RGB": plane}).write(str(folder / f"{name}.exr"))
    log = subprocess.run(
        [
            "/usr/bin/nice",
            "/usr/bin/blender",
            "-b",
            "--factory-startup",
            "-t",
            "4",
            "--python-exit-code",
            "1",
            "-P",
            str(HERE / "develop.py"),
            "--",
            str(folder),
            str(target),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=1800,
        env={"PATH": "/usr/bin:/bin", "HOME": str(Path.home())},
    )
    if log.returncode or not target.exists():
        raise RuntimeError(log.stdout[-2000:] + log.stderr[-2000:])


def fan(names: list[str], work) -> list:
    """Run work(index, worker) on every worker at once; report every failure before giving up."""
    results, failures = [], []
    with ThreadPoolExecutor(len(names)) as pool:
        futures = [pool.submit(work, i, n) for i, n in enumerate(names)]
        for future in futures:
            try:
                results.append(future.result())
            except (RuntimeError, subprocess.TimeoutExpired) as error:
                failures.append(str(error)[-3500:])
    if failures:
        raise SystemExit("\n".join(failures[:2]) + f"\n{len(failures)} of {len(names)} workers failed")
    return results


def preview(options) -> None:
    job = {
        "parts": options.parts,
        "samples": options.samples,
        "width": options.width,
        "height": options.width * 9 // 16,
        "columns": 8,
        "rows": 5,
        "hide": options.hide,
    }
    if options.region:
        job["region"] = options.region
    if options.camera:
        job["camera"] = json.loads(options.camera)
    if options.light:
        job["light"] = json.loads(options.light)
    count = job["columns"] * job["rows"]
    names = workers(options.workers)[:count]
    name = f"{options.name}-{time.strftime('%H%M%S')}"
    stage(job, name)
    folder, started = WORK / "renders" / name, time.monotonic()

    def work(index: int, worker: str) -> str:
        upload(worker, name)
        first, last = count * index // len(names) + 1, count * (index + 1) // len(names)
        base = f"/srv/farm/jobs/{name}"
        text = blender(worker, name, f"render {base}/job.json {base}/out/ {first} {last}", timeout=options.timeout)
        fetch(worker, f"{base}/out", folder)
        sortie("exec", worker, f"rm -r -- {base}", timeout=60)
        return text

    reports = fan(names, work)
    print(reports[0].strip())
    target = folder.with_suffix(".png")
    stitch(job, folder, target)
    small = Image.open(target).convert("RGB")
    small.save(folder.with_suffix(".jpg"), quality=93)
    if not options.keep:
        shutil.rmtree(folder)
    shutil.rmtree(WORK / "farm" / name)
    print(f"{target.with_suffix('.jpg')}  ({time.monotonic() - started:.0f} s)")


def bake(options) -> None:
    job = {**FINAL, "parts": list(BOXES), "samples": options.samples}
    names, name = workers(options.workers), "final"
    stage(job, name)

    def work(_: int, worker: str) -> str:
        sortie(
            "exec",
            worker,
            "rm -rf -- /srv/farm/jobs/final /srv/farm/final /srv/farm/tiles /srv/farm/ready /srv/farm/sent",
            timeout=60,
        )
        upload(worker, name)
        return blender(
            worker, name, "bake /srv/farm/jobs/final/job.json /srv/farm/tiles/ /srv/farm/final.blend", timeout=1500
        )

    digests = [tuple(re.findall(r"^PART .*$", text, re.MULTILINE)) for text in fan(names, work)]
    print(*digests[0], sep="\n")
    odd = [worker for worker, digest in zip(names, digests, strict=True) if digest != digests[0]]
    if odd:
        raise SystemExit(f"these workers built different geometry: {odd}")
    print(f"{len(names)} workers built identical geometry")


def final(options) -> None:
    def work(_: int, worker: str) -> None:
        done = sortie("restart", worker, timeout=180)
        if done.returncode:
            raise RuntimeError(f"{worker}: {done.stderr[-400:]}")

    fan(workers(options.workers), work)


def missing(name: str) -> list[int]:
    folder = WORK / "renders" / name
    return [n for n in range(1, FINAL["columns"] * FINAL["rows"] + 1) if not (folder / f"tile-{n:06d}.exr").exists()]


def collect(options) -> None:
    """Move each finished tile once: it leaves the worker's outbox only after it has arrived here."""
    folder = WORK / "renders" / options.name

    def work(_: int, worker: str) -> None:
        # Blender may still be writing the newest tile, so leave files alone until they are 20 s old.
        ready = "cd /srv/farm/tiles && mkdir -p ../ready && find . -name 'tile-*.exr' -not -newermt '-20 seconds' -exec mv -t ../ready {} + && ls ../ready | wc -l"
        done = sortie("exec", worker, ready, timeout=120)
        if done.returncode:
            raise RuntimeError(f"{worker}: {done.stderr[-400:]}")
        if int(done.stdout.split()[-1]):
            fetch(worker, "/srv/farm/ready", folder)
            sortie("exec", worker, "mkdir -p /srv/farm/sent && mv /srv/farm/ready/* /srv/farm/sent/", timeout=60)

    fan(workers(options.workers), work)
    left = missing(options.name)
    print(f"{FINAL['columns'] * FINAL['rows'] - len(left)} tiles here, {len(left)} missing")
    if not left:
        stitch(json.loads((WORK / "farm/final/job.json").read_text()), folder, folder.with_suffix(".png"))
        print(folder.with_suffix(".png"))


def fill(options) -> None:
    """Same Blender command as the Sortie profile, with the missing frames spread over the given workers."""
    left, names = missing(options.name), workers(options.workers)

    def work(index: int, worker: str) -> None:
        frames = ",".join(map(str, left[index :: len(names)]))
        if not frames:
            return
        command = f"blender --background --disable-autoexec /srv/farm/final.blend -o /srv/farm/final/frame-###### -F PNG -x 1 -f {frames}"
        done = sortie(
            "exec",
            worker,
            f"pgrep -x blender && exit 9; nohup {command} > /srv/farm/fill.log 2>&1 < /dev/null & sleep 1",
            timeout=90,
        )
        if done.returncode:
            raise RuntimeError(f"{worker}: busy or unreachable ({done.returncode}) {done.stderr[-300:]}")

    fan(names[: len(left)], work)
    print(f"{len(left)} tiles on {min(len(left), len(names))} workers")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("pin").add_argument("texture")
    p = commands.add_parser("preview")
    p.add_argument("name", type=slug)
    p.add_argument(
        "--parts",
        type=lambda s: [x for x in s.split(",") if x],
        default=[],
        help="comma-separated; the rest are grey boxes",
    )
    p.add_argument("--hide", action="store_true", help="leave the other parts out instead of boxing them")
    p.add_argument("--width", type=int, default=1280, help="a multiple of 320")
    p.add_argument("--samples", type=int, default=64)
    p.add_argument("--camera", help='JSON, e.g. {"location":[0.4,-0.6,1.1],"target":[0.1,0,0.9],"lens":70,"fstop":5.6}')
    p.add_argument("--light", help='JSON overrides of look.LIGHT, e.g. {"fill":60}')
    p.add_argument(
        "--region",
        type=lambda s: [float(x) for x in s.split(",")],
        help="detail of the hero frame: x0,y0,x1,y1 fractions, y down",
    )
    p.add_argument("--keep", action="store_true", help="keep the raw tiles and stitched passes")
    p.add_argument("--timeout", type=int, default=1500)
    b = commands.add_parser("bake")
    b.add_argument("--samples", type=int, required=True)
    commands.add_parser("final")
    commands.add_parser("collect").add_argument("name")
    commands.add_parser("fill").add_argument("name")
    for command in ("preview", "bake", "final", "collect", "fill"):
        commands.choices[command].add_argument("--workers", required=True, help="e.g. 1-5 or 3,7")
    options = parser.parse_args()
    if options.command == "preview" and options.width % 320:
        parser.error("--width must be a multiple of 320")
    if options.command == "pin":
        pin(options.texture)
    else:
        {"preview": preview, "bake": bake, "final": final, "collect": collect, "fill": fill}[options.command](options)


if __name__ == "__main__":
    main()
