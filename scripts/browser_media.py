"""Browser-playable copies and grid thumbnails for the asset browser, under reports/browser/.

Usage: uv run scripts/browser_media.py [--workers N]   (needs reports/catalog.sqlite)

Made once and kept; delete a file to remake it. Browsers decode neither MPEG-1, MP2 nor IMA ADPCM
(6,045 of the 6,080 original WAVs), so copies keep the decoded frames and samples exactly:
- movies: original -> VP9 lossless + FLAC MP4; HD mkv -> H.264 stream copied + FLAC MP4; poster.
- original WAV -> FLAC; every sound and music file -> waveform PNG.
- models: original glb -> THUMB_PX render (blender_render_input.py, as props3d.py uses it).
Failures -> reports/browser-media-failures.tsv.
"""

import argparse
import sqlite3
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from props3d import run_blender

MEDIA = Path("reports/browser")
THUMB = "thumb"  # label of the grid image among an asset's derived files
THUMB_PX = 256
FFMPEG_THREADS = "4"  # shared host: keep each VP9 encode off most cores
VP9_LOSSLESS = ["-c:v", "libvpx-vp9", "-lossless", "1", "-row-mt", "1", "-cpu-used", "4", "-threads", FFMPEG_THREADS]
STREAM_COPY = ["-c:v", "copy"]
MOVIE = ["-map", "0:v:0", "-map", "0:a:0", "-c:a", "flac", "-fps_mode", "passthrough", "-movflags", "+faststart"]
POSTER = ["-ss", "3", "-frames:v", "1", "-vf", f"scale={THUMB_PX}:-2"]
WAVEFORM = ["-lavfi", f"showwavespic=s={THUMB_PX}x{THUMB_PX // 2}:colors=#d4a24c", "-frames:v", "1"]
FLAC = ["-c:a", "flac"]  # the default MP2/ADPCM/PCM decoders output 8/16-bit samples, stored exactly


def project_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    raise SystemExit("pyproject.toml not found above scripts/")


def derived(rel: Path, kind: str) -> list[tuple[str, Path, Path, list[str] | None]]:
    """(label, source, dest, ffmpeg output args or None for a Blender render) per browser file of
    one catalog asset; paths relative to the project root."""
    orig = "original" / rel
    thumb = MEDIA / "thumbs" / rel.with_suffix(".png")
    if kind == "video":
        hd = Path("hd/Movie") / f"{rel.stem}.mkv"
        return [
            ("original, browser copy", orig, MEDIA / "original" / rel.with_suffix(".mp4"), MOVIE + VP9_LOSSLESS),
            ("HD, browser copy", hd, MEDIA / hd.with_suffix(".mp4"), MOVIE + STREAM_COPY),
            (THUMB, orig, thumb, POSTER),
        ]
    if kind in ("sound", "music"):
        out: list[tuple[str, Path, Path, list[str] | None]] = [(THUMB, orig, thumb, WAVEFORM)]
        if rel.suffix.lower() == ".wav":
            out.append(("original, browser copy", orig, MEDIA / "original" / rel.with_suffix(".flac"), FLAC))
        return out
    if kind == "model" or rel.suffix.lower() == ".glb":  # a .bgf and its decoded .glb share one thumbnail
        return [(THUMB, orig.with_suffix(".glb"), thumb, None)]
    return []


def convert(src: Path, dest: Path, args: list[str]) -> None:
    """ffmpeg src -> dest via a .part file, so an interrupted run leaves no dest."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(f"{dest.stem}.part{dest.suffix}")
    # ffmpeg: no in-process MPEG-1/MP2/ADPCM/VP9 codec is installed (same as video.py)
    subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(src), *args, str(part)],
        check=True,
        capture_output=True,
        text=True,
    )
    part.rename(dest)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4, help="parallel ffmpeg / Blender processes (default 4)")
    args = ap.parse_args()
    root = project_root()
    rows = sqlite3.connect(root / "reports/catalog.sqlite").execute(
        "select path, kind from assets where path not like '<missing>%'"
    )
    ff: list[tuple[Path, Path, list[str]]] = []
    renders: dict[Path, Path] = {}  # dest -> glb; dict since a .bgf and its .glb share one
    for path, kind in rows:
        for _, src, dest, ff_args in derived(Path(path), kind):
            if (root / dest).exists() or not (root / src).is_file():
                continue
            if ff_args is None:
                renders[root / dest] = root / src
            else:
                ff.append((root / src, root / dest, ff_args))
    print(f"{len(ff)} ffmpeg jobs, {len(renders)} model thumbnails")
    failures: list[tuple[str, str]] = []

    def run(job: tuple[Path, Path, list[str]]) -> None:
        try:
            convert(*job)
        except subprocess.CalledProcessError as exc:
            failures.append((str(job[0].relative_to(root)), f"ffmpeg: {exc.stderr.strip()}".replace("\n", " ")))

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(run, ff))

    parts = {dest: dest.with_name(f"{dest.stem}.part{dest.suffix}") for dest in renders}
    todo = [[str(glb), str(parts[dest])] for dest, glb in renders.items()]
    for dest in renders:
        dest.parent.mkdir(parents=True, exist_ok=True)
    work = root / ".scratch/browser-thumbs"
    chunks = [todo[k :: args.workers] for k in range(args.workers)]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = pool.map(
            lambda kc: run_blender("blender_render_input.py", kc[1], work / str(kc[0]), str(THUMB_PX)) if kc[1] else [],
            enumerate(chunks),
        )
        reported = {r[1]: r for chunk in results for r in chunk}
    for dest, glb in renders.items():
        r = reported.get(str(glb), ["FAIL", str(glb), "blender did not report this file (crash?)"])
        if r[0] == "OK" and parts[dest].exists():
            parts[dest].rename(dest)
        else:
            failures.append((str(glb.relative_to(root)), f"blender: {r[2] if len(r) > 2 else 'no output'}"))

    report = root / "reports/browser-media-failures.tsv"
    report.write_text("path\terror\n" + "".join(f"{p}\t{e}\n" for p, e in sorted(failures)))
    print(f"{len(failures)} failures -> {report.relative_to(root)}")


if __name__ == "__main__":
    main()
