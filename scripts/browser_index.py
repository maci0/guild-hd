"""Index for the asset browser (browser/index.html): every catalog row with its existing outputs.

Usage: uv run scripts/browser_index.py   (needs reports/catalog.sqlite; run browser_media.py first
for thumbnails and browser-playable copies), then `bun scripts/serve.ts` and open
http://127.0.0.1:8000/browser/ (browsers block fetch() from file:// pages).

Writes reports/browser-index.json: per asset its catalog fields, repaint/props status (`refined`
when reports/refine3d.tsv installed a refined model), grid
thumbnail and the paths (relative to the project root) of the original and every HD output and
browser copy that exists.
"""

import json
import sqlite3
from pathlib import Path

from masters import sprite_scene

from browser_media import THUMB, derived, project_root

CHORD_MAPS = ("basecolor", "normal", "roughness", "metalness", "height")
FIELDS = "path, kind, action, tool, reason, width, height, tris, sample_rate, duration_s"


def latest_status(tsv: Path, path_col: int, status_col: int) -> dict[str, str]:
    out: dict[str, str] = {}
    if tsv.exists():
        for line in tsv.read_text().splitlines()[1:]:
            f = line.split("\t")
            out[f[path_col]] = f[status_col]  # later rows win
    return out


def statuses(root: Path) -> dict[str, str]:
    """Catalog path -> latest repaint, refine3d or props3d status, in that order of precedence."""
    refine = latest_status(root / "reports/refine3d.tsv", 1, 2)  # hd-relative .glb paths
    refined = {Path(k).with_suffix(".bgf").as_posix(): "refined" for k, v in refine.items() if v == "installed"}
    return (
        latest_status(root / "reports/props3d.tsv", 1, 2) | refined | latest_status(root / "reports/repaint.tsv", 1, 2)
    )


def outputs(root: Path, rel: str, kind: str) -> dict[str, str]:
    """Label -> existing file, relative to root; label THUMB is the grid image."""
    p = Path(rel)
    candidates: dict[str, Path] = {}
    if kind in ("texture", "sprite", "ui_bitmap"):
        candidates["HD"] = Path("hd") / p.with_suffix(".png")
        ultra = Path("hd/ultra") / p.with_suffix(".png")
        candidates["8K" if kind == "texture" else "8× UI"] = ultra
        if kind != "texture":
            candidates["8K master"] = Path("hd/ultra/masters") / p.with_suffix(".png")
            candidates["Blender"] = sprite_scene(ultra)
        candidates["Control SVG"] = ultra.with_suffix(".svg")
        if kind == "texture":
            maps = Path("hd/ultra/maps") / p
            for name in ("height", "normal", "orm"):
                candidates[f"Ultra {name}"] = maps.with_name(f"{maps.stem}_{name}.png")
        candidates["SVG"] = Path("hd") / p.with_suffix(".svg")
        stem = Path("hd") / p.with_suffix("")
        candidates["derived normal"] = stem.with_name(stem.name + "_normal.png")
        candidates["derived height"] = stem.with_name(stem.name + "_height.png")
        for m in CHORD_MAPS:
            candidates[f"CHORD {m}"] = stem.with_name(f"{stem.name}_chord_{m}.png")
    elif p.suffix.lower() == ".baf":
        candidates["Motion"] = Path("hd") / p.with_suffix(".glb")
        candidates["Blender"] = Path("hd/ultra") / p.with_suffix(".blend")
        candidates["Vertex cache"] = Path("hd") / p.with_suffix(".npz")
    elif kind == "model":
        candidates["original glb"] = Path("original") / p.with_suffix(".glb")
        candidates["HD glb"] = Path("hd") / p.with_suffix(".glb")
        candidates["Ultra glb"] = Path("hd/ultra") / p.with_suffix(".glb")
    elif kind in ("sound", "music"):
        candidates["HD"] = Path("hd") / p.with_suffix(".flac")
    elif kind == "video":
        candidates["HD"] = Path("hd/Movie") / f"{p.stem}.mkv"
    for label, _, dest, _ in derived(p, kind):
        candidates[label] = dest
    return {k: v.as_posix() for k, v in candidates.items() if (root / v).is_file()}


def main() -> None:
    root = project_root()
    rows = sqlite3.connect(root / "reports/catalog.sqlite").execute(
        f"select {FIELDS} from assets order by path like '<missing>%', path"
    )
    status = statuses(root)
    assets = []
    for path, kind, action, tool, reason, width, height, tris, rate, seconds in rows:
        missing = path.startswith("<missing>")
        out = {} if missing else outputs(root, path, kind)
        assets.append(
            {
                "p": path,
                "k": kind,
                "a": action,
                "t": tool,
                "r": reason,
                "s": status.get(path, ""),
                "w": width,
                "h": height,
                "tris": tris,
                "hz": rate,
                "sec": seconds,
                "o": "" if missing else f"original/{path}",
                "th": out.pop(THUMB, ""),
                "out": out,
            }
        )
    fonts = sorted(f.relative_to(root).as_posix() for f in (root / "hd/gfx/fonts").glob("*.otf"))
    fonts.extend(sorted(f.relative_to(root).as_posix() for f in (root / "hd/ultra/gfx/fonts").glob("*.otf")))
    dest = root / "reports/browser-index.json"
    dest.write_text(json.dumps({"assets": assets, "fonts": fonts}, separators=(",", ":")))
    print(f"{len(assets)} assets, {len(fonts)} fonts -> {dest.relative_to(root)}")


if __name__ == "__main__":
    main()
