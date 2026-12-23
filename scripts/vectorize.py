"""Vectorise the flat-colour 2D assets the catalog marks `svg` into hd/**.svg.

Usage: uv run scripts/vectorize.py      (needs reports/catalog.sqlite from scripts/catalog.py)

Each source PNG/BMP is traced with vtracer (colour, stacked layers, polygons); the SVG is
rasterised back at source size with CairoSVG and compared with the source. If any pixel is
wrong, exact pixel runs are written instead. Per-file method, `mean_abs_diff` (0-255,
over RGBA) and `wrong_pixels` go to reports/vectorize.tsv.
"""

import io
import sqlite3
from pathlib import Path

import cairosvg
import numpy as np
import numpy.typing as npt
import vtracer
from PIL import Image

WRONG_PIXEL_DIFF = 64  # a rasterised pixel this far off (0-255, premultiplied) counts as wrong
# vtracer settings for small flat UI art
TRACE = vtracer.Config(
    clustering="color-cluster",
    hierarchical="stacked",
    mode="polygon",  # hit maps: exact corners; splines round 1-px notches
    filter_speckle=0,  # keep single-pixel marker dots (ground-plan anchors)
    color_precision=8,
    layer_difference=8,
    corner_threshold=60,
    length_threshold=4.0,
    splice_threshold=45,
)


def project_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    raise SystemExit("pyproject.toml not found above scripts/")


def fidelity(svg: str, rgba: Image.Image) -> tuple[float, int]:
    """(mean |diff|, wrong pixels) of the SVG rasterised at source size vs the source, premultiplied.

    The mean hides small losses (a dropped marker dot moves it by < 0.1), so acceptance counts
    pixels with any channel off by more than WRONG_PIXEL_DIFF.
    """
    png = cairosvg.svg2png(bytestring=svg.encode(), output_width=rgba.width, output_height=rgba.height)
    with Image.open(io.BytesIO(png)) as back:
        got = premultiplied(np.asarray(back.convert("RGBA")))
    diff = np.abs(got - premultiplied(np.asarray(rgba)))
    return float(diff.mean()), int((diff.max(axis=2) > WRONG_PIXEL_DIFF).sum())


def premultiplied(px: npt.NDArray[np.uint8]) -> npt.NDArray[np.float64]:
    """RGB scaled by alpha: colour under transparent pixels is invisible and must not count."""
    f = px.astype(np.float64)
    f[..., :3] *= f[..., 3:4] / 255
    return f


def pixel_runs(rgba: Image.Image) -> str:
    """Exact SVG: one rect per horizontal run of identical RGBA, crisp edges."""
    px = np.asarray(rgba)
    rects = []
    for y in range(px.shape[0]):
        x = 0
        while x < px.shape[1]:
            end = x + 1
            while end < px.shape[1] and (px[y, end] == px[y, x]).all():
                end += 1
            r, g, b, a = (int(v) for v in px[y, x])
            if a:
                op = f' fill-opacity="{a / 255:.3f}"' if a < 255 else ""
                rects.append(f'<rect x="{x}" y="{y}" width="{end - x}" height="1" fill="#{r:02x}{g:02x}{b:02x}"{op}/>')
            x = end
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{rgba.width}" height="{rgba.height}" '
        f'viewBox="0 0 {rgba.width} {rgba.height}" shape-rendering="crispEdges">{"".join(rects)}</svg>'
    )


def vectorise(src: Path) -> tuple[str, str, float, int]:
    """(svg, method, mean |diff|, wrong pixels): polygon trace, or exact pixel runs if it misses any."""
    with Image.open(src) as im:
        rgba = im.convert("RGBA")
    svg = vtracer.convert_pixels(rgba.tobytes(), rgba.width, rgba.height, TRACE)
    diff, wrong = fidelity(svg, rgba)
    if wrong == 0:
        return svg, "trace", diff, wrong
    exact = pixel_runs(rgba)
    return (exact, "pixel_runs", *fidelity(exact, rgba))


def main() -> None:
    from masters import sprite_scene

    root = project_root()
    db = root / "reports/catalog.sqlite"
    if not db.exists():
        raise SystemExit("reports/catalog.sqlite missing; run scripts/catalog.py first")
    rows = [
        (rel,)
        for (rel,) in sqlite3.connect(db).execute("select path from assets where action = 'svg' order by path")
        if not sprite_scene(root / "hd/ultra" / rel).is_file()
    ]
    report = root / "reports/vectorize.tsv"
    with report.open("w") as fh:
        fh.write("path\tmethod\tmean_abs_diff\twrong_pixels\n")
        for (rel,) in rows:
            svg, method, diff, wrong = vectorise(root / "original" / rel)
            out = root / "hd" / Path(rel).with_suffix(".svg")
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(svg)
            fh.write(f"{rel}\t{method}\t{diff:.2f}\t{wrong}\n")
    print(f"{len(rows)} SVGs written; per-file fidelity in {report.relative_to(root)}")


if __name__ == "__main__":
    main()
