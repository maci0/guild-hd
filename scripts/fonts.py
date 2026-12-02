"""Rebuild the game's six bitmap fonts (_FONT shapebanks) as OpenType outline fonts.

Usage: uv run scripts/fonts.py

Glyph i of a bank is Windows-1252 code i (A=65, Ä=196, ß=223; checked on glyph sheets of
_FONT, _FONT+1 and _FONT+4). Indices the game reuses for icons (coins, AP badge, arrows,
building badges) stay sprites and are left out. Outlines are traced from the alpha of the
4x HD sprites (hd/gfx/...), which is smoother than the 10-19 px originals, with potrace.
Writes hd/gfx/fonts/<bank>.otf (CFF outlines, monochrome: the gold fill is not kept).
"""

import re
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import numpy.typing as npt
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.t2CharStringPen import T2CharStringPen
from fontTools.pens.transformPen import TransformPen
from fontTools.svgLib.path import parse_path
from PIL import Image

UPM = 1000
ALPHA_THRESHOLD = 128
ICON_CODES = {17, 18, 19, 20, 64, 91, 92, 93, 94, 95, 123} | set(range(128, 171))
TEXT_CODES = [c for c in range(32, 256) if c not in ICON_CODES and not 127 <= c < 160]
BASELINE_REF = ord("H")  # bottom of 'H' is the baseline
FAMILY = "Gilde HD"
HD_SCALE = 4  # hd/ sprites are 4x the originals (upscale.UI_SCALE)
# Engine text spacing is not decoded yet; these are visual defaults, not game values.
GLYPH_GAP_SOURCE_PX = 1  # letter gap added to each bitmap width, in original pixels
# Edge-touch ratio gap between the light and dark classes: rimmed banks 0.15-0.18, rimless
# small fonts 0.04-0.10 (measured on the HD sprites)
RIM_MIN_CONTRAST = 0.12
SPACE_OF_N = 0.5  # space glyphs ship empty and ~0 wide; advance = this x width of 'n'

SVG_NS = "{http://www.w3.org/2000/svg}"
TRANSFORM_RE = re.compile(r"translate\(([-\d.]+),([-\d.]+)\)\s*scale\(([-\d.]+),([-\d.]+)\)")


def project_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    raise SystemExit("pyproject.toml not found above scripts/")


def trace(
    mask: npt.NDArray[np.bool_], pen: T2CharStringPen, to_font: tuple[float, float, float, float, float, float]
) -> None:
    """potrace the boolean mask (pixel coords, y down) into pen through to_font."""
    with tempfile.TemporaryDirectory(dir=project_root() / ".scratch") as tmp:
        pbm, svg = Path(tmp) / "g.pbm", Path(tmp) / "g.svg"
        Image.fromarray(mask.astype(np.uint8) * 255).convert("1").save(pbm)
        # potrace is GPL; run as a separate process rather than linking it. -i: PBM black = ink
        subprocess.run(["potrace", "-i", "-b", "svg", "-a", "1.0", "-O", "0.4", "-o", str(svg), str(pbm)], check=True)
        root = ET.parse(svg).getroot()
    for g in root.iter(f"{SVG_NS}g"):
        m = TRANSFORM_RE.search(g.get("transform", ""))
        if m is None:
            raise ValueError(f"unexpected potrace transform {g.get('transform')!r}")
        tx, ty, sx, sy = map(float, m.groups())
        # potrace path -> pixel (x*sx+tx, y*sy+ty) -> font through to_font
        a, b, c, d, e, f = to_font
        px = (sx, 0.0, 0.0, sy, tx, ty)
        combined = (
            a * px[0] + c * px[1],
            b * px[0] + d * px[1],
            a * px[2] + c * px[3],
            b * px[2] + d * px[3],
            a * px[4] + c * px[5] + e,
            b * px[4] + d * px[5] + f,
        )
        tpen = TransformPen(pen, combined)
        for path in g.iter(f"{SVG_NS}path"):
            parse_path(path.get("d", ""), tpen)


def otsu(values: npt.NDArray[np.uint8]) -> int:
    hist = np.bincount(values.ravel(), minlength=256).astype(np.float64)
    total, cum, cum_mean, mean = hist.sum(), np.cumsum(hist), np.cumsum(hist * np.arange(256)), 0.0
    mean = cum_mean[-1] / total
    between = (mean * cum - cum_mean) ** 2 / np.maximum(cum * (total - cum), 1e-9)
    return int(between.argmax())


def ink_masks(images: list[npt.NDArray[np.uint8]]) -> list[npt.NDArray[np.bool_]]:
    """Letter-body pixels per glyph.

    Banks draw text differently (_FONT: gold body, dark rim; _FONT+1: dark letters on an opaque
    light cell; _FONT+4: black body, gold highlights). Opaque pixels split into light and dark
    at the bank's Otsu threshold; the rim is the class that touches transparency or the cell
    edge more, so ink is the other one. Classes closer than RIM_MIN_CONTRAST mean no rim.
    """
    lums, opaques = [], []
    for im in images:
        opaques.append(im[..., 3] >= ALPHA_THRESHOLD)
        lums.append((im[..., :3] @ np.array([0.299, 0.587, 0.114])).astype(np.uint8))
    t = otsu(np.concatenate([lum[op] for lum, op in zip(lums, opaques, strict=True)]))
    touching = {True: [0, 0], False: [0, 0]}  # light? -> [touching edge, total]
    for lum, op in zip(lums, opaques, strict=True):
        outside = np.pad(~op, 1, constant_values=True)
        near = outside[:-2, 1:-1] | outside[2:, 1:-1] | outside[1:-1, :-2] | outside[1:-1, 2:]
        for light in (True, False):
            cls = op & ((lum > t) if light else (lum <= t))
            touching[light][0] += int((cls & near).sum())
            touching[light][1] += int(cls.sum())
    ratio = {k: v[0] / max(v[1], 1) for k, v in touching.items()}
    if abs(ratio[True] - ratio[False]) < RIM_MIN_CONTRAST:
        return opaques  # no rim (small fonts: pale letters, every pixel near the edge)
    light_ink = ratio[True] < ratio[False]
    return [op & ((lum > t) if light_ink else (lum <= t)) for lum, op in zip(lums, opaques, strict=True)]


def build(bank: Path, out: Path, style: str) -> int:
    glyphs = {c: bank / f"{bank.name}_{c}.png" for c in TEXT_CODES if (bank / f"{bank.name}_{c}.png").exists()}
    if BASELINE_REF not in glyphs:
        raise ValueError(f"{bank.name}: no 'H' glyph to find the baseline")
    codes = list(glyphs)
    images = []
    for png in glyphs.values():
        with Image.open(png) as im:
            images.append(np.asarray(im.convert("RGBA")))
    masks = dict(zip(codes, ink_masks(images), strict=True))
    ref = masks[BASELINE_REF]
    line_px = ref.shape[0]
    baseline_px = int(np.nonzero(ref.any(axis=1))[0].max()) + 1
    scale = UPM / line_px
    to_font = (scale, 0.0, 0.0, -scale, 0.0, baseline_px * scale)  # pixel y down -> font y up
    order, cmap, charstrings, metrics = [".notdef"], {}, {}, {".notdef": (int(UPM / 2), 0)}
    nd = T2CharStringPen(int(UPM / 2), None)
    charstrings[".notdef"] = nd.getCharString()
    gap = GLYPH_GAP_SOURCE_PX * HD_SCALE
    for code, mask in masks.items():
        name = f"uni{ord(bytes([code]).decode('cp1252')):04X}"
        width = mask.shape[1] + gap
        if code == ord(" ") and ord("n") in masks:
            width = max(width, round(masks[ord("n")].shape[1] * SPACE_OF_N))
        advance = round(width * scale)
        pen = T2CharStringPen(advance, None)
        if mask.any():
            trace(mask, pen, to_font)
        charstrings[name] = pen.getCharString()
        order.append(name)
        cmap[ord(bytes([code]).decode("cp1252"))] = name
        metrics[name] = (advance, 0)
    fb = FontBuilder(UPM, isTTF=False)
    fb.setupGlyphOrder(order)
    fb.setupCharacterMap(cmap)
    ps_name = f"GildeHD-{style}"
    fb.setupCFF(ps_name, {"FullName": f"{FAMILY} {style}"}, charstrings, {})
    fb.setupHorizontalMetrics(metrics)
    ascent, descent = round(baseline_px * scale), round((line_px - baseline_px) * scale)
    fb.setupHorizontalHeader(ascent=ascent, descent=-descent)
    fb.setupNameTable({"familyName": f"{FAMILY} {style}", "styleName": "Regular", "psName": ps_name})
    fb.setupOS2(sTypoAscender=ascent, sTypoDescender=-descent, usWinAscent=ascent, usWinDescent=descent)
    fb.setupPost()
    out.parent.mkdir(parents=True, exist_ok=True)
    fb.save(str(out))
    return len(glyphs)


def main() -> None:
    root = project_root()
    sprites = root / "hd/gfx/GILDE_ADD_ON_ENGLISH"
    banks = sorted(d for d in sprites.iterdir() if d.is_dir() and d.name.startswith("_FONT"))
    if not banks:
        raise SystemExit("no _FONT banks in hd/; run scripts/upscale.py first")
    for i, bank in enumerate(banks):
        n = build(bank, root / "hd/gfx/fonts" / f"{bank.name.replace('+', '_')}.otf", str(i))
        print(f"{bank.name}: {n} glyphs")


if __name__ == "__main__":
    main()
