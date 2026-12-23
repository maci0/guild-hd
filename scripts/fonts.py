"""Build six CFF faces and their gilded COLR editions from the vector masters in lettering.py."""

import unicodedata
from functools import lru_cache
from pathlib import Path

import cairocffi as cairo
import pathops
from font_symbols import COLOURS, PRIVATE, symbols
from fontTools.feaLib.builder import addOpenTypeFeaturesFromString
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.boundsPen import BoundsPen
from fontTools.pens.cairoPen import CairoPen
from fontTools.pens.t2CharStringPen import T2CharStringPen
from fontTools.svgLib.path import parse_path
from fontTools.ttLib import TTFont
from lettering import BOOK, MARKS, NUMBERS, RETURNS
from PIL import Image

# _FONT/+2 are light and dark manuscript, +4 the narrow hand, +1/+3/+5 small menu lettering.
# Pen breadth, nib aspect, horizontal scale and sidebearing in a 1000-unit em.
HANDS = (
    (118, 0.44, 0.97, 28),
    (88, 0.76, 0.98, 50),
    (103, 0.46, 0.97, 31),
    (82, 0.80, 0.96, 49),
    (124, 0.48, 0.86, 30),
    (72, 0.80, 0.96, 53),
)
ACCENTS = {
    "\u0304": "M-141 44H141",
    "\u0306": "M-133 122Q0 -60 133 122",
    "\u0307": "M-30 12L30 90",
    "\u030b": "M-131 0L-30 125M25 0L126 125",
    "\u030c": "M-134 111L0 0L134 111",
    "\u0328": "M33 8Q-130 -157 71 -154",
    "\u0308": "M-99 0V93M99 0V93",
    "\u0301": "M-57 0L68 119",
    "\u0300": "M57 0L-68 119",
    "\u0302": "M-137 0L0 103L137 0",
    "\u0303": "M-149 16C-37 159 37 -53 149 90",
    "\u030a": "M0 0C-110 0 -110 153 0 153C110 153 110 0 0 0Z",
    "\u0327": "M0 0L-35 -72Q133 -130 -53 -183",
}
PALETTE = [(0.28, 0.12, 0.035, 1), (0.72, 0.36, 0.05, 1), (1, 0.94, 0.69, 1), (0.98, 0.73, 0.25, 1)]


def stroke(data: str, weight: float, aspect: float, angle: float = 0) -> pathops.Path:
    pen = pathops.Path()
    parse_path(data, pen.getPen())
    pen = pen.transform(scaleY=1 / aspect, skewY=-angle / aspect)
    pen.stroke(weight, pathops.LineCap.BUTT_CAP, pathops.LineJoin.MITER_JOIN, 2.75)
    pen.convertConicsToQuads()
    pen.simplify()
    return pen.transform(scaleY=aspect, skewY=angle)


def alphabet(bank: int) -> dict[str, pathops.Path]:
    weight, aspect, width, _ = HANDS[bank]
    paths = {c: stroke(d, weight, aspect, 0.45 if bank in (0, 2, 4) else 0.28) for c, d in (BOOK | NUMBERS).items()}
    if bank in (0, 2, 4):
        for char, drawing in RETURNS.items():
            paths[char] = pathops.op(paths[char], stroke(drawing, 32, 1), pathops.PathOp.UNION)
    paths.update({c: stroke(d, min(weight, 77), max(aspect, 0.82)) for c, d in MARKS.items()})
    for c in "Øø":
        body = paths["O" if c == "Ø" else "o"]
        x, y, right, top = body.bounds
        slash = stroke(f"M{x} {y}L{right} {top}", 55, 1)
        paths[c] = pathops.op(body, slash, pathops.PathOp.UNION)
    paths["\xad"] = paths["-"]
    for c, letter in [("©", "C"), ("®", "R")]:
        ring = stroke(BOOK["O"], 54, 1).transform(scaleX=1.23)
        initial = paths[letter].transform(scaleX=0.49, scaleY=0.49, translateX=193, translateY=175)
        paths[c] = pathops.op(ring, initial, pathops.PathOp.UNION)
    for c, digit in zip("¹²³", "123", strict=True):
        paths[c] = paths[digit].transform(scaleX=0.55, scaleY=0.55, translateY=315)
    for c, num, den in [("¼", "¹", "4"), ("½", "¹", "2"), ("¾", "³", "4")]:
        frac = pathops.op(paths[num], paths["/"].transform(translateX=110), pathops.PathOp.UNION)
        paths[c] = pathops.op(
            frac, paths[den].transform(scaleX=0.55, scaleY=0.55, translateX=366), pathops.PathOp.UNION
        )
    for char, a, b in [
        ("Ĳ", "I", "J"),
        ("ĳ", "i", "j"),
        ("Ŀ", "L", "·"),
        ("ŀ", "l", "·"),
        ("ŉ", "’", "n"),
        ("Œ", "O", "E"),
        ("œ", "o", "e"),
        ("™", "T", "M"),
    ]:
        first, second = paths[a], paths[b]
        gap = -85 if char in "Œœ" else 45
        second = second.transform(translateX=first.bounds[2] - second.bounds[0] + gap)
        paths[char] = pathops.op(first, second, pathops.PathOp.UNION)
    paths["™"] = paths["™"].transform(scaleX=0.51, scaleY=0.51, translateY=350)
    dotless_j = stroke(BOOK["j"].split("M-16")[0], weight, aspect)
    for code in range(192, 384):
        char = chr(code)
        parts = unicodedata.normalize("NFD", char)
        if len(parts) != 2 or parts[1] not in ACCENTS:
            continue
        base, mark = parts
        body = dotless_j if base == "j" else paths["ı" if base == "i" else base]
        left, bottom, right, top = body.bounds
        accent = stroke(ACCENTS[mark], min(77, weight), 0.83)
        x = (left + right) / 2
        y = min(top + 78, 980 - accent.bounds[3])
        if mark in ("\u0327", "\u0328"):
            y = max(bottom + 16, -260 - accent.bounds[1])
            if mark == "\u0328":
                x = right - 52
        accent = accent.transform(translateX=x, translateY=y)
        paths[char] = pathops.op(body, accent, pathops.PathOp.UNION)
    paths[" "] = paths["\xa0"] = pathops.Path()
    return {char: p.transform(scaleX=width) for char, p in paths.items()}


def gild(face: pathops.Path) -> list[pathops.Path]:
    # Offset the actual outlines so the bevel follows curves at every display size.
    edge = face.transform()
    edge.stroke(18, pathops.LineCap.BUTT_CAP, pathops.LineJoin.BEVEL_JOIN, 2)
    edge.convertConicsToQuads()
    inset = pathops.op(face, edge, pathops.PathOp.DIFFERENCE)
    highlight = pathops.op(inset, inset.transform(translateX=-7, translateY=11), pathops.PathOp.INTERSECTION)
    gold = pathops.op(highlight, highlight.transform(translateX=6, translateY=-9), pathops.PathOp.INTERSECTION)
    return [inset, highlight, gold]


def build(bank: int, dest: Path, *, gold: bool = False) -> None:
    paths = alphabet(bank)
    icons = symbols(paths)
    paths.update({chr(PRIVATE + slot): p for slot, (p, _) in icons.items()})
    gap = HANDS[bank][3]
    order, cmap, metrics, strings, layers = [], {}, {}, {}, {}

    def add(name: str, p: pathops.Path, advance: int) -> None:
        pen = T2CharStringPen(advance, None)
        p.draw(pen)
        order.append(name)
        strings[name] = pen.getCharString()
        metrics[name] = (advance, round(p.bounds[0]) if len(p) else 0)

    add(".notdef", stroke("M75 35H475V665H75Z", 58, 1), 550)
    for char, p in paths.items():
        name = f"uni{ord(char):04X}"
        cmap[ord(char)] = name
        if not len(p):
            add(name, p, 300)
            continue
        left, _, right, _ = p.bounds
        advance = round(right - left + 2 * gap)
        if char in NUMBERS:
            advance = 650
        offset = (advance - left - right) / 2
        p = p.transform(translateX=offset)
        add(name, p, advance)
        if gold:
            if ord(char) >= PRIVATE:
                layers[name] = []
                for i, (part, colour) in enumerate(icons[ord(char) - PRIVATE][1]):
                    layer = f"{name}.part{i}"
                    add(layer, part.transform(translateX=offset), advance)
                    layers[name].append((layer, colour))
                continue
            layers[name] = [(name, 0)]
            for i, region in enumerate(gild(p), 1):
                layer = f"{name}.gold{i}"
                add(layer, region, advance)
                layers[name].append((layer, i))

    family = f"Gilde {'Gold' if gold else 'HD'} {bank}"
    ps_name = family.replace(" ", "-")
    fb = FontBuilder(1000, isTTF=False)
    fb.setupGlyphOrder(order)
    fb.setupCharacterMap(cmap)
    fb.setupCFF(ps_name, {"FullName": family, "FamilyName": family}, strings, {})
    fb.setupHorizontalMetrics(metrics)
    fb.setupHorizontalHeader(ascent=990, descent=-270)
    fb.setupNameTable({"familyName": family, "styleName": "Regular", "psName": ps_name, "fullName": family})
    fb.setupOS2(sTypoAscender=990, sTypoDescender=-270, usWinAscent=990, usWinDescent=270, sxHeight=505, sCapHeight=700)
    fb.setupPost()
    if gold:
        fb.setupCOLR(layers, version=0)
        fb.setupCPAL([PALETTE + [tuple(v / 255 for v in bytes.fromhex(c)) + (1.0,) for c in COLOURS]])
    pairs = []
    for first, seconds in [
        ("A", "VTWY"),
        ("V", "Aaeou.,"),
        ("W", "Aaeo.,"),
        ("T", "Aaeoru.,"),
        ("Y", "Aaeou.,"),
        ("F", "Aao.,"),
        ("L", "TVWY"),
        ("P", "Aa.,"),
        ("r", ".,"),
    ]:
        for second in seconds:
            tuck = 38 if bank in (0, 2, 4) else 64
            pairs.append(f"pos {cmap[ord(first)]} {cmap[ord(second)]} -{tuck};")
    addOpenTypeFeaturesFromString(fb.font, "feature kern { " + " ".join(pairs) + " } kern;")
    dest.parent.mkdir(parents=True, exist_ok=True)
    fb.save(str(dest))


def slot_char(bank: int, code: int) -> str | None:
    # Sheet inspection: 4, 16 and 216 contain stray edge pixels in a few banks.
    if code in (4, 16, 216):
        return None
    if code in (17, 18, 19, 20, 64, 123, 139) or 91 <= code <= 95 or 128 <= code <= 170:
        return chr(PRIVATE + code)
    if code == 217 and bank in (0, 2, 4):
        return "é"
    if bank == 0 and code in (1, 2, 3):
        return str(code)
    return {21: "§", 22: "%", 60: "“", 62: "„", 96: "”"}.get(code, chr(code))


def coloured(bank: int, code: int) -> bool:
    return bank in (0, 1, 5) or code in (17, 18, 19, 20) or 92 <= code <= 95 or (128 <= code <= 170 and code != 139)


@lru_cache(maxsize=2)
def load_face(font: Path) -> TTFont:
    return TTFont(font)


def render_cell(src: Path, dest: Path, size: tuple[int, int], font: Path, bank: int) -> None:
    """Render the CFF outlines directly into the original ink box at any resolution."""
    code = int(src.stem.rsplit("_", 1)[1])
    char = slot_char(bank, code)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as im:
        bounds = im.getchannel("A").getbbox()
        if not bounds:
            Image.new("P", size, 0).save(dest, "PNG", bits=1, transparency=0)
            return
        if char is None:
            im.resize(size, Image.Resampling.NEAREST).save(dest, "PNG")
            return
        sx, sy = size[0] / im.width, size[1] / im.height
    face = load_face(font)
    glyphs = face.getGlyphSet()
    cmap = face.getBestCmap()
    if not cmap or ord(char) not in cmap:
        raise ValueError(f"Missing character for {src}")
    key = cmap[ord(char)]
    layers = []
    if coloured(bank, code):
        palette = face["CPAL"].palettes[0]
        for part in face["COLR"].ColorLayers[key]:
            c = palette[part.colorID]
            layers.append((part.name, (c.red, c.green, c.blue)))
    else:
        layers.append((key, (33, 18, 9)))
    pen = BoundsPen(glyphs)
    for name, _ in layers:
        glyphs[name].draw(pen)
    if not pen.bounds:
        raise ValueError(f"Missing ink for {src}")
    l, b, r, t = pen.bounds
    # _FONT_19 has one pixel at x=31 beyond the round coin. _20 has debris outside its frame.
    if bank == 0 and code in (19, 20):
        bounds = (0, 1, 16, 17) if code == 19 else (0, 0, 26, 18)
    x, y, right, bottom = bounds
    surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, *size)
    ctx = cairo.Context(surface)
    ctx.translate(sx * x, sy * y)
    ctx.scale(sx * (right - x) / (r - l), -sy * (bottom - y) / (t - b))
    ctx.translate(-l, -t)
    for name, rgb in layers:
        glyphs[name].draw(CairoPen(glyphs, ctx))
        ctx.set_source_rgb(*(v / 255 for v in rgb))
        ctx.fill()
    surface.write_to_png(str(dest))


def sprites(src: Path, hd: Path, bank: int, font: Path) -> None:
    for p in sorted(src.glob("*.png")):
        with Image.open(p) as im:
            w, h = im.size
            if not im.getchannel("A").getbbox():
                continue
        for scale, base in ((4, hd), (8, hd / "ultra")):
            render_cell(p, base / "gfx/GILDE_ADD_ON_ENGLISH" / src.name / p.name, (w * scale, h * scale), font, bank)


def generate(root: Path, hd: Path) -> None:
    for i in range(len(HANDS)):
        stem = "_FONT" if i == 0 else f"_FONT_{i}"
        bank = root / "original/gfx/GILDE_ADD_ON_ENGLISH" / stem.replace("_FONT_", "_FONT+")
        if not (bank / f"{bank.name}_72.png").exists():
            raise FileNotFoundError(f"{bank}: missing original letter H")
        mono = hd / "gfx/fonts" / f"{stem}.otf"
        gold = hd / "ultra/gfx/fonts" / f"{stem}_Gold.otf"
        build(i, mono)
        build(i, gold, gold=True)
        load_face.cache_clear()
        sprites(bank, hd, i, gold)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    generate(root, root / "hd")
