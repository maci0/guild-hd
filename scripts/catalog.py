"""Index and analyse every file in original/; recommend what each asset needs next.

Usage: uv run scripts/catalog.py

Writes reports/catalog.sqlite (table assets) and reports/catalog.csv (local), plus the
committed docs/catalog-summary.md (counts) and docs/catalog-decisions.tsv (path, kind,
action, tool and reason for every asset). Each asset gets measured properties and one action:

  keep_hd      current hd/ output is the right method (ESRGAN image, subdivided model)
  ai_regen     regenerate with a generative model; column `tool` names the model class
  recreate     needs new authored work; the source holds too little to upscale from
  svg          flat-colour 2D art; vectorise to SVG
  font         bitmap font; rebuild as an outline font
  data         no visual or audio content (scripts, tables, containers, decoded siblings)

Rules are explicit heuristics over the measurements (see `decide_*`), with every
threshold a named constant below; `reason` records which rule fired. They rank
work, they do not grade quality: no measurement here compares HD output to a
ground truth.
"""

import csv
import hashlib
import json
import sqlite3
import struct
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import numpy.typing as npt
from europa_1400_tools.construct.bgf import Bgf
from PIL import Image, ImageFile

from bgf_gltf import resolve_texture, slots

ImageFile.LOAD_TRUNCATED_IMAGES = True  # one shipped texture is truncated; see docs/provenance.md

# Image measurements
QUANT_SHIFT = 4  # flatness counts colours at 4 bits per channel
COVERAGE = 0.90  # colours needed to cover this share of opaque pixels
EDGE_STEP = 48  # channel step counted as an edge
# Image rules
SVG_MAX_COLORS = 12  # flat art: this few quantised colours cover COVERAGE of pixels
SVG_MIN_FLAT = 0.6  # share of neighbouring foreground pixels with identical RGB; painted art has noise
SVG_MIN_SIDE = 16  # below this a sprite is a pixel glyph, not worth vectorising
TILE_SEAM_MAX = 1.6  # wrap seam no rougher than this x the interior neighbour step: tileable
RECREATE_MAX_SIDE = 32  # textures this small hold too little to upscale 128x
PAINTED_MIN_SIDE = 256  # painted UI art at least this big: diffusion repaint pays off
ESRGAN_MAX_FACTOR = 16  # beyond this upscale factor ESRGAN invents most of the detail
SOLID_COLOUR = -1.0  # tile_seam marker: no pixel differs from its neighbour
# Texture classes by folder (artists sorted textures into these) or name prefix
CHARACTER_DIRS = ("character",)  # _DYNAMIC/Character: head/body skin atlases
EFFECT_DIRS = ("partikel", "feuer_rauch", "effekte")
EFFECT_PREFIXES = ("fx_", "ef_")
EDITOR_DIRS = ("editor",)  # _DYNAMIC/Editor: marker colours for the level editor
SKY_DIRS = ("himmel",)
# Model rules
SHARP_DEG = 35.0  # same crease angle as blender_subdivide.py
THIN_MAX_RATIO = 0.08  # smallest / largest bbox side at or below this: plane, wall, beam, banner
PROP_MAX_EXTENT = 100.0  # model units; wing chair 51, coffin 67, houses 400-800
BOX_MAX_TRIS = 12  # a cube; regenerating a box gains nothing
COARSE_PROP_MAX_TRIS = 400  # compact props below this are too coarse for subdivision to help
ANIMATED_DIRS = ("character", "low_poly_character", "tiere")  # morph-animated (animations.bin groups)
VEGETATION_DIRS = ("vegetation",)
# Audio rules
LOSSY_PCM_MAX_RATE = 22050  # at or below: narrow band, AI bandwidth extension applies
SPEECH_DIRS = ("sprache_english",)

TEXTURE_TOOL = "PBR material generator (albedo/normal/roughness), seeded by the original"
REPAINT_TOOL = "diffusion img2img with tile ControlNet, low denoise"
DECAL_TOOL = "diffusion img2img with tile + lineart ControlNet (layout must not move)"
MESH_TOOL = "image-to-3D (e.g. TRELLIS/Hunyuan3D) from renders, then retopology"
SPEECH_TOOL = "speech enhancement + bandwidth extension (AudioSR/Resemble Enhance class)"
SFX_TOOL = "audio super-resolution (AudioSR class); text-to-audio for generic ambiences"
MUSIC_TOOL = "codec-artefact removal + audio super-resolution; stems would be better"
VIDEO_TOOL = "video super-resolution (temporal VSR) + frame interpolation"
FOLIAGE_TOOL = "alpha-aware foliage atlas generation (diffusion with alpha output)"

DECISION_COLUMNS = ["path", "kind", "action", "tool", "reason"]
IMAGE_EXT = {".bmp", ".png"}
AUDIO_EXT = {".wav", ".mp3"}


@dataclass
class Asset:
    path: str
    kind: str
    group: str
    ext: str
    bytes: int
    sha256: str = ""
    duplicates: int = 0  # other files in original/ with identical bytes
    action: str = "data"
    tool: str = ""
    reason: str = ""
    hd_path: str = ""
    hd_bytes: int = 0
    # images
    width: int = 0
    height: int = 0
    mode: str = ""
    alpha_frac: float = 0.0
    colors90: int = 0
    flat_frac: float = 0.0
    edge_frac: float = 0.0
    tile_seam: float = 0.0
    upscale: float = 0.0
    color_keyed: int = 0
    used_by_models: int = 0
    # models
    tris: int = 0
    sharp_frac: float = 0.0
    tex_slots: int = 0
    untextured_tris: int = 0
    missing_textures: int = 0
    extent_min: float = 0.0  # smallest bounding-box side, model units
    extent_max: float = 0.0
    # audio and video
    codec: str = ""
    sample_rate: int = 0
    channels: int = 0
    bits: int = 0
    duration_s: float = 0.0
    extra: dict[str, object] = field(default_factory=dict)


def project_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    raise SystemExit("pyproject.toml not found above scripts/")


def classify(rel: Path) -> tuple[str, str]:
    """(kind, group) from the path inside original/."""
    parts = [p.lower() for p in rel.parts]
    ext = rel.suffix.lower()
    group = "/".join(rel.parts[: 3 if parts[0] == "resources" else 2])
    if parts[:2] == ["resources", "textures"] and ext in IMAGE_EXT:
        return "texture", group
    if parts[0] == "gfx" and ext == ".png" and len(parts) > 2 and parts[1] != "bmp":
        return "sprite", "/".join(rel.parts[:3])
    if parts[0] == "gfx" and ext in IMAGE_EXT:
        return "ui_bitmap", group
    if ext == ".bgf":
        return "model", group
    if ext in AUDIO_EXT:
        return ("music" if parts[0] == "msx" else "sound"), group
    if ext == ".mpg":
        return "video", group
    return "data", group


def image_metrics(a: Asset, path: Path) -> npt.NDArray[np.uint8]:
    with Image.open(path) as im:
        im.load()
        a.mode = im.mode
        rgba = np.asarray(im.convert("RGBA"))
    a.height, a.width = rgba.shape[:2]
    opaque = rgba[..., 3] > 0
    a.alpha_frac = round(1 - float(opaque.mean()), 4)
    rgb = rgba[..., :3]
    px = rgb[opaque] >> QUANT_SHIFT if opaque.any() else rgb.reshape(-1, 3) >> QUANT_SHIFT
    _, counts = np.unique(px, axis=0, return_counts=True)
    counts = np.sort(counts)[::-1]
    a.colors90 = int(np.searchsorted(np.cumsum(counts), COVERAGE * counts.sum()) + 1)
    f = rgb.astype(np.int16)
    dx = np.abs(np.diff(f, axis=1)).max(axis=2)
    dy = np.abs(np.diff(f, axis=0)).max(axis=2)
    # flatness over foreground: a large flat background must not make painted art look vector
    packed = (rgb[..., 0].astype(np.int32) << 16) | (rgb[..., 1].astype(np.int32) << 8) | rgb[..., 2]
    vals, n = np.unique(packed[opaque], return_counts=True) if opaque.any() else (np.array([0]), np.array([0]))
    fg = opaque & (packed != vals[n.argmax()])
    both = fg[:, 1:] & fg[:, :-1]
    a.flat_frac = round(float((dx[both] == 0).mean()), 4) if both.any() else 0.0
    steps = [float((d > EDGE_STEP).mean()) for d in (dx, dy) if d.size]
    a.edge_frac = round(sum(steps) / len(steps), 4) if steps else 0.0
    if a.width > 2 and a.height > 2:
        interior = (np.abs(np.diff(f, axis=1)).mean() + np.abs(np.diff(f, axis=0)).mean()) / 2
        seam = (np.abs(f[:, 0] - f[:, -1]).mean() + np.abs(f[0] - f[-1]).mean()) / 2
        a.tile_seam = round(float(seam / interior), 3) if interior > 0 else SOLID_COLOUR
    return rgb


def decide_image(a: Asset, font_banks: set[str]) -> None:
    side = max(a.width, a.height)
    bank = Path(a.path).parent.name.split("+")[0]
    if a.kind == "sprite" and bank in font_banks:
        a.action, a.reason = "font", "glyphs of a _FONT shapebank"
        a.tool = "rebuild as OTF/TTF (trace glyphs or match a period typeface)"
    elif a.kind == "texture":
        parts = [q.lower() for q in Path(a.path).parts]
        name = parts[-1]
        if any(d in parts for d in CHARACTER_DIRS):
            a.action, a.tool = "recreate", "paint on the new character models (diffusion-assisted texturing)"
            a.reason = "character skin atlas; follows the character model rebuild"
        elif any(d in parts for d in EFFECT_DIRS) or name.startswith(EFFECT_PREFIXES):
            a.action, a.tool = "recreate", "simulate (EmberGen/Blender) and render new flipbooks or shaders"
            a.reason = "effect/particle frame: upscaled frames keep 2002 motion and shape"
        elif any(d in parts for d in EDITOR_DIRS):
            a.action, a.reason = "data", "level-editor marker colour"
        elif any(d in parts for d in SKY_DIRS):
            a.action, a.tool = "ai_regen", "HDR sky/panorama generation"
            a.reason = "sky texture: a modern renderer wants an HDR environment"
        elif a.tile_seam == SOLID_COLOUR:
            a.action, a.reason = "keep_hd", "solid colour: upscaling changes nothing"
        elif side <= RECREATE_MAX_SIDE:
            a.action, a.reason = "recreate", f"source {side}px: too little to upscale {a.upscale:.0f}x"
            a.tool = "paint new, or text-to-texture diffusion from a description of the original"
        elif a.color_keyed:
            a.action, a.tool = "ai_regen", FOLIAGE_TOOL
            a.reason = "colour-keyed cutout: binary key leaves stair-stepped, dark-rimmed edges"
        elif a.tile_seam <= TILE_SEAM_MAX:
            a.action, a.tool = "ai_regen", TEXTURE_TOOL
            a.reason = f"tileable material (seam {a.tile_seam}); HD has albedo only, no PBR maps"
        elif a.upscale > ESRGAN_MAX_FACTOR:
            a.action, a.tool = "ai_regen", DECAL_TOOL
            a.reason = f"unique layout upscaled {a.upscale:.0f}x: mostly invented detail"
        else:
            a.action, a.reason = "keep_hd", f"unique layout, upscale {a.upscale:.0f}x within ESRGAN range"
    elif a.colors90 <= SVG_MAX_COLORS and a.flat_frac >= SVG_MIN_FLAT and side >= SVG_MIN_SIDE:
        a.action, a.tool = "svg", "trace (potrace/vtracer), then hand-correct"
        a.reason = f"flat colour: {a.colors90} colours cover {COVERAGE:.0%}, {a.flat_frac:.0%} exact runs"
    elif side >= PAINTED_MIN_SIDE:
        a.action, a.tool = "ai_regen", REPAINT_TOOL
        a.reason = f"painted art {side}px: ESRGAN smooths brushwork at 4x"
    else:
        a.action, a.reason = "keep_hd", f"small painted sprite {side}px"


def model_metrics(a: Asset, path: Path, textures: dict[str, Path], uses: Counter[str], keyed: set[str]) -> list[str]:
    """Fill model columns; return texture names no shipped file resolves."""
    bgf = Bgf.from_file(path)
    maps = bgf.mapping_object
    pos = np.array([[v.vertex1.x, v.vertex1.y, v.vertex1.z] for v in maps.vertex_mappings], np.float64)
    faces = np.array([[p.face.a, p.face.b, p.face.c] for p in maps.polygons], np.int64)
    slot_list = slots(bgf)
    a.tris, a.tex_slots = len(faces), len(slot_list)
    unresolved: list[str] = []
    a.untextured_tris = sum(1 for p in maps.polygons if p.texture_index >= len(slot_list))
    for s in slot_list:
        if s.color_key:
            keyed.add(s.name)
        tex = resolve_texture(s.name, textures)
        if tex is None:
            a.missing_textures += 1
            unresolved.append(s.name)
        else:
            uses[tex.as_posix()] += 1
    if len(faces) == 0:
        return unresolved
    # weld by position so UV seams do not read as open edges
    _, weld = np.unique(np.round(pos, 4), axis=0, return_inverse=True)
    f = weld.reshape(-1)[faces]
    p = pos
    n = np.cross(p[faces[:, 1]] - p[faces[:, 0]], p[faces[:, 2]] - p[faces[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    edges: dict[tuple[int, int], list[int]] = {}
    for i, (x, y, z) in enumerate(f):
        for u, v in ((x, y), (y, z), (z, x)):
            edges.setdefault((min(u, v), max(u, v)), []).append(i)
    sharp = total = 0
    cos_sharp = np.cos(np.radians(SHARP_DEG))
    for fs in edges.values():
        total += 1
        if len(fs) != 2 or float(n[fs[0]] @ n[fs[1]]) < cos_sharp:
            sharp += 1
    a.sharp_frac = round(sharp / total, 3) if total else 0.0
    ext = pos.max(axis=0) - pos.min(axis=0)
    a.extent_min, a.extent_max = round(float(ext.min()), 3), round(float(ext.max()), 3)
    return unresolved


def decide_model(a: Asset) -> None:
    parts = [p.lower() for p in Path(a.path).parts]
    if any(d in parts for d in ANIMATED_DIRS):
        a.action, a.tool = "recreate", "model + rig + skin (morph .baf animations do not survive subdivision)"
        a.reason = "animated character/animal"
    elif any(d in parts for d in VEGETATION_DIRS):
        a.action, a.tool = "recreate", "procedural vegetation (geometry nodes/SpeedTree class) with HD foliage"
        a.reason = "vegetation cards: subdivision rounds the planes, adds no foliage"
    else:
        if a.extent_max == 0 or a.extent_min / a.extent_max <= THIN_MAX_RATIO:
            a.action, a.reason = "keep_hd", "flat or thin part (floor, wall, beam, banner): detail lives in the texture"
        elif a.extent_max > PROP_MAX_EXTENT:
            a.action, a.reason = "keep_hd", f"architecture ({a.extent_max:.0f} units): HD textures carry it"
        elif a.tris <= BOX_MAX_TRIS:
            a.action, a.reason = "keep_hd", f"box primitive ({a.tris} tris): detail lives in the texture"
        elif a.tris < COARSE_PROP_MAX_TRIS:
            a.action, a.tool = "ai_regen", MESH_TOOL
            a.reason = f"compact prop, {a.tris} tris: too coarse for subdivision to add form"
        else:
            a.action, a.reason = "keep_hd", f"compact prop, {a.tris} tris: enough geometry for subdivision"
    if a.missing_textures:
        a.reason += f"; {a.missing_textures} texture slot(s) need new textures"


def riff_metrics(a: Asset, data: bytes) -> None:
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("not RIFF/WAVE")
    i, byte_rate, data_len = 12, 0, 0
    while i + 8 <= len(data):
        cid, size = data[i : i + 4], struct.unpack_from("<I", data, i + 4)[0]
        if cid == b"fmt ":
            fmt, a.channels, a.sample_rate, byte_rate, _, a.bits = struct.unpack_from("<HHIIHH", data, i + 8)
            a.codec = {1: "pcm", 2: "ms_adpcm", 17: "ima_adpcm", 85: "mp3"}.get(fmt, f"wav_fmt_{fmt}")
        elif cid == b"data":
            data_len = size
        i += 8 + size + (size & 1)
    a.duration_s = round(data_len / byte_rate, 3) if byte_rate else 0.0


MP3_RATES = {3: (44100, 48000, 32000), 2: (22050, 24000, 16000), 0: (11025, 12000, 8000)}
MP3_KBPS_L3 = (0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320)
MP3_KBPS_L3_V2 = (0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160)


def mp3_metrics(a: Asset, data: bytes) -> None:
    """First MPEG audio frame header (after an ID3v2 tag, if any); duration assumes CBR."""
    i = (
        10 + ((data[6] & 0x7F) << 21 | (data[7] & 0x7F) << 14 | (data[8] & 0x7F) << 7 | data[9] & 0x7F)
        if data[:3] == b"ID3"
        else 0
    )
    while i + 4 <= len(data) and not (data[i] == 0xFF and data[i + 1] & 0xE0 == 0xE0):
        i += 1
    if i + 4 > len(data):
        raise ValueError("no MPEG audio frame")
    h = int.from_bytes(data[i : i + 4], "big")
    version, rate_i, br_i = (h >> 19) & 3, (h >> 10) & 3, (h >> 12) & 15
    if version == 1 or rate_i == 3 or br_i in (0, 15):
        raise ValueError(f"unsupported MPEG header {h:08x}")
    kbps = (MP3_KBPS_L3 if version == 3 else MP3_KBPS_L3_V2)[br_i]
    a.codec, a.sample_rate, a.channels = "mp3", MP3_RATES[version][rate_i], 1 if (h >> 6) & 3 == 3 else 2
    a.extra["kbps"] = kbps
    a.duration_s = round((len(data) - i) * 8 / (kbps * 1000), 3)


def decide_audio(a: Asset) -> None:
    parts = [p.lower() for p in Path(a.path).parts]
    if a.kind == "music":
        a.action, a.tool = "ai_regen", MUSIC_TOOL
        a.reason = f"{a.extra.get('kbps')} kbps MP3"
    elif any(d in parts for d in SPEECH_DIRS):
        a.action, a.tool = "ai_regen", SPEECH_TOOL
        a.reason = f"voice, {a.sample_rate} Hz {a.codec} {a.bits}-bit"
    elif a.sample_rate <= LOSSY_PCM_MAX_RATE or a.codec.endswith("adpcm"):
        a.action, a.tool = "ai_regen", SFX_TOOL
        a.reason = f"{a.sample_rate} Hz {a.codec} {a.bits}-bit"
    else:
        a.action, a.reason = "keep_hd", f"{a.sample_rate} Hz {a.codec}: already full band"


def mpeg1_metrics(a: Asset, data: bytes) -> None:
    i = data.find(b"\x00\x00\x01\xb3")
    if i < 0:
        raise ValueError("no MPEG-1 sequence header")
    w = (data[i + 4] << 4) | (data[i + 5] >> 4)
    h = ((data[i + 5] & 0x0F) << 8) | data[i + 6]
    a.codec, a.width, a.height = "mpeg1video", w, h
    a.action, a.tool = "ai_regen", VIDEO_TOOL
    a.reason = f"{w}x{h} MPEG-1"


def main() -> None:
    root = project_root()
    original, hd, reports = root / "original", root / "hd", root / "reports"
    reports.mkdir(exist_ok=True)
    banks = json.loads((original / "gfx/GILDE_ADD_ON_ENGLISH/shapebanks.json").read_text())
    font_banks = {b["name"].split("+")[0] for b in banks if b["is_font"]}
    textures: dict[str, Path] = {}
    for p in sorted((original / "resources/textures").rglob("*")):
        if p.is_file():
            textures.setdefault(p.stem.lower(), p.relative_to(original))
    keyed_names: set[str] = set()
    uses: Counter[str] = Counter()
    absent: Counter[str] = Counter()  # texture names models use that TEXTURES.bin lacks
    absent_on_characters: set[str] = set()
    assets: list[Asset] = []
    errors: list[tuple[str, str]] = []

    files = sorted(p for p in original.rglob("*") if p.is_file())
    print(f"{len(files)} files")
    for path in files:
        rel = path.relative_to(original)
        kind, group = classify(rel)
        a = Asset(rel.as_posix(), kind, group, rel.suffix.lower(), path.stat().st_size)
        a.sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        # decoded siblings and containers are indexed as data; the asset row is the source
        if rel.suffix.lower() in (".glb", ".json") or kind == "data":
            a.reason = "container, table, script or decoded sibling"
        try:
            if kind in ("texture", "sprite", "ui_bitmap"):
                image_metrics(a, path)
                hd_rel = rel.with_suffix(".png")
                if (hd / hd_rel).exists():
                    a.hd_path, a.hd_bytes = hd_rel.as_posix(), (hd / hd_rel).stat().st_size
                    with Image.open(hd / hd_rel) as him:
                        a.upscale = round(max(him.size) / max(a.width, a.height), 2)
            elif kind == "model":
                unresolved = model_metrics(a, path, textures, uses, keyed_names)
                absent.update(unresolved)
                if any(d in (q.lower() for q in rel.parts) for d in ANIMATED_DIRS):
                    absent_on_characters.update(unresolved)
                hd_rel = rel.with_suffix(".glb")
                if (hd / hd_rel).exists():
                    a.hd_path, a.hd_bytes = hd_rel.as_posix(), (hd / hd_rel).stat().st_size
            elif kind in ("sound", "music"):
                data = path.read_bytes()
                (mp3_metrics if a.ext == ".mp3" else riff_metrics)(a, data)
                decide_audio(a)
            elif kind == "video":
                with path.open("rb") as fh:
                    mpeg1_metrics(a, fh.read(1 << 16))
        except Exception as exc:  # noqa: BLE001 - one unreadable file must not stop the index; it is reported
            errors.append((a.path, f"{type(exc).__name__}: {exc}"))
            a.reason = f"unreadable: {type(exc).__name__}"
        assets.append(a)

    by_hash = Counter(a.sha256 for a in assets if a.sha256)
    for a in assets:
        a.duplicates = by_hash[a.sha256] - 1 if a.sha256 else 0
        if a.kind == "texture":
            a.color_keyed = int(Path(a.path).stem.lower() in keyed_names)
            a.used_by_models = uses.get(a.path, 0)
        if a.kind in ("texture", "sprite", "ui_bitmap") and a.width:
            decide_image(a, font_banks)
        elif a.kind == "model" and a.tris:
            decide_model(a)
        elif a.kind == "model":
            a.reason = "no polygons parsed"

    for name, n in sorted(absent.items()):
        a = Asset(f"<missing>/resources/textures/{name}", "texture_missing", "resources/textures", "", 0)
        a.used_by_models = n
        a.action, a.reason = "recreate", "referenced by models, absent from TEXTURES.bin"
        if name in absent_on_characters:
            a.tool = "used by character models (part composited at runtime): author with the new skins"
        assets.append(a)

    write_outputs(assets, errors, reports)


def write_outputs(assets: list[Asset], errors: list[tuple[str, str]], reports: Path) -> None:
    rows = []
    for a in assets:
        d = asdict(a)
        d["extra"] = json.dumps(d["extra"]) if d["extra"] else ""
        rows.append(d)
    cols = list(rows[0])
    db = reports / "catalog.sqlite"
    db.unlink(missing_ok=True)
    con = sqlite3.connect(db)
    quoted = ", ".join('"' + c + '"' for c in cols)  # "group" is an SQL keyword
    con.execute(f"CREATE TABLE assets ({quoted}, PRIMARY KEY (path))")
    con.executemany(f"INSERT INTO assets VALUES ({', '.join('?' * len(cols))})", [tuple(r.values()) for r in rows])
    con.execute("CREATE TABLE errors (path, error)")
    con.executemany("INSERT INTO errors VALUES (?, ?)", errors)
    con.commit()
    with (reports / "catalog.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    # published per-asset decisions: paths and verdicts only, no measurements of game content
    with (reports.parent / "docs" / "catalog-decisions.tsv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=DECISION_COLUMNS, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    by = Counter((a.kind, a.action) for a in assets)
    kinds = sorted({k for k, _ in by})
    actions = ["keep_hd", "ai_regen", "recreate", "svg", "font", "data"]
    lines = [
        "# Asset catalog summary",
        "",
        "Generated by `scripts/catalog.py` from the local extraction; per-asset rows go to",
        "`reports/catalog.sqlite` (not published). Rules: [catalog.md](catalog.md); model per",
        "category and status: [regen.md](regen.md).",
        "",
    ]
    lines += ["| kind | " + " | ".join(actions) + " | total |", "|---" * (len(actions) + 2) + "|"]
    for k in kinds:
        cells = [str(by.get((k, act), "")) for act in actions]
        lines.append(f"| {k} | " + " | ".join(cells) + f" | {sum(by[(k, act)] for act in actions)} |")
    lines += ["", "## By group and action (non-data)", ""]
    grp = Counter((a.kind, a.group, a.action, a.tool) for a in assets if a.action != "data")
    lines += ["| kind | group | action | tool | n |", "|---|---|---|---|---|"]
    for (k, g, act, tool), n in sorted(grp.items(), key=lambda t: (t[0][0], -t[1])):
        lines.append(f"| {k} | {g} | {act} | {tool} | {n} |")
    lines += ["", f"## Unreadable files ({len(errors)})", ""] + [f"- `{p}`: {e}" for p, e in errors]
    (reports.parent / "docs" / "catalog-summary.md").write_text("\n".join(lines) + "\n")
    print(f"{len(assets)} assets indexed, {len(errors)} unreadable")
    for (k, act), n in sorted(by.items()):
        print(f"  {k:10} {act:9} {n}")


if __name__ == "__main__":
    main()
