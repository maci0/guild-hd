"""BGF material flags, read the way the engine reads them.

Each BGF texture record ends in a tag stream (bytes before 0x28) handled by the
GoldTL table at file offset 0x27b66c ({u32 tag, handler, 0} entries):
  0x0a <u8>  alpha type      d3_ReadMatAlphaType   (0x0044da30) -> material +0xc0
  0x26 <u8>  alpha value     (0x0044da60), optional
  0x0b <u8>  properties      d3_ReadMatProperties  (0x0044da90); bit 0 -> +0xc2,
             the same field d3_ParseMatColorKeying sets: pure black is transparent.
"""

from dataclasses import dataclass
from pathlib import Path

from europa_1400_tools.construct.bgf import Bgf

TAG_ALPHA_TYPE = 0x0A
TAG_ALPHA_VALUE = 0x26
TAG_PROPERTIES = 0x0B
PROP_COLOR_KEY = 0x01


@dataclass(frozen=True)
class Material:
    texture: str  # texture file name as stored in the BGF, e.g. "Flowers4.bmp"
    color_key: bool
    alpha_type: int
    alpha: int | None  # 0..255 when the record carries an alpha value


def parse_material(texture_name: str, tags: bytes) -> Material:
    if len(tags) < 4 or tags[0] != TAG_ALPHA_TYPE:
        raise ValueError(f"{texture_name}: unexpected material tags {tags[:8].hex()}")
    alpha_type, i, alpha = tags[1], 2, None
    if tags[i] == TAG_ALPHA_VALUE:
        alpha, i = tags[i + 1], i + 2
    if tags[i] != TAG_PROPERTIES:
        raise ValueError(f"{texture_name}: properties tag missing in {tags[:8].hex()}")
    return Material(texture_name, bool(tags[i + 1] & PROP_COLOR_KEY), alpha_type, alpha)


def bgf_materials(bgf: Bgf) -> list[Material]:
    return [parse_material(t.name, bytes(t.skip_until_28.skipped)) for t in bgf.textures]


def color_keyed_textures(original: Path) -> tuple[set[str], list[tuple[Path, str]]]:
    """Lowercase texture stems used by at least one colour-keyed material, plus unreadable BGFs."""
    keyed: set[str] = set()
    failures: list[tuple[Path, str]] = []
    for path in sorted((original / "resources").rglob("*.[bB][gG][fF]")):
        try:
            materials = bgf_materials(Bgf.from_file(path))
        except Exception as exc:  # noqa: BLE001 - upstream parser raises assorted types on unknown variants
            failures.append((path, f"{type(exc).__name__}: {exc}"))
            continue
        keyed.update(Path(m.texture).stem.lower() for m in materials if m.color_key)
    return keyed, failures
