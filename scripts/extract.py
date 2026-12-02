"""Extract every Europa 1400 Gold asset into original/, laid out as the game's VFS sees it.

Usage: uv run scripts/extract.py GAME_DIR

The engine mounts each resources/*.bin ZIP as a directory named after the
archive stem, lowercased (guild-rebrew src/Develop/Units/vfs/vfs.c,
vfs_ScanArchive), so resources/TEXTURES.bin becomes original/resources/textures/.
Native files are copied byte for byte; decoded companions sit next to them:

  gfx/<NAME>.GFX          -> gfx/<NAME>/<shapebank>/<shapebank>_<i>.png + shapebanks.json
  sfx/**/<x>.sbf          -> sfx/**/<x>/<soundbank>_<i>.wav|.mp3 (stored codec, not re-encoded)
  resources/**/*.bgf      -> sibling .glb (static mesh, PNG textures embedded; bgf_gltf.py)
  resources/groups/*.ogr  -> sibling .json
  resources/scenes/*.ed3  -> sibling .json
  Data/A_Geb.dat, A_Obj.dat -> sibling .json

Per-file decode failures go to reports/extract-failures.tsv; the native file stays in place.
"""

import json
import shutil
import sys
import zipfile
from collections.abc import Callable
from functools import partial
from pathlib import Path

from europa_1400_tools.const import SoundType, TargetFormat
from europa_1400_tools.construct.bgf import Bgf
from europa_1400_tools.construct.gfx import Gfx, ShapebankDefinition
from europa_1400_tools.construct.sbf import Sbf
from europa_1400_tools.converter.ageb_converter import AGebConverter
from europa_1400_tools.converter.aobj_converter import AObjConverter
from europa_1400_tools.converter.base_converter import BaseConverter
from europa_1400_tools.converter.ed3_converter import Ed3Converter
from europa_1400_tools.converter.gfx_converter import GfxConverter
from europa_1400_tools.converter.ogr_converter import OgrConverter
from europa_1400_tools.models import CommonOptions

from bgf_gltf import build_glb, png_data_uri, resolve_texture, slots

# Install subtrees holding game assets. Executables, DLLs, codecs, logs, the
# uninstaller, GOG launcher files and user saves are not assets.
ASSET_DIRS = ("Data", "gfx", "Movie", "msx", "sfx", "resources")
ROOT_ASSET_SUFFIXES = (".ini", ".def")
NON_ASSET_ROOT_FILES = ("game.ini",)  # per-install user settings
USER_DATA_DIRS = ("resources/gamedata/Saves", "resources/gamedata/Screenshots")

Failures = list[tuple[Path, str]]


def project_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    raise SystemExit("pyproject.toml not found above scripts/")


def find_ci(directory: Path, name: str) -> Path:
    """Case-insensitive child lookup: installs differ in case (TEXTURES.bin vs textures.bin)."""
    matches = [p for p in directory.iterdir() if p.name.lower() == name.lower()]
    if len(matches) != 1:
        raise SystemExit(f"expected one {name} in {directory}, found {len(matches)}")
    return matches[0]


def copy_loose(game: Path, out: Path) -> None:
    for child in game.iterdir():
        if child.is_file():
            if child.suffix.lower() in ROOT_ASSET_SUFFIXES and child.name.lower() not in NON_ASSET_ROOT_FILES:
                shutil.copy2(child, out / child.name)
            continue
        if child.name.lower() not in {d.lower() for d in ASSET_DIRS}:
            continue
        for src in child.rglob("*"):
            rel = src.relative_to(game)
            if not src.is_file() or src.suffix.lower() == ".bin" and rel.parent.name.lower() == "resources":
                continue
            if any(rel.as_posix().lower().startswith(u.lower() + "/") for u in USER_DATA_DIRS):
                continue
            dst = out / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)


def expand_archives(game: Path, out: Path) -> None:
    resources = find_ci(game, "resources")
    for archive in sorted(resources.glob("*.[bB][iI][nN]")):
        dst = out / "resources" / archive.stem.lower()
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(dst)  # extractall drops absolute and ".." components
        print(f"  {archive.name} -> {dst.relative_to(out)} ({len(zf.namelist())} entries)")


def guarded(failures: Failures, path: Path, action: Callable[[], object]) -> None:
    try:
        action()
    except Exception as exc:  # noqa: BLE001 - upstream parsers raise assorted types on unknown variants
        failures.append((path, f"{type(exc).__name__}: {exc}".replace("\n", " ")[:300]))


def safe_name(name: str) -> str:
    return name.replace("/", "_").replace("\\", "_")


def write_shapebank(converter: GfxConverter, definition: ShapebankDefinition, out_dir: Path) -> None:
    bank_dir = out_dir / safe_name(definition.name)
    bank_dir.mkdir(parents=True, exist_ok=True)
    for name, image in converter.convert_shapebank(definition).items():
        image.save(bank_dir / f"{safe_name(name)}.png")


def decode_gfx(gfx_path: Path, failures: Failures) -> None:
    gfx = Gfx.from_file(gfx_path)
    out_dir = gfx_path.with_suffix("")
    converter = GfxConverter.__new__(GfxConverter)  # convert_shapebank reads no options
    index = []
    for definition in gfx.shapebank_definitions:
        index.append(
            {
                "name": definition.name,
                "address": definition.address,
                "size": definition.size,
                "width": definition.width,
                "height": definition.height,
                "is_font": definition.is_font,
                "graphics": len(definition.shapebank.graphics) if definition.shapebank else 0,
            }
        )
        if not definition.shapebank:
            continue  # alias entry without its own pixel data; listed in shapebanks.json

        guarded(failures, gfx_path / definition.name, partial(write_shapebank, converter, definition, out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "shapebanks.json").write_text(json.dumps(index, indent=1))


def decode_sbf(sbf_path: Path) -> None:
    sbf = Sbf.from_file(sbf_path)
    out_dir = sbf_path.with_suffix("")
    for bank in sbf.soundbanks:
        name = safe_name(bank.soundbank_definition.name)
        for i, (definition, data) in enumerate(zip(bank.sound_definitions, bank.sounds, strict=True)):
            if definition.sound_type == SoundType.WAV and data[:4] == b"RIFF":
                ext = ".wav"
            elif definition.sound_type == SoundType.MP3:
                ext = ".mp3"
            else:
                raise ValueError(f"{name}[{i}]: type {definition.sound_type_int}, header {data[:4]!r}")
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / f"{name}_{i}{ext}").write_bytes(data)


def texture_files(out: Path) -> dict[str, Path]:
    """Lowercase stem -> texture file; the one duplicate stem (h_AO_wood_Aa) is byte-identical."""
    index: dict[str, Path] = {}
    for p in sorted((out / "resources/textures").rglob("*")):
        if p.is_file():
            index.setdefault(p.stem.lower(), p)
    return index


def convert_model(bgf_path: Path, textures: dict[str, Path]) -> None:
    bgf = Bgf.from_file(bgf_path)
    uris = {}
    for slot in slots(bgf):
        tex = resolve_texture(slot.name, textures)
        if tex is not None:
            uris[slot.name] = png_data_uri(tex, slot.color_key)
    build_glb(bgf, uris).save_binary(str(bgf_path.with_suffix(".glb")))


def convert_table(converter: BaseConverter, src: Path, tmp: Path) -> None:
    """These converters write a fixed file name into a directory; move it next to the source."""
    for out in converter.convert_file(src, tmp, tmp, TargetFormat.JSON):
        out.replace(src.with_suffix(".json"))


def convert_siblings(converter: BaseConverter, files: list[Path], target: TargetFormat, failures: Failures) -> None:
    for path in files:
        guarded(failures, path, partial(converter.convert_file, path, path.parent, path.parent, target))


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    game = Path(sys.argv[1]).resolve()
    root = project_root()
    out = root / "original"
    work = root / ".scratch" / "extract-work"
    if out.exists():
        raise SystemExit(f"{out} exists; remove it to re-extract")
    out.mkdir()
    failures: Failures = []

    print("copying loose assets")
    copy_loose(game, out)
    print("expanding resource archives")
    expand_archives(game, out)

    print("decoding gfx")
    for gfx_path in sorted((out / "gfx").glob("*.[gG][fF][xX]")):
        guarded(failures, gfx_path, partial(decode_gfx, gfx_path, failures))

    print("decoding sound banks")
    for sbf_path in sorted((out / "sfx").rglob("*.[sS][bB][fF]")):
        guarded(failures, sbf_path, partial(decode_sbf, sbf_path))

    print("converting models to glb")
    textures = texture_files(out)
    for bgf_path in sorted((out / "resources").rglob("*.[bB][gG][fF]")):
        guarded(failures, bgf_path, partial(convert_model, bgf_path, textures))

    # The JSON converters below take CommonOptions but read none of its paths.
    options = CommonOptions(game_path=game, output_path=work, use_cache=True, verbose=False)
    print("converting groups and scenes to json")
    convert_siblings(
        OgrConverter(options), sorted((out / "resources/groups").rglob("*.[oO][gG][rR]")), TargetFormat.JSON, failures
    )
    convert_siblings(
        Ed3Converter(options), sorted((out / "resources/scenes").rglob("*.[eE][dD]3")), TargetFormat.JSON, failures
    )

    print("converting building and object tables to json")
    data = find_ci(out, "Data")
    for name, converter_cls in (("A_Geb.dat", AGebConverter), ("A_Obj.dat", AObjConverter)):
        src = find_ci(data, name)
        guarded(failures, src, partial(convert_table, converter_cls(options), src, work / src.stem))

    reports = root / "reports"
    reports.mkdir(exist_ok=True)
    with (reports / "extract-failures.tsv").open("w") as fh:
        fh.write("path\terror\n")
        for path, err in failures:
            fh.write(f"{path.relative_to(out) if path.is_relative_to(out) else path}\t{err}\n")
    print(f"done: {len(failures)} decode failures listed in reports/extract-failures.tsv")


if __name__ == "__main__":
    main()
