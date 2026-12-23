"""Public gallery scope and asset isolation."""

import csv
import json
from pathlib import Path

import pytest
from fire_motion import HEARTHS
from gallery_assets import FEATURED, STILL, checked, export_still, save
from gallery_site import attach_references, models, paths, render_plan, still, verify
from gallery_status import catalogue_reference, classify, needs_placeholder, table_name
from PIL import Image, PngImagePlugin


def test_catalogue_is_an_explicit_subset_of_procedural_recipes(tmp_path):
    with Path("scripts/collection.tsv").open() as fp:
        known = {row[2]: row[3] for row in csv.reader(fp, delimiter="\t") if row[1] == "solid"}
    render_plan(tmp_path)
    manifest = json.loads((tmp_path / "models.json").read_text())
    assert len(manifest) == len(models()) == 306
    assert FEATURED | set(HEARTHS) <= set(map(int, manifest))
    for key, (recipe, faces) in manifest.items():
        assert known[key] == recipe
        assert recipe != "sculpt" and key not in {"134", "245"}
        assert faces > 0
        if recipe == "desk":
            assert int(key) in (7, 27, 43, 111, 212, 226, 251, 470, 474, 498, 635, 644, 662, 669, 673, 682)


@pytest.mark.parametrize(
    "path",
    [
        "original/candidates/art.png",
        "archive/candidates/../art.png",
        "archive/candidates/art.blend",
        "archive/old/art.png",
    ],
)
def test_check_rejects_unapproved_path(tmp_path, path):
    log = tmp_path / "audit.log"
    log.write_text("CHECKED 10 " + path + "\n")
    with pytest.raises(ValueError):
        checked(log)


def test_failed_geometry_is_excluded(tmp_path):
    log = tmp_path / "audit.log"
    log.write_text("REJECT 663 Geometry mismatch\nCHECKED 117 archive/batch/candidates/bench/gfx/anvil.png\n")
    assert set(checked(log)) == {"117"}
    (tmp_path / "flute.log").write_text("RENDERED 663 workshop 9604\n")
    assert checked(log)["663"].name == "663-front.png"


def test_site_rejects_extra_files_and_symlinks(tmp_path):
    for name in paths([]):
        p = tmp_path / name
        p.parent.mkdir(exist_ok=True, parents=True)
        p.touch()
    extra = tmp_path / "unexpected.blend"
    extra.touch()
    with pytest.raises(ValueError, match="Site paths"):
        verify(tmp_path, [])
    extra.unlink()
    extra.symlink_to(tmp_path / "index.html")
    with pytest.raises(ValueError, match="Unexpected link"):
        verify(tmp_path, [])


def test_export_is_transparent_and_strips_metadata(tmp_path):
    image = Image.new("RGBA", (64, 64))
    image.paste("red", (5, 5, 50, 50))
    image.info["xmp"] = b"private metadata"
    target = tmp_path / "tile.webp"
    assert save(image, target, 32) == (32, 32)
    with Image.open(target) as im:
        assert "xmp" not in im.info
        assert im.getchannel("A").getextrema() == (0, 255)
    with pytest.raises(ValueError):
        save(Image.new("RGBA", (64, 64)), target, 32)


def test_still_is_published_at_full_size_without_metadata(tmp_path):
    source = tmp_path / "still.png"
    note = PngImagePlugin.PngInfo()
    note.add_text("File", "/home/user/scene.blend")
    Image.new("RGB", (3200, 1800), "olive").save(source, pnginfo=note)
    for folder in ("site/art", "records"):
        (tmp_path / folder).mkdir(parents=True)
    export_still(tmp_path, source)
    item = still(tmp_path)
    assert item["full"] == [3200, 1800] and item["sizes"] == {"front": [1600, 900]}
    names = [name for name in paths([item]) if name.startswith("art/")]
    assert sorted(names) == [f"art/{STILL['id']}-{view}.webp" for view in ("front", "full", "thumb")]
    for name in names:
        with Image.open(tmp_path / "site" / name) as im:
            assert im.mode == "RGB" and not im.info.keys() & {"exif", "xmp", "icc_profile", "File"}


def test_gallery_supplement_has_unique_numbers_and_expected_media():
    with Path("gallery/extra.tsv").open() as fp:
        entries = list(csv.reader(fp, delimiter="\t"))
    numbers = {key for key, *_ in entries}
    assert len(entries) == len(numbers) == 875
    assert not numbers.intersection(models())
    assert not numbers.intersection({"2001", "2002", "2003", str(STILL["id"])})
    assert sum(int(vector) for *_, vector in entries) == 491
    assert sum(group == "heraldry" for _, group, *_ in entries) == 26


def test_public_gaps_are_independent_of_local_availability():
    assert needs_placeholder("3D", "ready", False)
    assert needs_placeholder("Audio", "kept", False)
    assert needs_placeholder("2D", "absent", False)
    assert needs_placeholder("Data", "review", False)
    assert not needs_placeholder("2D", "kept", False)
    assert not needs_placeholder("Data", "kept", False)
    assert not needs_placeholder("Font", "ready", True)


def test_report_distinguishes_media_from_data():
    assert classify("sprite", "font", "bank/letter.png") == "glyph"
    assert classify("sprite", "", "bank/OBJ+64_0.png") == "inventory"
    assert classify("texture_missing", "", "texture") == "absent"
    assert classify("sound", "", "bank/Sprache_English/a.wav") == "speech"
    assert classify("sound", "", "bank/effect.wav") == "effects"
    assert classify("data", "", "animation.BAF") == "motion"
    assert classify("data", "", "animation.ogr") == "group"


@pytest.mark.parametrize(
    "path",
    [
        "/home/user/item",
        "file:///tmp/x",
        "https://host/file",
        "original/Data/item",
        "gfx/../art",
        "gfx/x\ny",
        "gfx/a\\b",
    ],
)
def test_references_reject_private_paths_and_urls(path):
    with pytest.raises(ValueError):
        catalogue_reference(path)


def test_catalogue_references_are_names_only():
    assert catalogue_reference("<missing>/resources/textures/abt") == "resources/textures/abt"
    assert catalogue_reference("Movie/intro.mpg") == "Movie/intro.mpg"
    table = [{"name": "Null"}] * 65 + [{"name": "Object", "path": "/private"}]
    assert table_name(Path("gfx/OBJ+64/OBJ+64_1.png"), table, []) == "Object"
    assert table_name(Path("gfx/MAP+64/MAP+64_1.png"), [], table) == "Object"
    assert table_name(Path("gfx/GEB/GEB_0.png"), [], table) == ""
    assert table_name(Path("gfx/OBJ+732/OBJ+732_1.png"), table, []) == ""


def test_illustration_links_use_the_canonical_slot_only():
    art = [{"id": 1, "group": "garden"}]
    report = {
        "reasons": ["Shared gallery design", "Gallery artwork"],
        "items": [[0, "ready", 0, 0, 2], [0, "ready", 1, 0, 1]],
        "references": [["gfx/alias.png", "Alias", 1], ["gfx/item.png", "Object", 1]],
    }
    attach_references(art, report)
    assert art[0]["slot"] == 2 and art[0]["ref"] == "gfx/item.png"
    report["items"][0][3] = 1
    with pytest.raises(ValueError, match="Placeholder"):
        attach_references(art, report)
