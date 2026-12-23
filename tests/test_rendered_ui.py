from pathlib import Path

import masters
import pytest
from PIL import Image
from rendered_ui import GFX, fit

from browser_index import outputs


def test_sprite_position_and_master(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(masters, "EDGE", 512)
    bank = "_STADTWAPPEN_PARIS"
    src = tmp_path / bank / f"{bank}_0.png"
    src.parent.mkdir()
    cell = Image.new("RGBA", (32, 32))
    cell.paste("white", (4, 3, 30, 32))
    cell.save(src)
    frame = tmp_path / "frame.png"
    art = Image.new("RGBA", (92, 92))
    art.paste("red", (25, 9, 75, 82))
    art.save(frame)
    fit(src, frame, tmp_path)
    rel = GFX / bank / src.name
    for folder, scale in [("hd", 4), ("hd/ultra", 8), ("hd/ultra/masters", 16)]:
        with Image.open(tmp_path / folder / rel) as image:
            assert image.size == (32 * scale, 32 * scale)
            assert image.getchannel("A").point(lambda x: 255 if x >= 128 else 0).getbbox() == tuple(
                v * scale for v in (4, 3, 30, 32)
            )
    with pytest.raises(FileExistsError):
        fit(src, frame, tmp_path)
    art.paste("red", (0, 0, 2, 2))
    art.save(frame)
    with pytest.raises(ValueError, match="clipped"):
        fit(src, frame, tmp_path)


@pytest.mark.parametrize(
    ("bank", "scene"),
    [
        ("_HAMMER", "_HAMMER"),
        ("_SPITZHACKE", "_SPITZHACKE"),
        ("_LUPE", "_LUPE"),
        ("_FRAGEZEICHEN", "_FRAGEZEICHEN"),
        ("_SIEGEL", "_SIEGEL_1"),
        ("_PANEL_KARTE_SYMBOLS", "_PANEL_KARTE_SYMBOLS_8"),
        ("_SPIELERINFOS", "_SPIELERINFOS_3"),
        ("_BANNERWAPPEN", "_BANNERWAPPEN_2"),
        ("_STADTWAPPEN_PARIS", "_STADTWAPPEN_PARIS_0"),
    ],
)
def test_sprite_scenes(tmp_path: Path, bank: str, scene: str) -> None:
    expected = Path("hd/ultra") / GFX / bank / (scene + ".blend")
    (tmp_path / expected).parent.mkdir(parents=True)
    (tmp_path / expected).touch()
    for i in [0, 7, 23] if scene == bank else [int(scene[-1])]:
        rel = str(GFX / bank / f"{bank}_{i}.png")
        assert outputs(tmp_path, rel, "sprite") == {"Blender": str(expected)}


@pytest.mark.parametrize("bank", ["_PANEL_MINUTEN", "_PANEL_STUNDEN", "_PANEL_KOMPASS"])
def test_dial_pivots_share_one_scene(bank: str) -> None:
    for i in range(48):
        assert masters.sprite_scene(GFX / bank / f"{bank}_{i}.png") == GFX / bank / f"{bank}.blend"


def test_panel_preserves_repeating_edges(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from cast_ui import stage

    monkeypatch.setattr(masters, "EDGE", 64)
    rel = GFX / "_SLIDER_INPUT/_SLIDER_INPUT_2.png"
    for root, n in [("hd", 16), ("hd/ultra", 32), ("hd/ultra/masters", 64)]:
        old = tmp_path / root / rel
        old.parent.mkdir(parents=True)
        Image.new("RGB", (n, n // 2), "blue").save(old)
    frame = tmp_path / "raw" / rel
    frame.parent.mkdir(parents=True)
    Image.new("RGBA", (64, 32), "red").save(frame)
    stage(frame, tmp_path, tmp_path / "new")
    for root in ("hd", "hd/ultra", "hd/ultra/masters"):
        with Image.open(tmp_path / "new" / root / rel) as result:
            assert result.getpixel((0, 2)) == result.getpixel((result.width - 1, 2)) == (0, 0, 255, 255)
            assert result.getpixel((result.width // 2, result.height // 2)) == (255, 0, 0, 255)
    with pytest.raises(FileExistsError):
        stage(frame, tmp_path, tmp_path / "new")


def test_rendered_cell_wins_over_old_drawing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import detail

    monkeypatch.setattr(detail, "project_root", lambda: tmp_path)
    rel = GFX / "_SYSTEM_ICONS/_SYSTEM_ICONS_0.png"
    for folder, size in (("hd", 64), ("hd/ultra/masters", 256)):
        path = tmp_path / folder / rel
        path.parent.mkdir(parents=True)
        Image.new("RGBA", (size, size), "green").save(path)
    dest = tmp_path / "hd/ultra" / rel
    dest.parent.mkdir(parents=True)
    dest.with_suffix(".blend").touch()
    detail.finish(str(rel))
    with Image.open(dest) as result:
        assert result.size == (128, 128)
        assert result.getpixel((64, 64)) == (0, 128, 0, 255)
    assert not dest.with_suffix(".svg").exists()


def test_reject_preview_dice(tmp_path: Path) -> None:
    from cast_ui import stage

    frame = tmp_path / "_WUERFELSEITE/_WUERFELSEITE_0.png"
    frame.parent.mkdir()
    Image.new("RGBA", (512, 512), "white").save(frame)
    with pytest.raises(ValueError, match="8K"):
        stage(frame, tmp_path, tmp_path / "new")
    assert not (tmp_path / "new").exists()


def test_partial_rating_uses_left_side_of_full_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(masters, "EDGE", 128)
    bank = tmp_path / "original/_MISC"
    bank.mkdir(parents=True)
    src = bank / "_MISC_3.png"
    Image.new("RGBA", (8, 16), "white").save(src)
    Image.new("RGBA", (16, 16), "white").save(bank / "_MISC_2.png")
    assert masters.sprite_scene(src) == bank / "_MISC_2.blend"
    assert masters.sprite_scene(bank / "_MISC_1.png") == bank / "_MISC_1.blend"
    art = Image.new("RGBA", (132, 132))
    art.paste("gold", (2, 2, 66, 130))
    art.paste("red", (66, 2, 130, 130))
    frame = tmp_path / "_MISC_2.png"
    art.save(frame)
    fit(src, frame, tmp_path)
    with Image.open(tmp_path / "hd/ultra" / GFX / "_MISC" / src.name) as im:
        assert im.size == (64, 128)
        assert im.getpixel((63, 64)) == (255, 215, 0, 255)


def test_panel_preserves_slot_opening(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from cast_ui import stage

    monkeypatch.setattr(masters, "EDGE", 64)
    rel = GFX / "_PERGA_AUFTRAG/_PERGA_AUFTRAG_1.png"
    for folder, size in (("hd", 16), ("hd/ultra", 32), ("hd/ultra/masters", 64)):
        reference = tmp_path / folder / rel
        reference.parent.mkdir(parents=True)
        cell = Image.new("RGBA", (size, size), "black")
        cell.paste((0, 0, 0, 0), (2, 2, size - 2, size - 2))
        cell.save(reference)
    frame = tmp_path / "raw" / rel
    frame.parent.mkdir(parents=True)
    Image.new("RGBA", (64, 64), "red").save(frame)
    stage(frame, tmp_path, tmp_path / "new")
    for folder in ("hd", "hd/ultra", "hd/ultra/masters"):
        with Image.open(tmp_path / "new" / folder / rel) as im, Image.open(tmp_path / folder / rel) as ref:
            assert im.getchannel("A").tobytes() == ref.getchannel("A").tobytes()
            assert im.getpixel((0, 0)) == (255, 0, 0, 255)
