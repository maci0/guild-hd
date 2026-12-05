from pathlib import Path

from browser_index import outputs


def test_outputs_lists_only_existing_files(tmp_path: Path) -> None:
    tex = tmp_path / "hd/resources/textures/wall.png"
    tex.parent.mkdir(parents=True)
    tex.touch()
    (tex.parent / "wall_chord_normal.png").touch()
    assert outputs(tmp_path, "resources/textures/wall.bmp", "texture") == {
        "HD": "hd/resources/textures/wall.png",
        "CHORD normal": "hd/resources/textures/wall_chord_normal.png",
    }
    assert outputs(tmp_path, "resources/objects/chair.bgf", "model") == {}


def test_model_and_its_glb_share_one_thumbnail(tmp_path: Path) -> None:
    thumb = tmp_path / "reports/browser/thumbs/resources/objects/chair.png"
    thumb.parent.mkdir(parents=True)
    thumb.touch()
    expected = {"thumb": "reports/browser/thumbs/resources/objects/chair.png"}
    assert outputs(tmp_path, "resources/objects/chair.bgf", "model") == expected
    assert outputs(tmp_path, "resources/objects/chair.glb", "data") == expected
