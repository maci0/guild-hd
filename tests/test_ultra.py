from pathlib import Path
from urllib.parse import unquote

import numpy as np
import pytest
from controls import draw
from detail import enlarge, surface
from PIL import Image
from pygltflib import GLTF2, Buffer, Material, PbrMetallicRoughness
from surfaces import build
from ultra import reviewed

from models import link


def test_colour_key_and_surface() -> None:
    px = np.zeros((16, 16, 4), np.uint8)
    px[:, :, :3] = 125
    px[4:12, :, 3] = 255
    colour = enlarge(Image.fromarray(px), True)
    assert colour.size == (32, 32)
    assert set(np.unique(np.asarray(colour)[..., 3])) == {0, 255}
    path = Path("Holz/beam.png")
    result = np.asarray(surface(colour, path))
    assert result[..., 0].std() > 0
    assert np.array_equal(result, np.asarray(surface(colour, path)))
    assert np.array_equal(result[..., 3], np.asarray(colour)[..., 3])


def test_shared_material(tmp_path: Path) -> None:
    rel = Path("textures/some décor.bmp")
    png = tmp_path / rel.with_suffix(".png")
    png.parent.mkdir()
    image = Image.new("RGBA", (16, 16), (100, 100, 100, 255))
    image.putpixel((4, 4), (200, 200, 200, 0))
    image.save(png)
    build(png, tmp_path / "maps" / rel.with_suffix(".png"))
    src, dst = tmp_path / "geo.glb", tmp_path / "models/out.glb"
    gltf = GLTF2(materials=[Material(name="tile", pbrMetallicRoughness=PbrMetallicRoughness())], buffers=[Buffer()])
    gltf.set_binary_blob(b"")
    gltf.save_binary(str(src))
    link(src, dst, {}, {"tile": rel}, tmp_path, [], shared=True)
    model = GLTF2().load(str(dst))
    mat = model.materials[0]
    assert mat.occlusionTexture.index == mat.pbrMetallicRoughness.metallicRoughnessTexture.index
    assert mat.normalTexture is not None
    paths = [dst.parent / unquote(im.uri) for im in model.images]
    assert all(p.is_file() for p in paths)
    assert Image.open(paths[0]).getpixel((4, 4)) == (0, 0, 0)
    assert Image.open(paths[2]).getpixel((0, 0))[2] == 0


def test_button_rails_join(tmp_path: Path) -> None:
    bank = tmp_path / "_BUTTON_RED"
    parts = []
    for i, width in enumerate((96, 96, 800)):
        path = bank / f"_BUTTON_RED_{i}.png"
        draw(path, (width, 264))
        parts.append(np.asarray(Image.open(path)))
    assert np.array_equal(parts[0][:, -1], parts[2][:, 0])
    assert np.array_equal(parts[2][:, -1], parts[1][:, 0])


def test_reviewed_uses_latest_verdict(tmp_path: Path) -> None:
    reports = tmp_path / "reports"
    reports.mkdir()
    (reports / "props3d.tsv").write_text("id\tpath\tstatus\n1\ta.bgf\tok\n1\ta.bgf\trejected\n2\tb.bgf\treview-ok\n")
    (reports / "refine3d.tsv").write_text("id\tpath\tstatus\n3\tc.glb\tinstalled\n")
    assert reviewed(tmp_path) == {Path("b.glb"), Path("c.glb")}


def test_rotating_dials_stay_inside_tight_cells(tmp_path: Path) -> None:
    for bank, index, size in [
        ("_PANEL_KOMPASS", 2, (160, 240)),
        ("_PANEL_MINUTEN", 36, (192, 208)),
        ("_PANEL_STUNDEN", 0, (200, 192)),
    ]:
        png = tmp_path / bank / f"{bank}_{index}.png"
        draw(png, size)
        with Image.open(png) as im:
            bounds = im.getbbox()
            assert bounds
            x, y, r, b = bounds
            assert 0 < x < r < im.width and 0 < y < b < im.height


def test_menu_border_leaves_centre_clear(tmp_path: Path) -> None:
    png = tmp_path / "_MAIN_MENU_RAHMEN" / "_MAIN_MENU_RAHMEN_0.png"
    draw(png, (480, 560))
    with Image.open(png) as im:
        assert im.getpixel((12, 120))[3] > 0
        assert im.crop((40, 40, 440, 520)).getbbox() is None


def test_slider_fills_tile_and_keep_player_colours(tmp_path: Path) -> None:
    from gauges import PLAYERS

    samples = set()
    for name in PLAYERS:
        bank = f"_SLIDER_PLAYER_{name}"
        png = tmp_path / bank / f"{bank}_2.png"
        draw(png, (800, 168))
        with Image.open(png) as im:
            px = np.asarray(im)
            assert np.array_equal(px[:, 0], px[:, -1])
            samples.add(im.getpixel((123, 80)))
    assert len(samples) == 8


def test_slider_gap_and_border_offsets(tmp_path: Path) -> None:
    for bank, i, size, box in [
        ("_WIN_BORDER", 4, (64, 64), (0, 48, 64, 64)),
        ("_WIN_BORDER_PERGA", 13, (64, 64), (48, 0, 64, 64)),
        ("_SLIDER_INPUT", 2, (88, 800), (40, 0, 88, 800)),
        ("_SLIDER_WAAGERECHT_BLACK_SMALL", 1, (424, 72), (0, 0, 424, 72)),
    ]:
        png = tmp_path / bank / f"{bank}_{i}.png"
        draw(png, size)
        with Image.open(png) as im:
            assert im.getbbox() == box
            if bank.endswith("SMALL"):
                assert im.getpixel((200, 36))[3] == 0


def test_dice_retain_top_values_and_unknown_face(tmp_path: Path) -> None:
    for i in range(7):
        png = tmp_path / "_WUERFELSEITE" / f"_WUERFELSEITE_{i}.png"
        draw(png, (400, 400))
        # Sample the pip centres in the top face's local coordinates.
        with Image.open(png) as im:

            def dark(x: int, y: int) -> bool:
                pos = (round(4 * (5.8 + 0.592 * x + 0.272 * y)), round(4 * (20.5 - 0.198 * x + 0.485 * y)))
                return im.getpixel(pos)[0] < 100

            if i == 6:
                assert dark(50, 80) and not dark(26, 26)
            else:
                assert sum(dark(x, y) for x in (26, 50, 74) for y in (26, 50, 74)) == i + 1


def test_deck_ranks_and_back(tmp_path: Path) -> None:
    faces = set()
    for i in range(25):
        png = tmp_path / "_POKERKARTEN" / f"_POKERKARTEN_{i}.png"
        draw(png, (128, 192))
        svg = png.with_suffix(".svg").read_text()
        # Four corner marks on each face, none on the common back.
        assert svg.count('xlink:href="#pip"') == (13, 14, 5, 5, 5, 5, 0)[i // 4]
        with Image.open(png) as im:
            assert im.convert("RGBA").getchannel("A").getextrema() == (255, 255)
            faces.add(im.tobytes())
    assert len(faces) == 25


def test_moving_icons_follow_source_crop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("controls.project_root", lambda: tmp_path)
    for bank, frame in [("_LUPE", 1), ("_FRAGEZEICHEN", 7), ("_FRAGEZEICHEN", 19)]:
        rel = Path(bank) / f"{bank}_{frame}.png"
        src = tmp_path / "original/gfx/GILDE_ADD_ON_ENGLISH" / rel
        src.parent.mkdir(parents=True, exist_ok=True)
        image = Image.new("RGBA", (24, 24))
        image.paste("white", (4, 3, 10, 19))
        image.save(src)
        png = tmp_path / rel
        draw(png, (192, 192))
        with Image.open(png) as im:
            assert im.getbbox() == (32, 24, 80, 152)
            if bank == "_FRAGEZEICHEN":
                assert im.getpixel((56, 71))[3] == 255


def test_wood_frame_joins_and_parchment_repeat(tmp_path: Path) -> None:
    def trim(i: int, w: int, h: int) -> np.ndarray:
        png = tmp_path / "_FORM_RAHMEN" / f"_FORM_RAHMEN_{i}.png"
        draw(png, (8 * w, 8 * h))
        with Image.open(png) as im:
            return np.asarray(im.convert("RGBA"), dtype=int)

    rail = trim(5, 448, 29)[8:, 0]
    post = trim(4, 17, 324)[0]
    for i in range(4):
        corner = trim(i, 87 - 2 * (i % 2), 53 - 2 * (i // 2))
        x, y = 8 * (60 if i % 2 else 8), 8 * (7 if i < 2 else 18)
        horizontal = corner[y : y + 224, 0 if i % 2 else -1]
        vertical = corner[-1 if i < 2 else 0, x : x + 136]
        assert np.abs(horizontal - rail).mean() < 1
        assert np.abs(vertical - post).mean() < 1
    png = tmp_path / "_PERGAMENT_TILE" / "_PERGAMENT_TILE_0.png"
    draw(png, (800, 252))
    with Image.open(png) as im:
        assert np.array_equal(np.asarray(im)[0], np.asarray(im)[-1])


def test_window_button_press_keeps_arrow_direction(tmp_path: Path) -> None:
    for i in range(2, 6):
        png = tmp_path / "_WIN_ICONS" / f"_WIN_ICONS_{i}.png"
        draw(png, (80, 80))
        with Image.open(png) as im:
            arrow = np.asarray(im)[13:67, 13:67, 0] > 195
            assert (arrow[:27].sum() > arrow[27:].sum()) == (i < 4)


def test_manuscript_frames(tmp_path: Path) -> None:
    left = []
    for i in range(14):
        png = tmp_path / "_BUCH_OEFFNEN" / f"_BUCH_OEFFNEN_{i}.png"
        draw(png, (216, 190))
        with Image.open(png) as im:
            left.append(np.flatnonzero(np.asarray(im)[40, :, 3])[0])
    assert left == sorted(left, reverse=True)
    assert left[0] - left[-1] > 100
