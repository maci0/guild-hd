from pathlib import Path

import pytest
from font_symbols import PRIVATE
from fontTools.pens.boundsPen import BoundsPen
from fontTools.ttLib import TTFont
from PIL import Image, ImageFont

from fonts import HANDS, build, sprites


@pytest.mark.parametrize("bank", range(len(HANDS)))
def test_faces_share_metrics_and_keep_counters(tmp_path: Path, bank: int) -> None:
    base, gold = tmp_path / "base.otf", tmp_path / "gold.otf"
    build(bank, base)
    build(bank, gold, gold=True)
    a, b = TTFont(base), TTFont(gold)
    cmap = a.getBestCmap()
    assert cmap and cmap == b.getBestCmap()
    assert len(cmap) == 390
    assert set(range(160, 384)).issubset(cmap)
    assert all(ord(c) in cmap for c in bytes(range(128, 160)).decode("cp1252", "ignore"))
    assert cmap[ord("@")] != cmap[PRIVATE + 64]
    assert "GPOS" in a and "GPOS" in b
    assert len({a["hmtx"][cmap[ord(c)]][0] for c in "0123456789"}) == 1
    glyphs = a.getGlyphSet()
    for code, name in cmap.items():
        pen = BoundsPen(glyphs)
        glyphs[name].draw(pen)
        assert a["hmtx"][name] == b["hmtx"][name]
        if chr(code).isspace():
            assert pen.bounds is None
            continue
        assert pen.bounds is not None
        assert -270 <= pen.bounds[1] < pen.bounds[3] <= 990
        layers = b["COLR"].ColorLayers[name]
        if code >= PRIVATE:
            assert layers and all(0 <= layer.colorID < len(b["CPAL"].palettes[0]) for layer in layers)
            continue
        assert [layer.colorID for layer in layers] == [0, 1, 2, 3]
        assert layers[0].name == name
    font = ImageFont.truetype(str(base), 20)
    for c in "0OoÖ":
        mask = font.getmask(c)
        assert mask.getpixel((mask.size[0] // 2, mask.size[1] // 2)) == 0


def test_sprites_keep_cells_and_draw_icons(tmp_path: Path) -> None:
    bank = tmp_path / "_FONT"
    bank.mkdir()
    for code in (17, 65, 91):
        Image.new("RGBA", (15, 19), "white").save(bank / f"_FONT_{code}.png")
    font = tmp_path / "font.otf"
    build(0, font, gold=True)
    sprites(bank, tmp_path, 0, font)
    for root, factor in ((tmp_path, 4), (tmp_path / "ultra", 8)):
        folder = root / "gfx/GILDE_ADD_ON_ENGLISH/_FONT"
        assert {p.name for p in folder.iterdir()} == {"_FONT_65.png", "_FONT_91.png", "_FONT_17.png"}
        with Image.open(folder / "_FONT_17.png") as coin:
            assert coin.mode == "RGBA" and coin.getpixel((0, 0))[3] == 0
            assert len(coin.getcolors(maxcolors=10000) or []) > 4
        with Image.open(folder / "_FONT_65.png") as im:
            assert im.size == (15 * factor, 19 * factor)
            assert im.getbbox()


def test_display_stems_and_open_gothic_four() -> None:
    from fonts import alphabet

    # The display D has two uprights. The menu D drops the fine parallel return.
    for bank in range(len(HANDS)):
        outlines = alphabet(bank)
        width = HANDS[bank][2]
        assert outlines["D"].contains((111 * width, 320)) == (bank in (0, 2, 4))
        assert not outlines["4"].contains((154 * width, 490))
        assert outlines["4"].contains((172 * width, 361))
