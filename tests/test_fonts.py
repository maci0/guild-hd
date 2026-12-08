from pathlib import Path

import numpy as np
from fontTools.pens.boundsPen import BoundsPen
from fontTools.ttLib import TTFont
from PIL import Image

from fonts import build


def test_rim_is_part_of_the_outline(tmp_path: Path) -> None:
    # 'H' cell 12x12: an 8x8 dark rim (rows/cols 2-9) around a 6x6 gold body, like the _FONT bank
    im = np.zeros((12, 12, 4), np.uint8)
    im[2:10, 2:10] = (40, 30, 10, 255)
    im[3:9, 3:9] = (220, 180, 60, 255)
    im[4, 4] = (90, 70, 20, 255)  # shaded body pixel, in the rim's luminance class
    bank = tmp_path / "_FONT"
    bank.mkdir()
    Image.fromarray(im).save(bank / "_FONT_72.png")
    out = tmp_path / "f.otf"

    assert build(bank, out, "t") == 1

    font = TTFont(out)
    glyphs = font.getGlyphSet()
    pen = BoundsPen(glyphs)
    cmap = font.getBestCmap()
    assert cmap is not None
    glyphs[cmap[ord("H")]].draw(pen)
    assert pen.bounds is not None
    x0, y0, x1, y1 = pen.bounds
    px = 1000 / 12  # UPM / line height in pixels
    assert abs((x1 - x0) - 8 * px) < 0.5 * px  # rim columns 2-9 included, not the 6 px body
    assert abs((y1 - y0) - 8 * px) < 0.5 * px
