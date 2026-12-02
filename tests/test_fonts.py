import numpy as np
import numpy.typing as npt

from fonts import ink_masks, otsu


def glyph(body: int, rim: int | None) -> npt.NDArray[np.uint8]:
    """12x12 RGBA: a 6x6 opaque square of luminance `body`, optionally ringed by `rim`."""
    im = np.zeros((12, 12, 4), np.uint8)
    if rim is not None:
        im[2:10, 2:10] = (rim, rim, rim, 255)
    im[3:9, 3:9] = (body, body, body, 255)
    return im


def test_otsu_splits_two_levels() -> None:
    values = np.array([20] * 50 + [200] * 50, np.uint8)
    assert 20 <= otsu(values) < 200


def test_rim_is_removed_whichever_side_is_light() -> None:
    bright_body = ink_masks([glyph(220, 40)])[0]
    dark_body = ink_masks([glyph(30, 230)])[0]
    expected = np.zeros((12, 12), bool)
    expected[3:9, 3:9] = True
    assert (bright_body == expected).all()
    assert (dark_body == expected).all()


def test_no_rim_keeps_whole_glyph() -> None:
    # small fonts: darker pixels scattered through pale letters, so both classes touch the edge alike
    im = np.zeros((12, 12, 4), np.uint8)
    im[3:9, 3:9] = (200, 200, 120, 255)
    im[3:9:2, 3:9:2] = (90, 90, 60, 255)
    mask = ink_masks([im])[0]
    assert mask.sum() == 36
