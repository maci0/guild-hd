from pathlib import Path

import numpy as np
from PIL import Image

from prop_check import measure, passes


def render(tmp: Path, name: str, boxes: list[tuple[int, int, int, int, tuple[int, int, int]]]) -> Path:
    """1024 px RGBA with opaque boxes (x0, y0, x1, y1, rgb) on transparency."""
    px = np.zeros((1024, 1024, 4), np.uint8)
    for x0, y0, x1, y1, rgb in boxes:
        px[y0:y1, x0:x1] = (*rgb, 255)
    p = tmp / f"{name}.png"
    Image.fromarray(px, "RGBA").save(p)
    return p


WOOD = (120, 80, 40)
BOX = (300, 300, 700, 700, WOOD)


def test_same_object_with_small_offset_and_tone_shift_passes(tmp_path: Path) -> None:
    orig = render(tmp_path, "o", [BOX])
    regen = render(tmp_path, "g", [(304, 303, 704, 703, (140, 95, 50))])
    m = measure(orig, regen)
    assert passes(*m), m


def test_invented_part_fails_precision(tmp_path: Path) -> None:
    orig = render(tmp_path, "o", [BOX])
    regen = render(tmp_path, "g", [BOX, (720, 300, 820, 450, (40, 40, 40))])  # lantern beside it
    precision, recall, _ = measure(orig, regen)
    assert precision < 0.95 and recall > 0.99


def test_collapsed_fit_fails_recall(tmp_path: Path) -> None:
    orig = render(tmp_path, "o", [BOX])
    regen = render(tmp_path, "g", [(450, 450, 550, 550, WOOD)])
    precision, recall, _ = measure(orig, regen)
    assert precision > 0.99 and recall < 0.75


def test_painted_on_patch_fails_colour(tmp_path: Path) -> None:
    orig = render(tmp_path, "o", [BOX])
    regen = render(tmp_path, "g", [BOX, (420, 420, 580, 580, (230, 140, 20))])  # seal inside outline
    precision, recall, colour = measure(orig, regen)
    assert precision > 0.99 and recall > 0.99 and colour > 0.04
