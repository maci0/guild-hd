"""Outline and colour check of a regenerated prop against its input render.

Both images are RGBA renders from blender_render_input.py with the same camera (the check
render is framed by the original model), so their alpha masks are directly comparable:

  precision  share of the regenerated outline within TOLERANCE_PX of the original's; low when
             parts were invented (lantern on a barrel, plank beside a barrel)
  recall     share of the original outline within TOLERANCE_PX of the regenerated one; low when
             the fit collapsed onto part of the object or rotated it, or parts went missing
  colour     share of fully covered COLOUR_CELLS cells whose mean colour moved by more than
             COLOUR_STEP beyond the median shift; high when something was painted on (a wax seal
             on a certificate, a black object in a bowl)

Thresholds come from overlays of 346 installed props (docs/regen.md). Known limit: the check
sees one view, so parts invented on the hidden side pass.
"""

from pathlib import Path

import numpy as np
import numpy.typing as npt
from PIL import Image, ImageFilter

TOLERANCE_PX = 8  # at the 1024 px render size
COLOUR_CELLS = 32
COLOUR_STEP = 70
FULL_CELL = 0.9
MIN_PRECISION = 0.95
MIN_RECALL = 0.75
MAX_COLOUR = 0.04

Mask = npt.NDArray[np.bool_]


def _rgba(path: Path) -> npt.NDArray[np.int16]:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGBA")).astype(np.int16)


def _grow(m: Mask) -> Mask:
    return np.asarray(Image.fromarray(m.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(2 * TOLERANCE_PX + 1))) > 0


def _cells(rgb: npt.NDArray[np.int16], m: Mask) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Mean colour over m per cell, and the cell's coverage."""
    k = (COLOUR_CELLS, COLOUR_CELLS)
    total = np.asarray(Image.fromarray(np.where(m[..., None], rgb, 0).astype(np.uint8)).resize(k, Image.Resampling.BOX))
    cover = np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize(k, Image.Resampling.BOX)) / 255.0
    return total / np.maximum(cover[..., None], 1e-6), cover


def measure(input_png: Path, check_png: Path) -> tuple[float, float, float]:
    """(precision, recall, colour) of check_png against input_png."""
    o, g = _rgba(input_png), _rgba(check_png)
    om, gm = o[..., 3] > 128, g[..., 3] > 128
    precision = float((gm & _grow(om)).sum() / max(gm.sum(), 1))
    recall = float((om & _grow(gm)).sum() / max(om.sum(), 1))
    both = om & gm
    a, cover = _cells(o[..., :3], both)
    b, _ = _cells(g[..., :3], both)
    full = cover > FULL_CELL
    colour = 0.0
    if full.sum() >= 4:
        d = np.abs(a[full] - b[full]).max(axis=1)
        colour = float((d - np.median(d) > COLOUR_STEP).mean())  # a global tone shift is allowed
    return precision, recall, colour


def passes(precision: float, recall: float, colour: float) -> bool:
    return precision >= MIN_PRECISION and recall >= MIN_RECALL and colour <= MAX_COLOUR
