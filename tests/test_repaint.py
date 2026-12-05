from pathlib import Path

import numpy as np
import numpy.typing as npt
from PIL import Image

from repaint import MAX_RECOLOURED, MIN_CORR, gate


def save(tmp: Path, name: str, px: npt.NDArray[np.float64]) -> Path:
    p = tmp / f"{name}.png"
    Image.fromarray(px.astype(np.uint8)).save(p)
    return p


def pattern(size: int, offset: int = 0) -> npt.NDArray[np.float64]:
    y, x = np.mgrid[:size, :size]
    v = 128 + 100 * np.sin((x + offset) / 6.0) * np.cos(y / 9.0)
    return np.asarray(np.dstack([v, v * 0.8, v * 0.6]), np.float64)


def test_upscaled_faithful_repaint_passes(tmp_path: Path) -> None:
    orig = save(tmp_path, "o", pattern(64))
    big = np.asarray(Image.fromarray(pattern(64).astype(np.uint8)).resize((256, 256), Image.Resampling.BICUBIC))
    corr, recoloured = gate(orig, save(tmp_path, "r", big.astype(np.float64) + 3.0))  # 4x, slight brightening
    assert corr >= MIN_CORR and recoloured <= MAX_RECOLOURED


def test_moved_content_fails(tmp_path: Path) -> None:
    orig = save(tmp_path, "o", pattern(64))
    corr, _ = gate(orig, save(tmp_path, "r", pattern(64, offset=19)))  # half a period sideways
    assert corr < MIN_CORR


def test_colour_drift_fails(tmp_path: Path) -> None:
    orig = save(tmp_path, "o", pattern(64))
    tinted = pattern(64)
    tinted[48:, :, 1] += 60  # lowest quarter turns green, like the cream-to-green infill
    _, recoloured = gate(orig, save(tmp_path, "r", tinted))
    assert recoloured > MAX_RECOLOURED
