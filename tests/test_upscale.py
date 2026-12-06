import numpy as np
import numpy.typing as npt
import pytest
from PIL import Image

from upscale import check_upscale


def textured() -> npt.NDArray[np.uint8]:
    y, x = np.mgrid[0:32, 0:32]
    return np.dstack([x * 8, y * 8, (x ^ y) * 8]).astype(np.uint8)


def x4(rgb: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
    return np.asarray(Image.fromarray(rgb).resize((rgb.shape[1] * 4, rgb.shape[0] * 4), Image.Resampling.LANCZOS))


def test_good_upscale_passes() -> None:
    check_upscale(textured(), x4(textured()), "t")


def test_black_output_from_lost_device_raises() -> None:
    with pytest.raises(RuntimeError, match="does not match"):
        check_upscale(textured(), np.zeros((128, 128, 3), np.uint8), "t")


def test_flat_input_compares_means() -> None:
    grey = np.full((32, 32, 3), 120, np.uint8)
    check_upscale(grey, x4(grey), "t")
    with pytest.raises(RuntimeError):
        check_upscale(grey, np.zeros((128, 128, 3), np.uint8), "t")


def test_low_contrast_upscale_that_drops_fine_grid_passes() -> None:
    # r0054 (parchment panel, luminance std 4.6): x4plus removes the repaint's fine grid, so the
    # shrink-back correlation is 0.944 though mean and contrast match.
    y, x = np.mgrid[0:64, 0:64]
    smooth = 195 + 4 * np.sin(x / 9.0) * np.cos(y / 11.0)
    grid = 3 * ((x + y) % 2)
    src = np.repeat((smooth + grid).clip(0, 255).astype(np.uint8)[..., None], 3, axis=2)
    out = x4(np.repeat(smooth.astype(np.uint8)[..., None], 3, axis=2))
    check_upscale(src, out, "t")
