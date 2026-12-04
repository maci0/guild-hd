import numpy as np
import numpy.typing as npt

from pbr_maps import height_from_colour, normal_from_height


def bump(size: int = 64) -> npt.NDArray[np.float64]:
    y, x = np.mgrid[:size, :size]
    return np.asarray(np.exp(-((x - size / 2) ** 2 + (y - size / 2) ** 2) / 50.0), np.float64)


def test_normals_point_away_from_a_raised_bump() -> None:
    n = normal_from_height(bump()).astype(int) - 128
    c = 32
    assert n[c, c - 6, 0] < 0  # left of the peak tilts left
    assert n[c, c + 6, 0] > 0
    assert n[c - 6, c, 1] > 0  # above the peak (smaller row) tilts up: green = up
    assert n[c + 6, c, 1] < 0
    assert abs(n[c, c, 0]) <= 1 and abs(n[c, c, 1]) <= 1  # flat at the top


def test_height_ignores_a_smooth_lighting_gradient() -> None:
    size = 256
    ramp = np.linspace(40, 220, size)[None, :].repeat(size, axis=0)
    rgb = np.dstack([ramp] * 3).astype(np.uint8)
    h = height_from_colour(rgb)
    assert np.ptp(h[:, 64:192]) < 0.5  # a gradient across the tile is not relief inside it
