import numpy as np
from PIL import Image

from vectorize import fidelity, pixel_runs


def test_pixel_runs_reproduce_source_exactly() -> None:
    rng = np.random.default_rng(1)
    px = rng.integers(0, 256, (9, 13, 4), dtype=np.uint8)
    px[..., 3] = rng.choice([0, 128, 255], (9, 13))  # transparent, translucent and opaque
    px[2, 3:9] = (200, 10, 10, 255)  # a run
    im = Image.fromarray(px, "RGBA")
    mean, wrong = fidelity(pixel_runs(im), im)
    assert wrong == 0
    assert mean < 1.0  # 8-bit fill-opacity rounding only


def test_fidelity_counts_a_dropped_dot() -> None:
    px = np.zeros((10, 10, 4), np.uint8)
    px[..., :] = (0, 0, 255, 255)
    im = Image.fromarray(px.copy(), "RGBA")  # fromarray may share the buffer
    px[5, 5] = (255, 255, 255, 255)  # marker the SVG below does not contain
    _, wrong = fidelity(pixel_runs(im), Image.fromarray(px, "RGBA"))
    assert wrong == 1
