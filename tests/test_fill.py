import numpy as np

from upscale import fill_transparent


def test_hole_takes_neighbour_average() -> None:
    rgb = np.zeros((3, 3, 3), np.uint8)
    rgb[:, :] = (100, 50, 0)
    rgb[1, 2] = (200, 150, 100)
    opaque = np.ones((3, 3), bool)
    opaque[1, 1] = False
    out = fill_transparent(rgb, opaque, wrap=False)
    # 4-neighbours of (1,1): three at (100,50,0), one at (200,150,100)
    assert tuple(out[1, 1]) == (125, 75, 25)
    assert (out[opaque] == rgb[opaque]).all()


def test_fill_reaches_far_pixels() -> None:
    rgb = np.zeros((1, 6, 3), np.uint8)
    rgb[0, 0] = (10, 20, 30)
    opaque = np.zeros((1, 6), bool)
    opaque[0, 0] = True
    out = fill_transparent(rgb, opaque, wrap=False)
    assert (out == (10, 20, 30)).all()


def test_no_wrap_ignores_opposite_edge() -> None:
    rgb = np.zeros((1, 3, 3), np.uint8)
    rgb[0, 0], rgb[0, 1] = (10, 10, 10), (90, 90, 90)
    opaque = np.array([[True, True, False]])
    assert tuple(fill_transparent(rgb, opaque, wrap=False)[0, 2]) == (90, 90, 90)
    # wrapped, pixel 2 also sees pixel 0
    assert tuple(fill_transparent(rgb, opaque, wrap=True)[0, 2]) == (50, 50, 50)


def test_all_or_nothing_opaque_unchanged() -> None:
    rgb = np.arange(27, dtype=np.uint8).reshape(3, 3, 3)
    assert fill_transparent(rgb, np.ones((3, 3), bool), wrap=True) is rgb
    assert fill_transparent(rgb, np.zeros((3, 3), bool), wrap=True) is rgb
