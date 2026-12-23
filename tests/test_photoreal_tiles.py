import subprocess
import sys
from itertools import pairwise
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/photoreal"))
import tiles


@pytest.mark.parametrize("count", [1, 2, 8, 40, 1200])
def test_order_visits_every_tile_once(count):
    assert sorted(tiles.order(count)) == list(range(count))


def test_neighbouring_frames_land_far_apart():
    order = tiles.order(1200)
    assert min(abs(a - b) for a, b in pairwise(order)) > 400


def test_boxes_cover_the_picture_without_overlap():
    grid = tiles.boxes(7680, 4320, 40, 30)
    assert len(grid) == 1200
    assert grid[0] == (0, 0, 192, 144)
    assert grid[-1] == (7488, 4176, 7680, 4320)
    assert sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in grid) == 7680 * 4320


def test_boxes_reject_uneven_grids():
    with pytest.raises(ValueError, match="does not divide"):
        tiles.boxes(1920, 1080, 7, 5)


def test_crop_projects_a_point_to_the_same_place():
    # A point at sensor position u (frame widths from the axis) appears at (u - shift) / scale in a crop.
    shift, centre, scale = (0.05, -0.02), (0.3, 0.1), 0.25
    x, y = tiles.crop(shift, centre, scale)
    u, v = shift[0] + centre[0], shift[1] + centre[1]
    assert u / scale - x == pytest.approx(0)
    assert v / scale - y == pytest.approx(0)


@pytest.mark.skipif(not Path("/usr/bin/blender").exists(), reason="needs Blender")
def test_every_tile_frames_its_part_of_the_picture():
    script = Path(__file__).with_name("photoreal_camera.py")
    done = subprocess.run(
        ["/usr/bin/blender", "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(script)],
        capture_output=True, text=True, timeout=120, check=False, env={"PATH": "/usr/bin:/bin", "HOME": str(Path.home())},
    )  # fmt: skip
    assert done.returncode == 0, done.stdout[-2000:]
