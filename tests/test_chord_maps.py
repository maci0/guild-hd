import io
from pathlib import Path

import numpy as np
from PIL import Image

from models import chord_maps


def test_flips_green_and_packs_roughness_metalness(tmp_path: Path) -> None:
    tex = tmp_path / "wood.png"
    Image.new("RGB", (4, 4)).save(tex)
    Image.new("RGB", (4, 4), (100, 200, 250)).save(tmp_path / "wood_chord_normal.png")
    Image.new("L", (4, 4), 180).save(tmp_path / "wood_chord_roughness.png")
    Image.new("L", (4, 4), 20).save(tmp_path / "wood_chord_metalness.png")
    maps = chord_maps(tex)
    assert maps is not None
    normal = np.asarray(Image.open(io.BytesIO(maps[0])))
    mr = np.asarray(Image.open(io.BytesIO(maps[1])))
    assert tuple(normal[0, 0]) == (100, 55, 250)  # DirectX green 200 -> OpenGL 55
    assert tuple(mr[0, 0]) == (0, 180, 20)  # glTF: G roughness, B metalness


def test_missing_maps_return_none(tmp_path: Path) -> None:
    tex = tmp_path / "stone.png"
    Image.new("RGB", (4, 4)).save(tex)
    Image.new("RGB", (4, 4)).save(tmp_path / "stone_chord_normal.png")  # roughness/metalness absent
    assert chord_maps(tex) is None
