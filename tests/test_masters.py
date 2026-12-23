from pathlib import Path

import masters
import pytest
from PIL import Image


def test_long_edge_preserves_shape_and_larger_sources() -> None:
    assert masters.target((320, 240)) == (8192, 6144)
    assert masters.target((1, 6000)) == (1, 8192)
    assert masters.target((10000, 16000)) == (10000, 16000)
    with pytest.raises(ValueError):
        masters.target((0, 80))


def test_master_preserves_alpha_and_does_not_overwrite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(masters, "ULTRA", tmp_path)
    monkeypatch.setattr(masters, "EDGE", 32)
    src = Path("gfx/button.png")
    (tmp_path / src).parent.mkdir()
    im = Image.new("RGBA", (4, 8), (255, 0, 0, 0))
    im.paste((0, 255, 0, 255), (2, 0, 4, 8))
    im.save(tmp_path / src)
    masters.master(src)
    dest = tmp_path / "masters" / src
    with Image.open(dest) as out:
        assert out.size == (16, 32)
        assert out.getpixel((7, 16))[0] == 0
        assert 0 < out.getpixel((7, 16))[3] < 255
    before = dest.stat().st_mtime_ns
    masters.master(src)
    assert before == dest.stat().st_mtime_ns
