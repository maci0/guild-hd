import itertools
import math
from pathlib import Path

import numpy as np
import pytest
from fire_motion import FPS, FRAMES, HEARTHS, heat, phase, spark, waves


def test_fire_manifest_and_loop_duration():
    source = Path("scripts/collection.tsv").read_text().splitlines()
    solids = {int(row.split("\t")[2]) for row in source if "\tsolid\t" in row}
    assert set(HEARTHS) <= solids
    assert FRAMES == 2 * FPS
    for number in HEARTHS:
        cycle = [heat(f, number) for f in range(1, FRAMES + 1)]
        assert 0 < min(cycle) < 1 < max(cycle)
        assert cycle[0] == heat(FRAMES + 1, number)
        assert len(set(cycle)) > FRAMES / 2


def test_sparks_disappear_before_wrap():
    for i in range(28):
        cycle = [spark(f, i) for f in range(1, FRAMES + 2)]
        assert cycle[0] == cycle[-1]
        assert max(size for _, size in cycle) == 1
        for ((_, y, _), a), ((_, next_y, _), b) in itertools.pairwise(cycle):
            if next_y < y:
                assert a == b == 0
            assert 0 <= a <= 1


def test_flames_stay_anchored_and_do_not_fold():
    t, a = np.meshgrid(np.linspace(0, 1, 42), np.arange(22) * math.tau / 22, indexing="ij")
    radius = (1.1 - t) * 0.1
    source = np.stack((radius * np.cos(a), t, radius * np.sin(a)), axis=2).reshape(-1, 3)
    for index in range(18):
        keys = list(waves(source, index))
        assert len(keys) == 6
        offsets = np.stack([coords - source for _, _, coords in keys])
        weights = np.array(
            [[(math.sin if q else math.cos)(freq * phase(f)) for freq, q, _ in keys] for f in range(1, FRAMES + 2)]
        )
        points = source + np.einsum("fk,knc->fnc", weights, offsets)
        assert np.all(np.isfinite(points))
        assert np.all(points[:, :22] == source[:22])
        assert np.all(points[0] == points[-1])
        assert np.all(np.diff(points[:, ::22, 1], axis=1) > 0)
        assert np.ptp(points[:, -1, 1]) > 0.1
    with pytest.raises(ValueError):
        list(waves(source * 0, 0))


def test_frame_validation_and_timing():
    from fire_gallery import digest, durations, inspect
    from PIL import Image

    assert len(durations()) == FRAMES
    assert sum(durations()) == 2000
    assert set(durations()) == {41, 42}
    for i in range(1, FRAMES + 1):
        assert abs(sum(durations()[:i]) - 1000 * i / FPS) <= 0.5
    im = Image.new("RGBA", (100, 100), (0, 0, 0, 0))
    with pytest.raises(ValueError, match="Empty"):
        inspect(im, 100)
    im.paste("red", (3, 3, 96, 96))
    assert inspect(im, 100) == 3
    with pytest.raises(ValueError, match="format"):
        inspect(im, 8192)
    expected = digest(im)
    im.putpixel((0, 0), (255, 128, 0, 0))
    assert digest(im) == expected
    im.putpixel((0, 0), (255, 128, 0, 1))
    assert digest(im) != expected
    with pytest.raises(ValueError, match="Clipped"):
        inspect(im, 100)


def test_poster_must_match_rendered_silhouette():
    from fire_gallery import coverage
    from PIL import Image

    poster = Image.new("RGBA", (64, 64))
    poster.paste("gold", (4, 4, 50, 50))
    master = poster.resize((512, 512), Image.Resampling.NEAREST)
    assert coverage(master, poster) == 1
    with pytest.raises(ValueError, match="silhouettes"):
        coverage(master.transpose(Image.Transpose.FLIP_TOP_BOTTOM), poster)
    with pytest.raises(ValueError, match="silhouettes"):
        coverage(Image.new("RGBA", (512, 512)), poster)
