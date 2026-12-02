import struct

import pytest

from catalog import Asset, decide_audio, decide_image, decide_model, mp3_metrics, mpeg1_metrics, riff_metrics


def asset(path: str, kind: str = "sprite") -> Asset:
    return Asset(path, kind, "g", ".png", 0)


def wav(fmt: int, channels: int, rate: int, bits: int, data_len: int) -> bytes:
    byte_rate = rate * channels * max(bits, 8) // 8
    fmt_chunk = struct.pack("<HHIIHH", fmt, channels, rate, byte_rate, channels, bits)
    return (
        b"RIFF"
        + struct.pack("<I", 0)
        + b"WAVE"
        + b"fmt "
        + struct.pack("<I", 16)
        + fmt_chunk
        + (b"data" + struct.pack("<I", data_len) + b"\0" * data_len)
    )


def test_riff_ima_adpcm() -> None:
    a = asset("sfx/sprache_english/x/a_0.wav", "sound")
    riff_metrics(a, wav(17, 1, 22050, 4, 22050))
    assert (a.codec, a.sample_rate, a.channels, a.bits, a.duration_s) == ("ima_adpcm", 22050, 1, 4, 1.0)
    decide_audio(a)
    assert a.action == "ai_regen" and "speech" in a.tool


def test_riff_full_band_pcm_is_kept() -> None:
    a = asset("sfx/Natur/x/a_0.wav", "sound")
    riff_metrics(a, wav(1, 2, 44100, 16, 1000))
    decide_audio(a)
    assert a.action == "keep_hd"


@pytest.mark.parametrize("data", [b"", b"RIFX0000WAVE", b"RIFF\0\0\0\0AVI "])
def test_riff_rejects_non_wave(data: bytes) -> None:
    with pytest.raises(ValueError):
        riff_metrics(asset("x.wav", "sound"), data)


def test_mp3_header_after_id3() -> None:
    frame = bytes([0xFF, 0xFB, 0x90, 0x04]) + b"\0" * 412  # MPEG-1 layer III, 128 kbps, 44.1 kHz, stereo
    id3 = b"ID3\x03\x00\x00" + bytes([0, 0, 0, 10]) + b"\0" * 10
    a = asset("msx/CD1/x.mp3", "music")
    mp3_metrics(a, id3 + frame)
    assert (a.codec, a.sample_rate, a.channels, a.extra["kbps"]) == ("mp3", 44100, 2, 128)


@pytest.mark.parametrize("data", [b"", b"\0" * 64, bytes([0xFF, 0xFB, 0xF0, 0x04])])  # no frame; bitrate 15
def test_mp3_rejects_garbage(data: bytes) -> None:
    with pytest.raises(ValueError):
        mp3_metrics(asset("x.mp3", "music"), data)


def test_mpeg1_sequence_header() -> None:
    a = asset("Movie/intro.mpg", "video")
    mpeg1_metrics(a, b"\0" * 7 + b"\x00\x00\x01\xb3" + bytes([0x28, 0x01, 0xE0, 0x14]))  # 640x480
    assert (a.width, a.height, a.action) == (640, 480, "ai_regen")
    with pytest.raises(ValueError):
        mpeg1_metrics(asset("x.mpg", "video"), b"\0" * 32)


def test_font_and_svg_rules() -> None:
    f = asset("gfx/G/_FONT+2/_FONT+2_65.png")
    f.width = f.height = 12
    decide_image(f, {"_FONT"})
    assert f.action == "font"
    flat = asset("gfx/G/_BAR/_BAR_0.png")
    flat.width, flat.height, flat.colors90, flat.flat_frac = 100, 21, 6, 0.75
    decide_image(flat, set())
    assert flat.action == "svg"
    painted = asset("gfx/G/_PORTRAIT/_PORTRAIT_0.png")
    painted.width, painted.height, painted.colors90, painted.flat_frac = 800, 600, 6, 0.1  # dark but noisy
    decide_image(painted, set())
    assert painted.action == "ai_regen"


def test_texture_classes_in_rule_order() -> None:
    skin = asset("resources/textures/_DYNAMIC/Character/ABT_BODY_KUTTE.BMP", "texture")
    skin.width = skin.height = 16  # character folder wins over the size rule
    decide_image(skin, set())
    assert skin.action == "recreate" and "character" in skin.reason
    tile = asset("resources/textures/Holz/hz_brtt_01a.bmp", "texture")
    tile.width, tile.height, tile.tile_seam, tile.upscale = 128, 128, 1.0, 32
    decide_image(tile, set())
    assert tile.action == "ai_regen" and "PBR" in tile.tool
    keyed = asset("resources/textures/Vegetation/Graeser/g.bmp", "texture")
    keyed.width, keyed.height, keyed.tile_seam, keyed.color_keyed = 128, 128, 1.0, 1
    decide_image(keyed, set())
    assert "foliage" in keyed.tool


def test_model_rules() -> None:
    def model(path: str, tris: int, lo: float, hi: float) -> Asset:
        a = asset(path, "model")
        a.tris, a.extent_min, a.extent_max = tris, lo, hi
        decide_model(a)
        return a

    assert model("resources/objects/_DYNAMIC/Character/x.bgf", 642, 20, 70).action == "recreate"
    assert model("resources/objects/Vegetation/Baum/x.bgf", 28, 50, 75).action == "recreate"
    assert model("resources/objects/x/floor.bgf", 18, 0, 236).action == "keep_hd"  # thin
    assert model("resources/objects/x/house.bgf", 404, 300, 595).action == "keep_hd"  # architecture
    assert model("resources/objects/x/block.bgf", 10, 40, 44).action == "keep_hd"  # box
    assert model("resources/objects/x/coffin.bgf", 64, 12, 67).action == "ai_regen"
    assert model("resources/objects/x/chair.bgf", 476, 29, 51).action == "keep_hd"
