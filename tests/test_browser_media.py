import subprocess
from pathlib import Path

from browser_media import FLAC, MOVIE, STREAM_COPY, VP9_LOSSLESS, convert


def ffmpeg(*args: str | Path) -> str:
    out = subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", *map(str, args)], check=True, capture_output=True, text=True
    )
    return out.stdout.strip()


def decoded_md5(path: Path, stream: str) -> str:
    return ffmpeg("-i", path, "-map", f"0:{stream}:0", "-f", "md5", "-")


def test_movie_copies_decode_to_the_same_frames_and_samples(tmp_path: Path) -> None:
    src = tmp_path / "movie.mpg"
    ffmpeg(
        *("-f", "lavfi", "-i", "testsrc=size=64x48:rate=25:duration=0.4"),
        *("-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100:duration=0.4"),
        *("-c:v", "mpeg1video", "-c:a", "mp2", "-f", "mpeg", src),
    )
    for name, video in (("vp9", VP9_LOSSLESS), ("copy", STREAM_COPY)):
        dest = tmp_path / "copy" / f"{name}.mp4"
        convert(src, dest, MOVIE + video)
        assert decoded_md5(dest, "v") == decoded_md5(src, "v")
        assert decoded_md5(dest, "a") == decoded_md5(src, "a")
        assert not list(dest.parent.glob("*.part.*"))


def test_adpcm_wav_copy_keeps_the_decoded_samples(tmp_path: Path) -> None:
    src = tmp_path / "s.wav"
    ffmpeg("-f", "lavfi", "-i", "sine=frequency=440:sample_rate=22050:duration=0.3", "-c:a", "adpcm_ima_wav", src)
    dest = tmp_path / "s.flac"
    convert(src, dest, FLAC)
    assert decoded_md5(dest, "a") == decoded_md5(src, "a")
