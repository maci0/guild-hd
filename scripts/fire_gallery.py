"""Prepare transparent, lossless fire loops and an offline viewer from Blender frame sequences."""

import argparse
import hashlib
import itertools
import json
import os
import shutil
from pathlib import Path

import numpy as np
from collection_packages import headroom, stage
from fire_motion import FPS, FRAMES, HEARTHS
from PIL import Image


def durations():
    # Distribute the rounding error over a cycle to avoid a cumulative playback drift.
    return [round(1000 * (i + 1) / FPS) - round(1000 * i / FPS) for i in range(FRAMES)]


def digest(image):
    pixels = np.array(image.convert("RGBA"))
    # WebP discards invisible colour behind fully transparent pixels.
    pixels[pixels[:, :, 3] == 0] = 0
    return hashlib.sha256(pixels.tobytes()).digest()


def inspect(im, edge):
    if im.mode != "RGBA" or im.size != (edge, edge):
        raise ValueError(f"Wrong frame format {im.mode} {im.size}")
    alpha = im.getchannel("A")
    bounds = alpha.getbbox()
    if not bounds or alpha.getextrema() != (0, 255):
        raise ValueError("Empty or opaque frame")
    left, top, right, bottom = bounds
    margin = min(left, top, edge - right, edge - bottom)
    if margin < edge * 0.02 or min(right - left, bottom - top) < edge * 0.15:
        raise ValueError(f"Clipped or undersized subject {bounds}")
    return margin


def encode(root, dest, number):
    headroom(dest)
    frames = []
    hashes = []
    samples = []
    margins = []
    for i in range(1, FRAMES + 1):
        with Image.open(root / "frames" / str(number) / f"{i:04}.png") as im:
            margins.append(inspect(im, 1024))
            hashes.append(digest(im))
            frames.append(im.copy())
            samples.append(np.asarray(im.convert("RGBa").resize((128, 128)), dtype=float))
    if len(set(hashes)) != FRAMES:
        raise ValueError("Duplicate rendered frames")
    transitions = [np.abs(after - before).mean() for before, after in itertools.pairwise([*samples, samples[0]])]
    if transitions[-1] > max(transitions[:-1]) * 1.5:
        raise ValueError("Outlying transition at loop boundary")
    movie = dest / f"{number}.webp"
    headroom(dest)
    with movie.open("xb") as fp:
        frames[0].save(
            fp,
            format="WEBP",
            save_all=True,
            append_images=frames[1:],
            lossless=True,
            method=3,
            loop=0,
            duration=durations(),
        )
    with Image.open(movie) as im:
        if im.n_frames != FRAMES or im.info.get("loop") != 0:
            raise ValueError(movie)
        for i, duration in enumerate(durations()):
            im.seek(i)
            if digest(im) != hashes[i] or im.info["duration"] != duration:
                raise ValueError(f"Lossy frame or mistimed loop {number} frame {i + 1}")
    print(
        "LOOP",
        number,
        FRAMES,
        "frames, margin",
        min(margins),
        "px, seam / max step",
        round(transitions[-1] / max(transitions[:-1]), 4),
        flush=True,
    )
    for source in (root / f"{number}.blend", root / "frames" / str(number) / "0001.png"):
        target = dest / (source.name if source.suffix == ".blend" else f"{number}-poster.png")
        os.link(source, target)


def coverage(master, poster):
    # A graphics context can fail after the camera check and still write a plausible PNG.
    alpha = master.getchannel("A").resize(poster.size, Image.Resampling.BOX)
    actual = np.asarray(alpha) > 127
    expected = np.asarray(poster.getchannel("A")) > 127
    overlap = np.count_nonzero(actual & expected) / max(1, np.count_nonzero(actual | expected))
    if overlap < 0.98:
        raise ValueError(f"8K and preview silhouettes disagree ({overlap:.4f})")
    return overlap


def finish(root, dest):
    for number in HEARTHS:
        headroom(dest)
        for name in (f"{number}.blend", f"{number}.webp", f"{number}-poster.png"):
            if not (dest / name).is_file():
                raise FileNotFoundError(name)
        source = root / "stills" / f"{number}.png"
        with Image.open(source) as im:
            im.verify()
        with Image.open(source) as im, Image.open(dest / f"{number}-poster.png") as poster:
            print("STILL", number, "margin", inspect(im, 8192), "overlap", coverage(im, poster), flush=True)
    for number in HEARTHS:
        source = root / "stills" / f"{number}.png"
        os.link(source, dest / source.name)
    shutil.copyfile("hd/ultra/gfx/fonts/_FONT_Gold.otf", dest / "Guild.otf")
    page = Path(__file__).with_name("fire_gallery.html").read_text()
    with (dest / "index.html").open("x") as fp:
        fp.write(page.replace("/* designs */[]", json.dumps(list(HEARTHS.items()))))
    files = {p.name: p for p in dest.iterdir()}
    if len(files) != 4 * len(HEARTHS) + 2:
        raise ValueError("Unexpected package contents")
    stage(dest.with_suffix(".zip"), files)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("numbers", nargs="*", type=int)
    parser.add_argument("--finish", action="store_true")
    args = parser.parse_args()
    headroom(args.dest.parent)
    args.dest.mkdir(exist_ok=True)
    for n in args.numbers:
        if n not in HEARTHS:
            raise ValueError(n)
        encode(args.root, args.dest, n)
    if args.finish:
        finish(args.root, args.dest)
