"""Restore the intro and outro movies with SeedVR2 (Apache-2.0) on a remote ComfyUI.

Stages:

  split     local: uv run scripts/video.py split
            cuts each original/Movie/*.mpg into SEGMENT_FRAMES-frame FFV1 segments (lossless,
            every frame a keyframe) in .scratch/video/in/<stem>/<index>.mkv. A whole movie's
            frames do not fit in memory, and ComfyUI's decoder cannot seek inside these MPEG-1
            files, so segments are cut here. Push the directory to the GPU host.
  remote    on the GPU host, stdlib python3, from the ComfyUI checkout's parent dir:
            python3 scripts/video.py remote --inputs movies-in --out movies-out
            restores every segment SCALE x with SeedVR2 3B int8 (Comfy-Org
            utility_seedvr2_3b_int8_upscale_video graph, temporal chunking on, colour matched to
            the input in CIELAB) into <out>/<stem>/<index>.mp4 (H.264 CRF CRF, no audio).
            Finished segments are skipped.
  assemble  local: uv run scripts/video.py assemble --host H --remote-out DIR
            pulls the segments; once a movie's are all present and each kept its frame count,
            concatenates them without re-encoding and muxes the original audio stream unchanged
            into hd/Movie/<stem>.mkv.

Segments are restored independently, so a cut between two can show a small jump in grain
or detail every SEGMENT_FRAMES frames.
"""

import argparse
import shutil
import subprocess
import time
from pathlib import Path

from comfy import Comfy

SEGMENT_FRAMES = 250  # 10 s at 25 fps (8.3 s for 4head, which runs at 30 fps)
SCALE = 2.0  # 640x480 -> 1280x960
CRF = 12  # H.264, visually lossless; CRF 0 would be lossless at about 6 GB per movie
TEMPORAL_OVERLAP = 1  # latent frames shared and crossfaded between chunks within a slice
UNET = "seedvr2_3b_int8_convrot.safetensors"
VAE = "seedvr2_ema_vae_fp16.safetensors"
SEED = 959948902156062  # template value


def project_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    raise SystemExit("pyproject.toml not found above scripts/")


def graph(video_name: str, prefix: str) -> dict[str, dict[str, object]]:
    return {
        "load": {"class_type": "LoadVideo", "inputs": {"file": video_name}},
        "parts": {"class_type": "GetVideoComponents", "inputs": {"video": ["load", 0]}},
        "resize": {
            "class_type": "ResizeImageMaskNode",
            "inputs": {
                "input": ["parts", 0],
                "resize_type": "scale by multiplier",
                "resize_type.multiplier": SCALE,
                "scale_method": "lanczos",
            },
        },
        "pre": {"class_type": "SeedVR2Preprocess", "inputs": {"resized_images": ["resize", 0]}},
        "unet": {"class_type": "UNETLoader", "inputs": {"unet_name": UNET, "weight_dtype": "default"}},
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": VAE}},
        "enc": {"class_type": "VAEEncode", "inputs": {"pixels": ["pre", 0], "vae": ["vae", 0]}},
        "chunk": {
            "class_type": "SeedVR2TemporalChunk",
            "inputs": {"latent": ["enc", 0], "temporal_overlap": TEMPORAL_OVERLAP, "chunking_mode": "auto"},
        },
        "cond": {
            "class_type": "SeedVR2Conditioning",
            "inputs": {"model": ["unet", 0], "vae_conditioning": ["chunk", 0]},
        },
        "ks": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["unet", 0],
                "positive": ["cond", 0],
                "negative": ["cond", 1],
                "latent_image": ["chunk", 0],
                "seed": SEED,
                "steps": 1,
                "cfg": 1.0,
                "sampler_name": "euler",
                "scheduler": "simple",
                "denoise": 1.0,
            },
        },
        "merge": {
            "class_type": "SeedVR2TemporalMerge",
            "inputs": {"latents": ["ks", 0], "temporal_overlap": ["chunk", 1]},
        },
        "dec": {"class_type": "VAEDecode", "inputs": {"samples": ["merge", 0], "vae": ["vae", 0]}},
        "post": {
            "class_type": "SeedVR2PostProcessing",
            "inputs": {
                "images": ["dec", 0],
                "original_resized_images": ["resize", 0],
                "color_correction_method": "lab",
            },
        },
        "make": {"class_type": "CreateVideo", "inputs": {"images": ["post", 0], "fps": ["parts", 2]}},
        "save": {
            "class_type": "SaveVideo",
            "inputs": {
                "video": ["make", 0],
                "filename_prefix": prefix,
                "format": "auto",
                "format.codec": "h264",
                "format.codec.encoding": "re-encode",
                "format.codec.encoding.crf": float(CRF),
            },
        },
    }


def frame_count(path: Path) -> int:
    out = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v",
            "-count_frames",
            "-show_entries",
            "stream=nb_read_frames",
            "-of",
            "csv=p=0",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return int(out)


def stage_split(root: Path) -> None:
    # ffmpeg/ffprobe/rsync: no in-process MPEG-1 decoder or transport is installed
    for src in sorted((root / "original/Movie").glob("*.mpg")):
        out = root / ".scratch/video/in" / src.stem
        if out.exists():
            continue
        out.mkdir(parents=True)
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(src),
                "-map",
                "0:v",
                "-c:v",
                "ffv1",
                "-g",
                "1",
                "-f",
                "segment",
                "-segment_frames",
                ",".join(str(k * SEGMENT_FRAMES) for k in range(1, 1000)),
                "-reset_timestamps",
                "1",
                str(out / "%03d.mkv"),
            ],
            check=True,
        )
        print(f"{src.stem}: {len(list(out.glob('*.mkv')))} segments")


def stage_remote(args: argparse.Namespace) -> None:
    comfy = Comfy(args.url)
    for seg in sorted(args.inputs.glob("*/*.mkv")):
        stem, dest = seg.parent.name, args.out / seg.parent.name / f"{seg.stem}.mp4"
        if dest.exists():
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic()
        name, prefix = f"{stem}_{seg.name}", f"video/{stem}_{seg.stem}"
        shutil.copy2(seg, args.comfy / "input" / name)
        tmp = dest.with_name(dest.name + ".part")
        tmp.write_bytes(comfy.run(graph(name, prefix), "save", output_key="images"))
        tmp.replace(dest)
        (args.comfy / "input" / name).unlink()
        for made in (args.comfy / "output").glob(f"{prefix}_*"):
            made.unlink()
        print(f"{stem}\t{seg.stem}\t{time.monotonic() - t0:.0f}s", flush=True)


def stage_assemble(root: Path, args: argparse.Namespace) -> None:
    work = root / ".scratch/video"
    subprocess.run(["rsync", "-a", "--exclude=*.part", f"{args.host}:{args.remote_out}/", f"{work}/out/"], check=True)
    for src in sorted((root / "original/Movie").glob("*.mpg")):
        dest = root / "hd/Movie" / f"{src.stem}.mkv"
        segs = sorted((work / "in" / src.stem).glob("*.mkv"))
        outs = [work / "out" / src.stem / f"{g.stem}.mp4" for g in segs]
        if dest.exists() or not segs or not all(o.exists() for o in outs):
            print(f"{src.stem}: {sum(o.exists() for o in outs)}/{len(segs)} segments")
            continue
        lost = [(g.stem, frame_count(g), frame_count(o)) for g, o in zip(segs, outs, strict=True)]
        lost = [x for x in lost if x[1] != x[2]]
        if lost:  # a dropped frame would push the picture out of sync with the audio
            print(f"{src.stem}: frame counts differ (segment, in, out): {lost}")
            continue
        listing = work / f"{src.stem}.txt"
        listing.write_text("".join(f"file '{o}'\n" for o in outs))
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(listing),
                "-i",
                str(src),
                "-map",
                "0:v",
                "-map",
                "1:a",
                "-c",
                "copy",
                str(dest),
            ],
            check=True,
        )
        print(f"{src.stem}: assembled {dest.relative_to(root)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    r = sub.add_parser("remote")
    r.add_argument("--inputs", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--comfy", type=Path, default=Path("comfyui"))
    r.add_argument("--url", default="http://127.0.0.1:8188")
    sub.add_parser("split")
    a = sub.add_parser("assemble")
    a.add_argument("--host", required=True)
    a.add_argument("--remote-out", required=True)
    args = ap.parse_args()
    if args.stage == "remote":
        stage_remote(args)
    elif args.stage == "split":
        stage_split(project_root())
    else:
        stage_assemble(project_root(), args)


if __name__ == "__main__":
    main()
