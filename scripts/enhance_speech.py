# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#     "torch",
#     "torchaudio",
#     "soundfile",
#     "huggingface_hub",
#     "LavaSR @ git+https://github.com/ysharma3501/LavaSR.git@33ac040",
# ]
# [[tool.uv.index]]
# name = "pytorch-rocm"
# url = "https://download.pytorch.org/whl/rocm7.1"
# ///
"""Restore the game's voice lines to 48 kHz with LavaSR v2 (Apache-2.0) into hd/**.flac.

Usage: HIP_VISIBLE_DEVICES=0 uv run scripts/enhance_speech.py [--limit N]   (needs reports/catalog.sqlite)

Inputs are the catalog rows whose tool is speech enhancement (22050 Hz, 4-bit IMA ADPCM).
LavaSR v2 takes 16 kHz input, so on its own it would replace the real 8-11 kHz band of
these files with generated sound. Its output therefore keeps only the band above
KEEP_BELOW of the source Nyquist; everything below comes from the source, resampled.
Writes 48 kHz 24-bit FLAC and reports/speech.tsv with, per file, the share of output
energy above the source Nyquist (generated) and the low-band correlation with the source.
"""

import argparse
import os
import sqlite3
from pathlib import Path

import soundfile as sf
import torch
import torchaudio.functional as AF
from huggingface_hub import snapshot_download
from LavaSR.enhancer.linkwitz_merge import FastLRMerge
from LavaSR.model import LavaEnhance2

MODEL_REPO = "YatharthS/LavaSR"
MODEL_REVISION = "b98dc8be472da45ab7b6346ad7997e1dfeb5911d"
MODEL_SR = 16000  # LavaSR input rate
OUT_SR = 48000
KEEP_BELOW = 0.95  # keep source content up to this fraction of its Nyquist
TRANSITION_BINS = 1024
LONG_S = 20.0  # longer inputs run through LavaSR's 1.28 s batching
LOWBAND_OF_NYQUIST = 0.8  # lowband_corr covers the source band up to this fraction of its Nyquist


def lowband_corr(a: torch.Tensor, b: torch.Tensor, top_bin: int) -> float:
    """Correlation of two signals' band 1..top_bin from their rfft spectra (Parseval).

    Equals the time-domain correlation of the band-limited, zero-mean signals; one FFT each
    instead of an IIR filter, which runs sample by sample and dominated the run time.
    """
    x, y = a[1:top_bin], b[1:top_bin]
    den = torch.sqrt((x.abs() ** 2).sum() * (y.abs() ** 2).sum())
    return float((x * y.conj()).real.sum() / den) if den > 0 else float("nan")


def project_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    raise SystemExit("pyproject.toml not found above scripts/")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, default=0, help="first N files only (0 = all)")
    args = ap.parse_args()
    root = project_root()
    db = root / "reports/catalog.sqlite"
    if not db.exists():
        raise SystemExit("reports/catalog.sqlite missing; run scripts/catalog.py first")
    rows = (
        sqlite3.connect(db)
        .execute("select path from assets where action = 'ai_regen' and tool like 'speech%' order by path")
        .fetchall()
    )
    rows = [r for r in rows if not (root / "hd" / Path(r[0]).with_suffix(".flac")).exists()]
    if args.limit:
        rows = rows[: args.limit]
    device = "cuda" if torch.cuda.is_available() else "cpu"  # ROCm builds expose HIP as cuda
    print(f"{len(rows)} voice files on {device} ({os.environ.get('HIP_VISIBLE_DEVICES', 'all')})")
    model = LavaEnhance2(snapshot_download(MODEL_REPO, revision=MODEL_REVISION), device)
    model.bwe_model.lr_refiner = FastLRMerge(device=device, cutoff=MODEL_SR // 2, transition_bins=TRANSITION_BINS)
    merges: dict[int, FastLRMerge] = {}
    report = root / "reports/speech.tsv"
    done = 0
    new = not report.exists()
    with report.open("a") as fh:  # appends: interrupted runs resume, skipping finished outputs
        if new:
            fh.write("path\tsource_sr\tseconds\tgenerated_energy\tlowband_corr\n")
        for (rel,) in rows:
            dest = root / "hd" / Path(rel).with_suffix(".flac")
            data, sr = sf.read(root / "original" / rel, dtype="float32", always_2d=True)
            x = torch.from_numpy(data.mean(axis=1)).to(device)
            with torch.inference_mode():
                y = model.enhance(AF.resample(x, sr, MODEL_SR).unsqueeze(0), denoise=False, batch=len(x) / sr > LONG_S)
                y = y.reshape(-1).float()
                src48 = AF.resample(x, sr, OUT_SR)
                n = min(len(y), len(src48))
                if sr not in merges:
                    merges[sr] = FastLRMerge(
                        sample_rate=OUT_SR,
                        cutoff=int(KEEP_BELOW * sr / 2),
                        transition_bins=TRANSITION_BINS,
                        device=device,
                    )
                out = merges[sr](y[:n].unsqueeze(0), src48[:n].unsqueeze(0)).reshape(-1).clamp(-1, 1)
            spec, ref = torch.fft.rfft(out), torch.fft.rfft(src48[:n])
            nyq_bin = int(len(spec) * (sr / 2) / (OUT_SR / 2))
            power = spec.abs() ** 2
            generated = float(power[nyq_bin:].sum() / power.sum().clamp_min(1e-12))
            corr = lowband_corr(spec, ref, int(len(spec) * LOWBAND_OF_NYQUIST * sr / OUT_SR))
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(dest.name + ".part")
            sf.write(tmp, out.cpu().numpy(), OUT_SR, subtype="PCM_24", format="FLAC")
            tmp.replace(dest)
            fh.write(f"{rel}\t{sr}\t{n / OUT_SR:.2f}\t{generated:.4f}\t{corr:.4f}\n")
            fh.flush()
            done += 1
            if done % 500 == 0:
                print(f"  {done}/{len(rows)}", flush=True)
    print(f"{done} written; per-file checks in {report.relative_to(root)}")


if __name__ == "__main__":
    main()
