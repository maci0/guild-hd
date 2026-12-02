# /// script
# requires-python = ">=3.11,<3.12"
# dependencies = ["audiosr==0.0.7", "torch", "torchaudio", "torchvision", "soundfile", "matplotlib"]  # audiosr imports matplotlib, undeclared
# ///
"""Restore sound effects and music to 48 kHz with AudioSR (MIT, model haoheliu/audiosr_basic).

Usage: uv run --index TORCH_INDEX scripts/enhance_audio.py [--kind sound|music] [--limit N]
  TORCH_INDEX: https://download.pytorch.org/whl/cu130 (NVIDIA; used, see docs/regen.md) or
  .../whl/rocm7.1 (AMD; hung both local GPUs, kernel "GPU Hang").

Inputs: catalog rows marked ai_regen with an audio super-resolution tool (not speech).
Each file is cut into WINDOW_S windows overlapping by FADE_S, super-resolved, and joined
with linear crossfades. AudioSR regenerates the whole spectrum, so the output keeps only
its band above the source's measured cutoff (highest frequency within CUTOFF_DB of the
spectrum peak; MP3s are band-limited below their nominal rate); everything below is the
source. Writes 48 kHz 24-bit FLAC and reports/audio-<kind>.tsv. Existing outputs are skipped.
"""

import argparse
import sqlite3
import tempfile
from pathlib import Path

import numpy as np
import numpy.typing as npt
import soundfile as sf
import torch
import torchaudio
import torchaudio.functional as AF
from audiosr import build_model, super_resolution


def _load_with_soundfile(path: str, *_: object, **__: object) -> tuple[torch.Tensor, int]:
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    return torch.from_numpy(data.T.copy()), sr


# audiosr reads its input with torchaudio.load, which now needs torchcodec; the torchcodec
# wheel is built for CUDA torch and does not load against the ROCm build. Only WAV is read.
torchaudio.load = _load_with_soundfile

OUT_SR = 48000
WINDOW_S = 10.24  # AudioSR segment length
FADE_S = 1.0
DDIM_STEPS = 50  # 200 is the library default; 50 is the setting its README demo uses for speed
GUIDANCE = 3.5
SEED = 42
CUTOFF_DB = -80.0  # source cutoff: highest frequency whose mean power is within this of the peak
KEEP_MARGIN = 0.97  # keep source content up to this fraction of its cutoff
TRANSITION_HZ = 500.0
TOOL_FILTER = {"sound": "audio super-resolution%", "music": "codec-artefact%"}


def project_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    raise SystemExit("pyproject.toml not found above scripts/")


def source_cutoff(x: npt.NDArray[np.float32], sr: int) -> float:
    """Highest frequency whose average power is within CUTOFF_DB of the strongest bin."""
    frame = 4096
    frames = [x[i : i + frame] for i in range(0, max(len(x) - frame, 1), frame)] or [x]
    power = np.mean([np.abs(np.fft.rfft(f * np.hanning(len(f)), frame)) ** 2 for f in frames], axis=0)
    db = 10 * np.log10(power / power.max() + 1e-30)
    loud = np.nonzero(db > CUTOFF_DB)[0]
    return float(loud.max()) * sr / frame if len(loud) else sr / 2


def merge(generated: torch.Tensor, source: torch.Tensor, cutoff_hz: float) -> torch.Tensor:
    """Source below cutoff_hz, generated above, smoothstep crossfade of TRANSITION_HZ."""
    n = min(len(generated), len(source))
    g, s = torch.fft.rfft(generated[:n]), torch.fft.rfft(source[:n])
    f = torch.fft.rfftfreq(n, 1 / OUT_SR)
    t = ((f - (cutoff_hz - TRANSITION_HZ / 2)) / TRANSITION_HZ).clamp(0, 1)
    w = t * t * (3 - 2 * t)
    return torch.fft.irfft(s * (1 - w) + g * w, n=n)


def super_resolve(model: object, x: npt.NDArray[np.float32], sr: int, tmp: Path) -> npt.NDArray[np.float32]:
    """AudioSR over overlapping windows of x (mono, rate sr) joined by crossfades; 48 kHz."""
    win, hop = int(WINDOW_S * sr), int((WINDOW_S - FADE_S) * sr)
    out = np.zeros(int(np.ceil(len(x) / sr * OUT_SR)) + OUT_SR, np.float32)
    weight = np.zeros_like(out)
    fade = int(FADE_S * OUT_SR)
    for start in range(0, max(len(x) - int(FADE_S * sr), 1), hop):
        chunk = x[start : start + win]
        padded = np.zeros(win, np.float32)  # AudioSR's U-Net mismatches (64 vs 63) on odd lengths
        padded[: len(chunk)] = chunk
        sf.write(tmp, padded, sr)
        y = np.asarray(super_resolution(model, str(tmp), seed=SEED, ddim_steps=DDIM_STEPS, guidance_scale=GUIDANCE))
        y = y.reshape(-1)[: int(len(chunk) / sr * OUT_SR)]
        ramp = np.ones(len(y), np.float32)
        k = min(fade, len(y) // 2)
        if start > 0:
            ramp[:k] = np.linspace(0, 1, k)
        if start + win < len(x):
            ramp[-k:] = np.linspace(1, 0, k)
        o = int(start / sr * OUT_SR)
        out[o : o + len(y)] += y * ramp
        weight[o : o + len(y)] += ramp
    n = int(len(x) / sr * OUT_SR)
    return np.asarray(out[:n] / np.maximum(weight[:n], 1e-6), np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", choices=sorted(TOOL_FILTER), default="sound")
    ap.add_argument("--limit", type=int, default=0, help="first N files only (0 = all)")
    args = ap.parse_args()
    root = project_root()
    db = root / "reports/catalog.sqlite"
    if not db.exists():
        raise SystemExit("reports/catalog.sqlite missing; run scripts/catalog.py first")
    rows = (
        sqlite3.connect(db)
        .execute(
            "select path from assets where action = 'ai_regen' and kind = ? and tool like ? order by path",
            (args.kind, TOOL_FILTER[args.kind]),
        )
        .fetchall()
    )
    rows = [r for (r,) in rows if not (root / "hd" / Path(r).with_suffix(".flac")).exists()]
    if args.limit:
        rows = rows[: args.limit]
    model = build_model(model_name="basic", device="cuda" if torch.cuda.is_available() else "cpu")
    report = root / f"reports/audio-{args.kind}.tsv"
    new = not report.exists()
    with report.open("a") as fh, tempfile.TemporaryDirectory(dir=root / ".scratch") as tmpdir:
        if new:
            fh.write("path\tsource_sr\tseconds\tsource_cutoff_hz\tlowband_corr\n")
        for i, rel in enumerate(rows, 1):
            data, sr = sf.read(root / "original" / rel, dtype="float32", always_2d=True)
            x = data.mean(axis=1)
            cutoff = source_cutoff(x, sr)
            try:
                y = torch.from_numpy(super_resolve(model, x, sr, Path(tmpdir) / "chunk.wav"))
            except RuntimeError as exc:  # one file's model error must not stop the run; listed
                with (root / f"reports/audio-{args.kind}-failures.tsv").open("a") as ff:
                    msg = str(exc).replace("\n", " ")
                    ff.write(f"{rel}\t{msg}\n")
                print(f"  {i}/{len(rows)} {rel} FAILED", flush=True)
                continue
            src48 = AF.resample(torch.from_numpy(x), sr, OUT_SR)
            out = merge(y, src48, KEEP_MARGIN * cutoff).clamp(-1, 1)
            low = AF.lowpass_biquad(out, OUT_SR, cutoff * 0.5)
            ref = AF.lowpass_biquad(src48[: len(out)], OUT_SR, cutoff * 0.5)
            corr = float(torch.corrcoef(torch.stack([low, ref]))[0, 1]) if ref.abs().sum() > 0 else float("nan")
            dest = root / "hd" / Path(rel).with_suffix(".flac")
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(dest.name + ".part")
            sf.write(tmp, out.numpy(), OUT_SR, subtype="PCM_24", format="FLAC")
            tmp.replace(dest)
            fh.write(f"{rel}\t{sr}\t{len(out) / OUT_SR:.2f}\t{cutoff:.0f}\t{corr:.4f}\n")
            fh.flush()
            print(f"  {i}/{len(rows)} {rel}", flush=True)


if __name__ == "__main__":
    main()
