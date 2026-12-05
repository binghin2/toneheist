"""Audio loading and level handling. All internal audio is float32 at 48 kHz."""

from __future__ import annotations

import numpy as np
import soundfile as sf
import torch
import torchaudio

SR = 48000


def load(path: str, sr: int = SR, mono: bool = True) -> torch.Tensor:
    """Load a file as (channels, samples) float32 at `sr`."""
    data, file_sr = sf.read(path, dtype="float32", always_2d=True)  # (samples, ch)
    x = torch.from_numpy(data.T.copy())
    if mono and x.shape[0] > 1:
        x = x.mean(0, keepdim=True)
    if file_sr != sr:
        x = torchaudio.functional.resample(x, file_sr, sr)
    return x


def save(path: str, x: torch.Tensor, sr: int = SR) -> None:
    sf.write(path, x.detach().cpu().numpy().T, sr, subtype="FLOAT")


def rms_db(x: torch.Tensor) -> float:
    return float(20 * torch.log10(x.pow(2).mean().sqrt().clamp_min(1e-12)))


def set_rms_db(x: torch.Tensor, target_db: float) -> torch.Tensor:
    """Scale so the RMS level is `target_db` dBFS.

    NAM captures are level-dependent: the same DI hits a capture harder or
    softer depending on input level. Fixing DI RMS makes renders comparable
    across recordings. The right absolute level is still an open question
    (see docs/DECISIONS.md).
    """
    return x * 10 ** ((target_db - rms_db(x)) / 20)


def peak_normalize(x: torch.Tensor, peak: float = 1.0) -> torch.Tensor:
    return x * (peak / x.abs().max().clamp_min(1e-8))


def segments(x: torch.Tensor, seconds: float, n: int, sr: int = SR) -> list[torch.Tensor]:
    """`n` non-overlapping, evenly spread segments of `seconds` from (ch, samples)."""
    length = int(seconds * sr)
    total = x.shape[-1]
    if total < n * length:
        raise ValueError(f"need {n} x {seconds}s = {n * seconds}s of audio, got {total / sr:.1f}s")
    starts = np.linspace(0, total - length, n).astype(int)
    return [x[..., s : s + length] for s in starts]


def active(x: torch.Tensor, sr: int = SR, frame: float = 0.05, thresh_db: float = -50.0) -> float:
    """Fraction of frames above `thresh_db` (to catch silent segments)."""
    hop = int(frame * sr)
    frames = x.mean(0).unfold(0, hop, hop)
    lvl = 20 * torch.log10(frames.pow(2).mean(-1).sqrt().clamp_min(1e-12))
    return float((lvl > thresh_db).float().mean())
