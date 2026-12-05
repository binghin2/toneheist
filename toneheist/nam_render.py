"""Load NAM captures and render audio through them (offline, CPU or GPU)."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

import torch
import torchaudio

from toneheist.audio import SR


@dataclass
class Capture:
    path: str
    model: torch.nn.Module
    sample_rate: int

    @property
    def name(self) -> str:
        return os.path.splitext(os.path.basename(self.path))[0]


def load(path: str, device: str = "cpu") -> Capture:
    from nam.models import init_from_nam

    with open(path) as f:
        cfg = json.load(f)
    model = init_from_nam(cfg).to(device).eval()
    sr = getattr(model, "sample_rate", None) or cfg.get("sample_rate") or 48000
    return Capture(path=path, model=model, sample_rate=int(sr))


def list_captures(folder: str) -> list[str]:
    return sorted(os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(".nam"))


@torch.no_grad()
def render(capture: Capture, x: torch.Tensor, sr: int = SR) -> torch.Tensor:
    """x: (1, samples) mono at `sr` -> (1, samples) at `sr`.

    NAM models are mono and expect audio at their own sample rate. Output
    length matches input length.
    """
    if x.shape[0] != 1:
        raise ValueError("NAM capture input must be mono (1, samples)")
    device = next(capture.model.parameters()).device
    y = x[0].to(device)
    if capture.sample_rate != sr:
        y = torchaudio.functional.resample(y, sr, capture.sample_rate)
    y = capture.model(y)
    if y.dim() > 1:
        y = y.reshape(-1)
    if capture.sample_rate != sr:
        y = torchaudio.functional.resample(y, capture.sample_rate, sr)
    n = x.shape[-1]
    y = torch.nn.functional.pad(y, (0, max(0, n - y.shape[-1])))[:n]
    return y.unsqueeze(0).cpu()
