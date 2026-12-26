"""The steps shared by the command line and the app.

`report(stage, fraction)` is called as work progresses; raising from it cancels the job.
Problems the user can fix are raised as SystemExit with a readable message.
"""
import json
from pathlib import Path

import numpy as np

from .audio import SR, fetch, load, save, separate
from .match import CAB_TAPS, export, steal
from .segment import segment

TONES = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def load_irs(folder):
    irs = {None: None}  # None: no extra cabinet, for captures that already include one
    if folder:
        irs |= {str(p.relative_to(folder)): load(p)[:CAB_TAPS] for p in sorted(folder.rglob("*.wav"))}
    return irs


def load_di(path):
    di = load(path)
    if np.abs(di).max() < 0.01:
        raise SystemExit(f"{Path(path).name} is nearly silent (peak below -40 dBFS)")
    return di


def analyze(source, out, get_model, device, report, start=0, end=None, isolate=True, threshold=0.2):
    """-> (song folder, guitar audio, {tone: spans in seconds of that audio}). Writes tone_X.wav."""
    report("fetch", 0)
    path, folder = fetch(source, out)
    if isolate:
        stem = folder / "guitar.wav"
        if path.is_file() and not (stem.is_file() and stem.stat().st_mtime > path.stat().st_mtime):
            report("separate", 0)
            save(stem, separate(path, device, report))
        path = stem if stem.is_file() else path
    guitar = load(path)[int(start * SR):None if end is None else int(end * SR)]
    if len(guitar) < SR:
        raise SystemExit("Less than a second of audio in the selected range.")
    report("tones", 0)
    tones = dict(zip(TONES, segment(guitar, get_model(), threshold)))
    for tone in tones:
        save(folder / f"tone_{tone}.wav", reference(guitar, tones[tone]))
    return folder, guitar, tones


def reference(guitar, spans):
    """The longest uninterrupted stretch of a tone."""
    a, b = max(spans, key=lambda s: s[1] - s[0])
    return guitar[int(a * SR):int(b * SR)]


def match(folder, tone, ref, di, captures, irs, model, device, report, keep=3, iters=40):
    """Find and export the preset for one tone. Returns (preset folder, preset.json contents)."""
    preset = steal(di, ref, captures, irs, model, device, keep, iters, report)
    report("export", 0)
    target = Path(folder) / "presets" / tone
    export(target, preset, di, ref, irs, device)
    return target, json.loads((target / "preset.json").read_text(encoding="utf-8"))
