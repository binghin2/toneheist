"""Outer loop: pick a NAM capture. Inner loop: ST-ITO style search over the effects after it."""
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cma
import numpy as np
import torch
from nam.models import init_from_nam
from pedalboard import (Delay, HighpassFilter, HighShelfFilter, LowpassFilter, LowShelfFilter,
                        PeakFilter, Pedalboard, Reverb)
from scipy.signal import fftconvolve

from .audio import SR, fit, load, save

CLIP = 2 * 262144  # ~11 s; AFx-Rep was trained on 262144-sample clips
INPUT_GAINS = (-12, -6, 6, 12)  # dB, on top of 0; within the NAM plugin's Input knob range
CAB_TAPS = 8192  # the NAM plugin truncates IRs beyond this
SPACE_TAPS = 6 * SR

# name: (low, high, log scale)
PARAMS = {
    "highpass_hz": (20, 300, True),
    "low_shelf_db": (-12, 12, False),
    "mid_hz": (300, 4000, True),
    "mid_db": (-12, 12, False),
    "high_shelf_db": (-12, 12, False),
    "lowpass_hz": (2000, 18000, True),
    "delay_ms": (60, 800, True),
    "delay_feedback": (0, 0.7, False),
    "delay_mix": (0, 0.5, False),
    "reverb_size": (0, 1, False),
    "reverb_damping": (0, 1, False),
    "reverb_mix": (0, 0.5, False),
}


# Everything off, so the search never starts worse than the bare amp.
NEUTRAL = [0, .5, .5, .5, .5, 1, .5, 0, 0, .5, .5, 0]


def decode(w):
    """Unit-cube vector -> named effect settings."""
    return {k: float(lo * (hi / lo) ** v if log else lo + (hi - lo) * v)
            for v, (k, (lo, hi, log)) in zip(w, PARAMS.items())}


def eq(p):
    return Pedalboard([
        HighpassFilter(p["highpass_hz"]),
        LowShelfFilter(150, p["low_shelf_db"]),
        PeakFilter(p["mid_hz"], p["mid_db"], 0.7),
        HighShelfFilter(3000, p["high_shelf_db"]),
        LowpassFilter(p["lowpass_hz"]), LowpassFilter(p["lowpass_hz"]),  # cabs roll off steeply
    ])


def space(p):
    return Pedalboard([
        Delay(p["delay_ms"] / 1000, p["delay_feedback"], p["delay_mix"]),
        Reverb(p["reverb_size"], p["reverb_damping"], p["reverb_mix"], 1 - p["reverb_mix"], 1.0),
    ])


def effects(x, p):
    return space(p)(eq(p)(x, SR), SR)


def modernize(config):
    """Rewrite the .nam layouts that the plugin plays but nam's Python loader does not."""
    if config["architecture"] == "SlimmableContainer":  # "A2": the same amp at several sizes
        largest = max(config["config"]["submodels"], key=lambda s: s["max_value"])["model"]
        config = {"sample_rate": config.get("sample_rate"), **largest}
    if config["architecture"] == "WaveNet":
        for layer in config["config"]["layers"]:
            if "head_size" in layer:  # files from before nam 0.13
                layer["head"] = {"out_channels": layer.pop("head_size"), "kernel_size": 1,
                                 "bias": layer.pop("head_bias")}
    return config


def load_capture(path, device):
    """A NAM model, or None (with a warning) when it cannot be used."""
    try:
        config = modernize(json.loads(Path(path).read_text(encoding="utf-8")))
        if (config.get("sample_rate") or SR) != SR:
            raise ValueError(f"sample rate {config['sample_rate']}")
        model = init_from_nam(config).eval().to(device)
        amp(model, np.zeros(1, np.float32))  # some unsupported features only fail when run
        return model
    except Exception as e:  # third-party files: any malformed one must not end the search
        print(f"  skipping {Path(path).name}: {type(e).__name__}: {e}")


@torch.inference_mode()
def amp(model, x, gain_db=0.0):
    x = torch.as_tensor(x, device=next(model.parameters()).device) * 10 ** (gain_db / 20)
    return model(x, pad_start=True).cpu().numpy()


def cabinet(x, ir):
    return x if ir is None else fftconvolve(x, ir)[:len(x)].astype(np.float32)


def rank(di, target, captures, irs, model, device, keep, report):
    """Every capture x cab at unity gain, then a drive sweep of the best. Lowest distance first."""
    def score(path, gains, cabs):
        net = load_capture(path, device)
        if net is None:
            return []
        combos = [(g, c) for g in gains for c in cabs]
        wet = {g: amp(net, di, g) for g in gains}
        clips = [cabinet(wet[g], irs[c]) for g, c in combos]
        if not np.isfinite(clips).all():
            print(f"  skipping {path.name}: output is not finite")
            return []
        return [{"distance": float(d), "capture": path, "input_gain_db": g, "cab": c}
                for d, (g, c) in zip(model.distance(clips, target), combos)]

    found = []
    for i, path in enumerate(captures, 1):
        found += score(path, [0], list(irs))
        report("rank", i / len(captures))
    if not found:
        raise SystemExit("None of the captures could be loaded.")

    def best_per_capture(rows):
        best = {}
        for r in sorted(rows, key=lambda r: r["distance"]):
            best.setdefault(r["capture"], r)
        return list(best.values())

    top = best_per_capture(found)[:4 * keep]
    for r in list(top):
        top += score(r["capture"], INPUT_GAINS, [r["cab"]])
    return best_per_capture(top)[:keep]


def optimize(dry, target, model, iters, report, popsize=32, seed=1):
    """CMA-ES over PARAMS, minimising the distance to the reference."""
    with ThreadPoolExecutor(8) as pool:  # pedalboard releases the GIL
        def evaluate(ws):
            clips = list(pool.map(lambda w: effects(dry, decode(w)), ws))
            return model.distance(clips, target).tolist()

        starts = np.random.default_rng(seed).random((2 * popsize, len(PARAMS)))
        starts[0] = NEUTRAL
        es = cma.CMAEvolutionStrategy(
            starts[int(np.argmin(evaluate(starts)))], 0.2,
            {"bounds": [0, 1], "popsize": popsize, "seed": seed, "verbose": -9})
        for i in range(iters):
            ws = es.ask()
            es.tell(ws, evaluate(ws))
            report((i + 1) / iters)
    return decode(es.result.xbest), float(es.result.fbest)


def steal(di, reference, captures, irs, model, device, keep=3, iters=40, report=lambda *_: None):
    """Best preset for one tone: {distance, capture, input_gain_db, cab, effects}."""
    di = fit(di, CLIP)
    target = model.describe([fit(reference, CLIP)])
    results = []
    ranked = rank(di, target, captures, irs, model, device, keep, report)
    for i, r in enumerate(ranked):
        dry = cabinet(amp(load_capture(r["capture"], device), di, r["input_gain_db"]), irs[r["cab"]])
        p, d = optimize(dry, target, model, iters,
                        lambda done, i=i: report("tune", (i + done) / len(ranked)))
        print(f"  {d:.4f} (amp alone {r['distance']:.4f})  {r['capture'].stem}")
        results.append({**r, "distance": d, "amp_only_distance": r["distance"], "effects": p})
    return min(results, key=lambda r: r["distance"])


def impulse_responses(preset, irs):
    """The effects are linear, so two IRs reproduce them exactly: (cab + EQ, delay + reverb)."""
    def impulse(n):
        return np.eye(1, n, dtype=np.float32)[0]

    cab = eq(preset["effects"])(cabinet(impulse(CAB_TAPS), irs[preset["cab"]]), SR)
    return cab, space(preset["effects"])(impulse(SPACE_TAPS), SR)


def export(folder, preset, di, reference, irs, device):
    """Write everything needed to play the preset in a DAW."""
    folder = Path(folder)
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    shutil.copyfile(preset["capture"], folder / "amp.nam")
    cab, room = impulse_responses(preset, irs)
    save(folder / "cab_eq.wav", cab / np.abs(cab).max())
    save(folder / "delay_reverb.wav", room / np.abs(room).max())
    x = amp(load_capture(preset["capture"], device), di, preset["input_gain_db"])
    x = effects(cabinet(x, irs[preset["cab"]]), preset["effects"])
    # Level of the exported files played as they are: gain that brings this DI's peak to -6 dBFS.
    level = 0.5 * np.abs(cab).max() * np.abs(room).max() / max(np.abs(x).max(), 1e-8)
    save(folder / "preview.wav", 0.9 * x / max(np.abs(x).max(), 1e-8))
    save(folder / "reference.wav", 0.9 * reference / max(np.abs(reference).max(), 1e-8))
    info = {**preset, "capture": preset["capture"].name,
            "output_gain_db": round(float(20 * np.log10(level)), 1),
            "di_peak_db": round(float(20 * np.log10(max(np.abs(di).max(), 1e-8))), 1)}
    (folder / "preset.json").write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n",
                                       encoding="utf-8")
