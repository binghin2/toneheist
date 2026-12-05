"""Check that the ToneHeist environment works end to end (roadmap v0.1, step 1).

Run inside WSL after `conda env create -f environment.yml`:

    python scripts/check_env.py \
        --afx-rep checkpoints/afx-rep/afx-rep.ckpt \
        --plugin-dir plugins/valid \
        --nam captures/some_amp.nam

Every check is independent: missing optional inputs are reported as SKIP.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
import traceback

import numpy as np

# Make the in-repo package importable without installing it.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

SR = 48000
RESULTS: list[tuple[str, str, str]] = []


def check(name):
    def deco(fn):
        def run(*a, **kw):
            t0 = time.time()
            try:
                msg = fn(*a, **kw)
                status = "SKIP" if isinstance(msg, str) and msg.startswith("SKIP") else "PASS"
                msg = msg[5:].strip() if status == "SKIP" else (msg or "")
            except Exception as e:  # noqa: BLE001
                status, msg = "FAIL", f"{type(e).__name__}: {e}"
                if os.environ.get("TONEHEIST_DEBUG"):
                    traceback.print_exc()
            RESULTS.append((status, name, f"{msg} ({time.time() - t0:.1f}s)"))
            print(f"[{status}] {name}: {msg}", flush=True)

        return run

    return deco


def test_signal(seconds: float = 3.0) -> np.ndarray:
    """Plucked-string-like test tone, shape (1, samples), float32."""
    t = np.arange(int(SR * seconds)) / SR
    x = np.zeros_like(t)
    for k, f0 in enumerate([82.4, 110.0, 146.8, 196.0]):
        start = int(k * 0.6 * SR) % len(t)
        tt = t[start:] - t[start]
        x[start:] += sum(np.sin(2 * np.pi * f0 * h * tt) / h for h in range(1, 10)) * np.exp(-3 * tt)
    return (0.5 * x / np.abs(x).max()).astype(np.float32)[None, :]


@check("versions")
def check_versions():
    import torch
    import torchaudio

    cuda = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no CUDA"
    if sys.version_info[:2] != (3, 10):
        raise RuntimeError(f"Python {sys.version.split()[0]}, expected 3.10")
    return f"python {sys.version.split()[0]}, torch {torch.__version__}, torchaudio {torchaudio.__version__}, {cuda}"


@check("audio I/O (torchaudio soundfile backend)")
def check_io():
    import soundfile as sf
    import torchaudio

    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "t.wav")
        sf.write(p, test_signal(1.0)[0], SR)
        a, sr = torchaudio.load(p, backend="soundfile")
    return f"loaded {tuple(a.shape)} @ {sr} Hz"


@check("imports (st_ito, demucs, nam, pedalboard)")
def check_imports():
    import demucs
    import nam
    import pedalboard
    import st_ito.style_transfer  # noqa: F401

    from toneheist._compat import import_st_ito_utils

    import_st_ito_utils()  # pulls laion_clap etc.
    return f"demucs {demucs.__version__}, nam {nam.__version__}, pedalboard {pedalboard.__version__}"


@check("basic chain render")
def check_basic_chain():
    from st_ito.style_transfer import process_audio

    from toneheist.chain import basic_chain, instantiate

    plugins = basic_chain()
    w = np.array(instantiate(plugins), dtype=np.float32)
    y = np.asarray(process_audio(test_signal(), w, SR, plugins))
    if not np.isfinite(y).all():
        raise RuntimeError("non-finite output")
    return f"{len(w)} params -> output {y.shape}"


@check("VST chain load + render (ZamEQ2, FlyingDelay, TAL-Reverb-4)")
def check_vst_chain(plugin_dir):
    if not plugin_dir:
        return "SKIP no --plugin-dir"
    from st_ito.style_transfer import process_audio

    from toneheist.chain import VST_FILES, instantiate, vst_chain

    missing = [f for f in VST_FILES.values() if not os.path.exists(os.path.join(plugin_dir, f))]
    if missing:
        raise FileNotFoundError(f"missing in {plugin_dir}: {missing}")
    plugins = vst_chain(plugin_dir)
    w = np.array(instantiate(plugins), dtype=np.float32)
    y = np.asarray(process_audio(test_signal(), w, SR, plugins))
    counts = ", ".join(f"{n}={p['num_params']}" for n, p in plugins.items())
    return f"{counts}; output {y.shape}"


@check("AFx-Rep embedding")
def check_afx_rep(ckpt):
    if not ckpt:
        return "SKIP no --afx-rep"
    import torch

    from toneheist.embed import distance, embed, load_afx_rep

    model = load_afx_rep(ckpt)
    x = torch.from_numpy(test_signal()).unsqueeze(0)  # (1, 1, samples)
    e1 = embed(x, model, SR)
    t0 = time.time()
    e2 = embed(torch.tanh(4 * x), model, SR)  # crude "distortion"
    dt = time.time() - t0
    shapes = {k: tuple(v.shape) for k, v in e1.items()}
    d_self = float(distance(e1, embed(x, model, SR)))
    d_dist = float(distance(e1, e2))
    if not d_dist > d_self:
        raise RuntimeError(f"distorted copy not farther than identical copy ({d_dist:.4f} <= {d_self:.4f})")
    return f"{shapes}, d(self)={d_self:.4f}, d(tanh)={d_dist:.4f}, {dt * 1000:.0f} ms/embed"


@check("NAM capture load + render")
def check_nam(nam_path):
    if not nam_path:
        return "SKIP no --nam"
    import json

    import torch
    from nam.models import init_from_nam

    with open(nam_path) as f:
        model = init_from_nam(json.load(f))
    model.eval()
    sr = getattr(model, "sample_rate", None) or 48000
    x = torch.from_numpy(test_signal()[0])
    if sr != SR:
        import torchaudio

        x = torchaudio.functional.resample(x, SR, int(sr))
    with torch.no_grad():
        y = model(x)
    if not torch.isfinite(y).all():
        raise RuntimeError("non-finite output")
    return f"{type(model).__name__} @ {sr} Hz -> output {tuple(y.shape)}, peak {float(y.abs().max()):.2f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--afx-rep", help="path to afx-rep.ckpt (config.yaml next to it)")
    ap.add_argument("--plugin-dir", help="folder with ZamEQ2.vst3, FlyingDelay.vst3, TAL-Reverb-4.vst3")
    ap.add_argument("--nam", help="path to one .nam capture")
    args = ap.parse_args()

    check_versions()
    check_io()
    check_imports()
    check_basic_chain()
    check_vst_chain(args.plugin_dir)
    check_afx_rep(args.afx_rep)
    check_nam(args.nam)

    print("\n=== summary ===")
    for status, name, msg in RESULTS:
        print(f"{status:4}  {name}  {msg}")
    sys.exit(1 if any(s == "FAIL" for s, _, _ in RESULTS) else 0)


if __name__ == "__main__":
    main()
