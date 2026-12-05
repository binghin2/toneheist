"""Generate dummy DI riffs and NAM captures for pipeline smoke tests.

No real audio, no downloads. The captures are random FIR filters plus one
small random WaveNet, so results say nothing about real tone matching; they
only prove the code runs.

    python scripts/make_dummy_data.py --out tmp/dummy
    python scripts/exp00_capture_retrieval.py \
        --di tmp/dummy/di/riff_a.wav tmp/dummy/di/riff_b.wav \
        --captures tmp/dummy/captures --meta tmp/dummy/captures/captures.csv \
        --embed mfcc --out tmp/dummy/exp00
"""

import argparse
import os

import numpy as np
import soundfile as sf
import torch

SR = 48000


def riff(notes, seconds=12.0):
    t = np.arange(int(SR * seconds)) / SR
    x = np.zeros_like(t)
    n = len(notes) * 3
    for k in range(n):
        f0 = notes[k % len(notes)]
        s = int(k * seconds / n * SR)
        tt = t[s:] - t[s]
        x[s:] += sum(np.sin(2 * np.pi * f0 * h * tt) / h for h in range(1, 10)) * np.exp(-4 * tt)
    return (0.3 * x / np.abs(x).max()).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="tmp/dummy")
    args = ap.parse_args()
    di, caps = os.path.join(args.out, "di"), os.path.join(args.out, "captures")
    os.makedirs(di, exist_ok=True)
    os.makedirs(caps, exist_ok=True)

    sf.write(os.path.join(di, "riff_a.wav"), riff([82.4, 110.0, 146.8, 196.0]), SR)
    sf.write(os.path.join(di, "riff_b.wav"), riff([98.0, 123.5, 164.8, 220.0, 261.6]), SR)

    from nam.models.linear import Linear
    from nam.models.wavenet import WaveNet

    torch.manual_seed(0)
    rows = ["file,amp,gain,kind"]
    for i in range(4):
        m = Linear(receptive_field=64, sample_rate=SR)
        with torch.no_grad():
            for p in m.parameters():
                p.copy_(torch.randn_like(p) * (0.3 / (i + 1)))
        m.export(caps, basename=f"fir{i}")
        rows.append(f"fir{i},fir,{'clean' if i < 2 else 'crunch'},full_rig")

    # nam 0.13 layer-array config format (each array needs a "head" object)
    layers = [
        dict(input_size=1, condition_size=1, channels=4, kernel_size=3, dilations=[1, 2, 4, 8],
             activation="Tanh", gated=False, head=dict(out_channels=2, kernel_size=1, bias=False)),
        dict(input_size=4, condition_size=1, channels=2, kernel_size=3, dilations=[1, 2, 4, 8],
             activation="Tanh", gated=False, head=dict(out_channels=1, kernel_size=1, bias=True)),
    ]
    WaveNet.init_from_config({"layers_configs": layers, "head_scale": 0.02, "sample_rate": SR}).export(
        caps, basename="wavenet0"
    )
    rows.append("wavenet0,wn,high,full_rig")
    with open(os.path.join(caps, "captures.csv"), "w") as f:
        f.write("\n".join(rows) + "\n")
    print(f"wrote dummy data to {args.out}")


if __name__ == "__main__":
    main()
