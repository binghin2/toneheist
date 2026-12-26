# 🎸 ToneHeist

**Steal any guitar tone from a YouTube video — and play it live on your own guitar.**

You have a guitar and an audio interface. The guitarist in the video has a pedalboard full of drives, delays and a boutique amp, and switches tones three times in one song.
ToneHeist listens to the video, estimates the amp + effect chain behind each tone, and turns it into presets you can play in real time.

> **Status: the offline pipeline runs end to end**, from URL to exported presets. It has been checked on synthetic rigs with a known answer, but not yet with a real guitarist's DI, and the exported presets have not been played live in a DAW yet.

## Quick start

Needs Python ≥ 3.11 with tkinter (NAM imports it), `ffmpeg`, and Node or Deno (yt-dlp needs one for YouTube). A CUDA GPU is strongly recommended.

```bash
uv venv --managed-python -p 3.12 && source .venv/bin/activate
uv pip install -e .

# NAM captures: any folder of .nam files. For example, ~260 community captures (GPLv3):
git clone https://github.com/pelennor2170/NAM_models captures

# 1. See which tones the song has. Writes tone_A.wav, tone_B.wav, ... for you to listen to
toneheist "https://www.youtube.com/watch?v=..." --start 30 --end 90

# 2. Record the riff in each tone_*.wav dry, then match
toneheist "https://www.youtube.com/watch?v=..." --start 30 --end 90 --di A=riff_a.wav --di B=riff_b.wav
```

`--di riff.wav` without a letter is used for every tone. Local files work in place of a URL, and `--no-separate` skips Demucs for guitar-only sources. If a song is split into too many tones, raise `--threshold` (default 0.15).

**Cabinets matter.** Many captures are amp heads or pedals with no speaker. Pass `--irs folder/` with some cabinet IRs and each capture is tried with and without each cab.

### Playing a preset

Each `heist/<song>/presets/<tone>/` folder contains:

| File | Use |
|---|---|
| `amp.nam` | Load in the NAM plugin. Set its **Input** knob to `input_gain_db` from `preset.json` |
| `cab_eq.wav` | Load in the NAM plugin's IR slot. Cabinet and EQ in one file, so turn the plugin's own EQ off |
| `delay_reverb.wav` | Load in any convolution reverb after NAM, 100% wet (the dry signal is included) |
| `preview.wav`, `reference.wav` | Your DI through the preset, and the tone it was matched to |
| `preset.json` | All settings and the final distance (lower is better) |

Everything after the amp is linear, so the two IRs reproduce the optimized chain exactly, apart from overall level. Play through the same interface gain you recorded the DI with, because the amount of drive depends on it. To switch tones live, put each preset on its own track or chain and map your hotkey or footswitch to it in the DAW.

---

## Why this is hard

Tools like [Neural Amp Modeler (NAM)](https://github.com/sdatkinson/neural-amp-modeler) capture gear with **paired data**: a test signal goes into the real amp, the output is recorded, and a network learns the mapping. That needs the physical device.

A YouTube video gives you **only the output**: no dry DI, no gear, and a guitar buried in a mixed and mastered track. That turns tone cloning into a blind inverse problem.

ToneHeist splits it into two easier problems:

1. **Pick the amp** from a large library of existing NAM captures (discrete search).
2. **Tune the rest** of the chain (EQ, delay, reverb) with inference-time optimization (continuous search), following [ST-ITO](https://github.com/csteinmetz1/st-ito).

## Pipeline

### Offline analysis (minutes are fine)

```
YouTube video
 → audio extraction (yt-dlp)
 → guitar stem separation (Demucs htdemucs_6s)
 → split into tone segments (clean / drive / lead …)
 → for each segment:
     [outer loop] run my DI through N candidate NAM captures
                  → rank by AFx-Rep embedding distance (plus a small spectral term) → keep top-k
     [inner loop] fix the capture, optimize EQ / delay / reverb parameters with ST-ITO (CMA-ES)
 → presets A, B, C … (NAM capture + effect parameters)
```

### Real-time playing

```
my guitar → audio interface → DAW
 → NAM plugin (selected capture) + EQ + delay + reverb
 → switch presets A/B/C with a hotkey or footswitch
```

## Requirements

- A guitar and an audio interface (no amp or pedals needed)
- Python ≥ 3.11
- A DI recording of **the same riff** as the reference (the style embedding is not fully content-invariant)

Main dependencies: `yt-dlp`, `demucs`, `neural-amp-modeler`, `pedalboard`, `cma`, `torch`. The AFx-Rep network from `st-ito` is included in `toneheist/afx_rep.py` (Apache-2.0), because the package is not on PyPI; its weights download on first use (1.2 GB).

## Roadmap

- [x] **v0.1: one riff, one tone, end to end**
  - [x] Video → separated guitar clip
  - [x] Outer loop: rank NAM captures by AFx-Rep distance
  - [x] Inner loop: ST-ITO on EQ / delay / reverb with the top captures
  - [x] Export the preset
  - [ ] Play it live in a DAW
- [ ] **v0.2: one song, many tones**
  - [x] Tone segmentation and clustering
  - [x] Multiple presets
  - [ ] Try live switching in a DAW
- [ ] **Later**
  - [x] Single CLI: `toneheist <youtube-url> --di my_riff.wav`
  - [ ] Parametric / one-to-many amp models instead of a fixed capture library

## Known limitations

- **The best you can expect is "the same family of tone", not an identical one.** Pickups, picking dynamics, mixing, mastering and double-tracking all change the result.
- **Distorted guitars separate poorly with Demucs**, so the reference itself is noisy.
- **ST-ITO's default chain has no amp or distortion stage.** That is why the amp is chosen from NAM captures instead.
- **The search is compute-heavy.** Population-based optimization renders audio thousands of times. An RTX 4080 needs roughly 30 seconds per tone with 259 captures; a CPU will take far longer.
- **Different rigs can sound alike.** In tests with a known answer, the matched sound was usually close, but the chosen capture and the individual delay / reverb values often differed from the true ones.
- **Similar tones can be merged** by the segmentation. Lower `--threshold`, or use `--start` / `--end` to isolate one.

## References

- Neural Amp Modeler: [website](https://www.neuralampmodeler.com/) · [code](https://github.com/sdatkinson/neural-amp-modeler)
- TONE3000: [community NAM captures and plugin](https://tone3000.com/plugin)
- C. J. Steinmetz et al., *ST-ITO: Controlling Audio Effects for Style Transfer with Inference-Time Optimization*, ISMIR 2024: [paper](https://arxiv.org/abs/2410.21233) · [code](https://github.com/csteinmetz1/st-ito)
- A. Wright et al., *Open-Amp: Synthetic Data Framework for Audio Effect Foundation Models*, ICASSP 2025: [project](https://alec-wright.github.io/OpenAmp)
- *Parametric Neural Amp Modeling with Active Learning (PANAMA)*: [paper](https://arxiv.org/abs/2507.02109)

## Tests

`uv pip install -e '.[test]' && pytest` (offline, a few seconds)

## License

TBD
