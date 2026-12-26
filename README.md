# 🎸 ToneHeist

**Steal any guitar tone from a YouTube video — and play it live on your own guitar.**

You have a guitar and an audio interface. The guitarist in the video has a pedalboard full of drives, delays and a boutique amp, and switches tones three times in one song.
ToneHeist listens to the video, estimates the amp + effect chain behind each tone, and turns it into presets you can play in real time.

> **Status: the offline pipeline runs end to end**, from URL to exported presets. It has been checked with real guitar DI through simulated rigs, but not yet against a real song with a matching DI, and the exported presets have not been played live in a DAW yet.

![The ToneHeist app showing a matched amp and pedals](docs/screenshot.png)

## The app

### 1. Install uv and ffmpeg

**Windows** (PowerShell)

```powershell
winget install -e --id astral-sh.uv
winget install -e --id Gyan.FFmpeg
```

**macOS** (Apple Silicon, with [Homebrew](https://brew.sh))

```bash
brew install uv ffmpeg
```

**Linux** (Debian / Ubuntu; use your own package manager elsewhere)

```bash
sudo apt install ffmpeg curl
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Then open a new terminal.

### 2. Install ToneHeist

The same on every system:

```bash
uv tool install --managed-python --python 3.12 --torch-backend=auto "toneheist[youtube] @ https://github.com/binghin2/toneheist/archive/refs/heads/main.zip"
uv tool update-shell
```

Open a new terminal once more.

### 3. Run

```bash
toneheist-app
```

To update, run the install command again with `--reinstall`. To remove it, run `uv tool uninstall toneheist` and delete the `ToneHeist` folder in your home directory.

| | Status |
|---|---|
| Linux (WSL2, NVIDIA GPU) | Tested |
| Windows | Packages are available; not run yet |
| macOS, Apple Silicon | Packages are available; not run yet. Runs on the CPU, so matching is slow |
| macOS, Intel | Not supported: some packages have no Intel build |

### Using it

Your browser opens. Paste a link or drop in a song, pick a tone, drop in your dry recording of the same riff, then press **Play live** or download the preset. The first run offers to fetch about 260 community amp captures. Everything runs on your own computer, and files are kept in `~/ToneHeist`. The page is in English and Korean.

**Play live** runs your guitar through the matched rig in the browser. Use headphones. Keys 1-9 switch between matched tones, and so does a footswitch that types numbers. Browsers cannot use ASIO, so expect more delay than in a DAW; for the lowest latency, load the preset in the NAM plugin. No guitar at hand? Choose "My recording" as the input. This has been tested with a simulated input, not yet with a real guitar and interface.

The install is several GB (PyTorch), plus 1.2 GB of model weights on first use. An NVIDIA GPU is strongly recommended.

<sub>Screenshot audio: DI recordings from the [Five guitar dataset](https://zenodo.org/records/4988354) (CC BY 4.0), played through a simulated rig.</sub>

## 🎸 First testers wanted

I don't own a guitar or an audio interface yet, so nobody has played ToneHeist with real gear. You could be the first.

Match a tone, play it, and post a video link in [Discussions](https://github.com/binghin2/toneheist/discussions). Please include:

- the song or tone you were after
- your guitar, audio interface and operating system
- the output delay shown under the level meter, and whether it felt playable
- what went wrong or sounded off. Failed attempts are just as useful

If you are happy for your video to be featured in this README, say so in the post. Please link to videos instead of uploading files, and don't post separated stems or original recordings.

한국어로 남겨 주셔도 좋습니다.

## Command line

Needs Python ≥ 3.11 with tkinter (NAM imports it) and `ffmpeg`. A CUDA GPU is strongly recommended.

```bash
uv venv --managed-python -p 3.12 && source .venv/bin/activate
uv pip install -e '.[youtube]'    # or, with conda: conda env create -f environment.yml

# NAM captures: any folder of .nam files. For example, ~260 community captures (GPLv3):
git clone https://github.com/pelennor2170/NAM_models captures

# 1. See which tones the song has. Writes tone_A.wav, tone_B.wav, ... for you to listen to
toneheist "https://www.youtube.com/watch?v=..." --start 30 --end 90

# 2. Record the riff in each tone_*.wav dry, then match
toneheist "https://www.youtube.com/watch?v=..." --start 30 --end 90 --di A=riff_a.wav --di B=riff_b.wav
```

`--di riff.wav` without a letter is used for every tone. Local files work in place of a URL, and `--no-separate` skips Demucs for guitar-only sources. If a song is split into too many tones, raise `--threshold` (default 0.2).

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

Main dependencies: `demucs`, `neural-amp-modeler`, `pedalboard`, `cma`, `torch`, and optionally `yt-dlp`. The AFx-Rep network from `st-ito` is included in `toneheist/afx_rep.py` (Apache-2.0), because the package is not on PyPI; its weights download on first use (1.2 GB).

## Roadmap

- [ ] **v0.1: one riff, one tone, end to end**
  - [x] **Experiment 0: can the embedding identify NAM captures across riffs?** ([spec](docs/experiments/exp00_capture_retrieval.md)) Good enough for a shortlist, not for naming the amp: top-5 0.89-0.96, top-1 0.55-0.69 among 23 amp heads, on real DI from two guitars
  - [ ] Experiment 1: synthetic benchmark with known ground truth ([spec](docs/experiments/exp01_synthetic_benchmark.md))
  - [x] Video → separated guitar clip
  - [x] Outer loop: rank NAM captures by AFx-Rep distance
  - [x] Inner loop: ST-ITO on EQ / delay / reverb with the top captures
  - [x] Export the preset
  - [ ] Play it live in a DAW
- [ ] **v0.2: one song, many tones**
  - [x] Tone segmentation and clustering
  - [x] Multiple presets
  - [x] Live playing and tone switching in the app
  - [ ] Try it with a real guitar and interface, in the app and in a DAW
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

## Related work

ToneHeist is not a new idea. Commercial tools already do "song in, tone out":
Positive Grid's BIAS X plugin and Reactor amp generate amp + pedal chains from a reference recording.
ToneHeist aims to be the open-source version built on the public NAM ecosystem, running on just a guitar and an audio interface.

Research it builds on or compares against:

- **Unpaired tone matching:** A. Wright et al., *Adversarial guitar amplifier modelling with unpaired data*, 2022: [arXiv](https://arxiv.org/abs/2211.00943)
- **Zero-shot / one-to-many amp models:** Y.-H. Chen et al., *Towards zero-shot amplifier modeling via tone embedding control*, ISMIR 2024: [arXiv](https://arxiv.org/abs/2407.10646) · [hypernetwork demo](https://arxiv.org/abs/2410.04702)
- **Effect estimation by type prediction + search:** [arXiv 2604.22276](https://arxiv.org/abs/2604.22276), 2026
- **Blind effect estimation:**
  - R. Hinrichs et al., *Blind extraction of guitar effects through blind system inversion and neural guitar effect modeling*, EURASIP JASMP 2024: [paper](https://asmp-eurasipjournals.springeropen.com/articles/10.1186/s13636-024-00330-0)
  - C. Peladeau, G. Peeters, *Blind estimation of audio effects using an auto-encoder approach and differentiable DSP*: [arXiv](https://arxiv.org/abs/2310.11781)
  - *Audio effect chain estimation and dry signal recovery*, DAFx 2024: [paper](https://dafx.de/paper-archive/2024/papers/DAFx24_paper_53.pdf)
  - *Unsupervised estimation of nonlinear audio effects: diffusion vs. adversarial*, DAFx 2025: [arXiv](https://arxiv.org/abs/2504.04751)
  - S. Lee et al., *Searching for music mixing graphs: a pruning approach*, 2024: [arXiv](https://arxiv.org/abs/2406.01049)
- **Style transfer with differentiable effects:** C. J. Steinmetz, N. J. Bryan, J. D. Reiss, *Style transfer of audio effects with differentiable signal processing* (DeepAFx-ST), JAES 2022
- **Effect embeddings:** J. Koo et al., *Music mixing style transfer: a contrastive learning approach* (Fx-Encoder), ICASSP 2023
- **Source separation:** S. Rouard et al., *Hybrid transformers for music source separation* (HT Demucs), ICASSP 2023
- **Amp modeling:** A. Wright et al., *Real-time guitar amplifier emulation with deep learning*, 2020

## Responsible use

ToneHeist estimates *settings*, not audio. Keep it that way:

- **Never commit or publish copyrighted audio**: no original tracks, no separated stems, no "before/after" clips made from someone else's recording. Demos use your own playing or openly licensed audio. `.gitignore` blocks common audio formats.
- **YouTube download is optional and your responsibility.** YouTube's Terms of Service forbid downloading outside its official features. yt-dlp is a separate install; prefer a local audio file you have the right to use.
- **NAM captures stay where they are.** TONE3000's API terms forbid bulk downloading, scraping or caching its catalog, and the T3K license forbids redistributing capture files. Do not commit or share `.nam` files. An exported preset folder contains a copy of its capture for your own use, so do not share it as is.
- Brand and artist names in preset names are descriptive only; no affiliation is implied.

## References

- Neural Amp Modeler: [website](https://www.neuralampmodeler.com/) · [code](https://github.com/sdatkinson/neural-amp-modeler)
- TONE3000: [community NAM captures and plugin](https://tone3000.com/plugin)
- C. J. Steinmetz et al., *ST-ITO: Controlling Audio Effects for Style Transfer with Inference-Time Optimization*, ISMIR 2024: [paper](https://arxiv.org/abs/2410.21233) · [code](https://github.com/csteinmetz1/st-ito)
- A. Wright et al., *Open-Amp: Synthetic Data Framework for Audio Effect Foundation Models*, ICASSP 2025: [project](https://alec-wright.github.io/OpenAmp)
- *Parametric Neural Amp Modeling with Active Learning (PANAMA)*: [paper](https://arxiv.org/abs/2507.02109)

## Experiments

Specs and results are in [`docs/experiments/`](docs/experiments/), design decisions in [`docs/DECISIONS.md`](docs/DECISIONS.md), and the DI recording guide in [`docs/data.md`](docs/data.md).

```bash
python scripts/make_dummy_data.py --out tmp/dummy   # fake data, only proves the code runs
python scripts/exp00_capture_retrieval.py --help
```

## Tests

`uv pip install -e '.[test]' && pytest` (offline, a few seconds)

## License

[MIT](LICENSE). `toneheist/afx_rep.py` contains code from [st-ito](https://github.com/csteinmetz1/st-ito) under Apache-2.0 ([license text](licenses/st-ito-Apache-2.0.txt)). `toneheist/engine/` is [neural-amp-modeler-wasm](https://github.com/tone-3000/neural-amp-modeler-wasm) 4.1.0 by TONE3000, MIT ([license text](licenses/neural-amp-modeler-wasm-MIT.txt)). Amp captures are separate works with their own licenses.
