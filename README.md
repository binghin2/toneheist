# 🎸 ToneHeist

**Steal any guitar tone from a YouTube video — and play it live on your own guitar.**

You have a guitar and an audio interface. The guitarist in the video has a pedalboard full of drives, delays and a boutique amp, and switches tones three times in one song.
ToneHeist listens to the video, estimates the amp + effect chain behind each tone, and turns it into presets you can play in real time.

> ⚠️ **Status: work in progress.** The README describes the target pipeline. Nothing here runs yet.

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
                  → rank by AFx-Rep embedding distance to the reference → keep top-k
     [inner loop] fix the capture, optimize EQ / delay / reverb parameters with ST-ITO
 → presets A, B, C … (NAM capture + effect parameters)
```

### Real-time playing

```
my guitar → audio interface → DAW
 → NAM plugin (selected capture) + EQ + delay + reverb
 → switch presets A/B/C with a hotkey or footswitch
```

### Where each part runs

| Stage | Where | Why |
|---|---|---|
| Offline analysis (separation, search, optimization) | Linux / WSL2 + GPU | Python stack, `pedalboard` hosts Linux VST3s |
| Real-time playing | Windows (or macOS) DAW | WSL2 cannot drive an audio interface at low latency |

The `vst` effect chain uses free plugins with both Linux and Windows builds (ZamEQ2, Flying Delay, TAL-Reverb-4), so a preset found in WSL loads with identical parameters in the DAW.

## Requirements

- A guitar and an audio interface (no amp or pedals needed)
- Python **3.10** (pinned, see below)
- A DI recording of **the same riff** as the reference (the style embedding is not fully content-invariant)

## Setup

```bash
conda env create -f environment.yml
conda activate toneheist

# AFx-Rep weights (~1.2 GB) and ST-ITO's Linux VST3 bundle (~370 MB), not committed
mkdir -p checkpoints/afx-rep
wget -O checkpoints/afx-rep/afx-rep.ckpt https://huggingface.co/csteinmetz1/afx-rep/resolve/main/afx-rep.ckpt
wget -O checkpoints/afx-rep/config.yaml  https://huggingface.co/csteinmetz1/afx-rep/resolve/main/config.yaml
wget https://huggingface.co/csteinmetz1/afx-rep/resolve/main/plugins.tar && tar -xf plugins.tar && rm plugins.tar

python scripts/check_env.py \
  --afx-rep checkpoints/afx-rep/afx-rep.ckpt \
  --plugin-dir plugins/valid \
  --nam path/to/any_capture.nam
```

Notes:
- `torch`/`torchaudio` are pinned to 2.5.1: st-ito loads audio with `torchaudio.load(backend="soundfile")`, which newer torchaudio routes through `torchcodec` and breaks.
- `st_ito.utils` imports `laion_clap`, which parses `sys.argv` at import time. Import it through `toneheist._compat.import_st_ito_utils()`.

## Layout

```
toneheist/
  audio.py        # 48 kHz I/O, levels, segments
  nam_render.py   # render audio through .nam captures
  chain.py        # post-amp effect chains: "basic" (pure Python) and "vst"
  embed.py        # AFx-Rep loading, embeddings, distance
  metrics.py      # embedders (afx-rep, mfcc) + retrieval metrics
scripts/
  check_env.py                 # environment check
  exp00_capture_retrieval.py   # Experiment 0
  make_dummy_data.py           # fake DI + captures for smoke tests
docs/
  DECISIONS.md  data.md  papers/  experiments/
```

Data layout and recording guide: [`docs/data.md`](docs/data.md). Design decisions: [`docs/DECISIONS.md`](docs/DECISIONS.md).

## Roadmap

- [ ] **v0.1: one riff, one tone, end to end**
  - [ ] Environment setup, verify st-ito plugins load via `pedalboard` (`scripts/check_env.py`)
  - [ ] **Experiment 0: can the embedding identify NAM captures across riffs?** Go/no-go for the outer loop ([spec](docs/experiments/exp00_capture_retrieval.md)). The ST-ITO authors report their system does not work well for guitar tone matching, so this comes first.
  - [ ] Experiment 1: synthetic benchmark with known ground truth: render a DI through a known capture + chain, mix with backing, re-separate, then measure capture top-k accuracy, parameter error and embedding / mel distance per stage
  - [ ] Video → separated guitar clip
  - [ ] Outer loop: rank NAM captures by AFx-Rep distance
  - [ ] Inner loop: ST-ITO on EQ / delay / reverb with the top capture
  - [ ] Export the preset and play it live in a DAW
- [ ] **v0.2: one song, many tones**
  - [ ] Tone segmentation and clustering
  - [ ] Multiple presets plus live switching
- [ ] **Later**
  - [ ] Single CLI: `toneheist <youtube-url> --di my_riff.wav`
  - [ ] Parametric / one-to-many amp models instead of a fixed capture library

## Known limitations

- **The best you can expect is "the same family of tone", not an identical one.** Pickups, picking dynamics, mixing, mastering and double-tracking all change the result.
- **Distorted guitars separate poorly with Demucs**, so the reference itself is noisy.
- **ST-ITO's default chain has no amp or distortion stage.** That is why the amp is chosen from NAM captures instead.
- **The search is compute-heavy.** Population-based optimization renders audio thousands of times.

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
- **YouTube download is optional and your responsibility.** YouTube's Terms of Service forbid downloading outside its official features. The default input is a local audio file you have the right to use.
- **NAM captures stay where they are.** TONE3000's API terms forbid bulk downloading, scraping or caching its catalog, and the T3K license forbids redistributing capture files. Do not commit `.nam` files; presets store a capture link or ID only.
- Brand and artist names in preset names are descriptive only; no affiliation is implied.

## References

- Neural Amp Modeler: [website](https://www.neuralampmodeler.com/) · [code](https://github.com/sdatkinson/neural-amp-modeler)
- TONE3000: [community NAM captures and plugin](https://tone3000.com/plugin)
- C. J. Steinmetz et al., *ST-ITO: Controlling Audio Effects for Style Transfer with Inference-Time Optimization*, ISMIR 2024: [paper](https://arxiv.org/abs/2410.21233) · [code](https://github.com/csteinmetz1/st-ito)
- A. Wright et al., *Open-Amp: Synthetic Data Framework for Audio Effect Foundation Models*, ICASSP 2025: [project](https://alec-wright.github.io/OpenAmp)
- *Parametric Neural Amp Modeling with Active Learning (PANAMA)*: [paper](https://arxiv.org/abs/2507.02109)

## License

TBD
