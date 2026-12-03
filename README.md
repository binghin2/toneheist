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

## Requirements

- A guitar and an audio interface (no amp or pedals needed)
- Python ≥ 3.9
- A DI recording of **the same riff** as the reference (the style embedding is not fully content-invariant)

Planned dependencies: `yt-dlp`, `demucs`, `neural-amp-modeler`, `pedalboard`, `st-ito`, `torch`, `torchaudio`

## Roadmap

- [ ] **v0.1: one riff, one tone, end to end**
  - [ ] Environment setup, verify st-ito plugins load via `pedalboard`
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

## References

- Neural Amp Modeler: [website](https://www.neuralampmodeler.com/) · [code](https://github.com/sdatkinson/neural-amp-modeler)
- TONE3000: [community NAM captures and plugin](https://tone3000.com/plugin)
- C. J. Steinmetz et al., *ST-ITO: Controlling Audio Effects for Style Transfer with Inference-Time Optimization*, ISMIR 2024: [paper](https://arxiv.org/abs/2410.21233) · [code](https://github.com/csteinmetz1/st-ito)
- A. Wright et al., *Open-Amp: Synthetic Data Framework for Audio Effect Foundation Models*, ICASSP 2025: [project](https://alec-wright.github.io/OpenAmp)
- *Parametric Neural Amp Modeling with Active Learning (PANAMA)*: [paper](https://arxiv.org/abs/2507.02109)

## License

TBD
