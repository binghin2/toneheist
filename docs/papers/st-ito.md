# ST-ITO (Steinmetz et al., ISMIR 2024): notes for ToneHeist

*ST-ITO: Controlling Audio Effects for Style Transfer with Inference-Time Optimization*, arXiv 2410.21233. Code: github.com/csteinmetz1/st-ito (Apache-2.0). Weights: huggingface.co/csteinmetz1/afx-rep.

## Method
- **AFx-Rep encoder**: PANNs CNN backbone on log-mel (window 2048, hop 512, clipped -80..40 dB, scaled to [-1, 1]). Separate embeddings for mid and side, each L2-normalized, concatenated.
- **Pretext task** (self-supervised): take a random clip, apply one random effect with one of 10 presets, encode input and output, two MLP heads predict (a) which effect and (b) which preset. Heads discarded after training.
  - 63 free/open VST3 plugins compiled for Linux (reverb, dynamics, EQ, **distortion**, modulation, ...), loaded with pedalboard.
  - Presets: 1000 random configs per effect -> MFCC -> K-means (K=10) -> one config per cluster.
  - Data: MTG-Jamendo, ENST-Drums, URSing, FSD50k, LibriSpeech, Medley-solos-DB, **GuitarSet**. 20k examples of ~11 s per dataset, ~60 h, offline-rendered. Random crops and gain [-32, 0] dB.
  - 1M steps, batch 32, Adam 1e-4, LR /10 at 85% and 95%.
- **No content invariance is enforced.** Inputs are assumed minimally processed (it does not remove effects).
- **Optimizer**: CMA-ES, population 64, max 25 steps, sigma0 = 0.3, all params initialized at 0.5 in [0, 1], early stop after 10 steps with improvement < 0.1. Cosine similarity of embeddings. About 1 min per style transfer.
- Paper chains: (1) VST: TubeScreamer, ZamEQ2, ZamCompX2, ZamDelay, TAL-Reverb-4 (73 params); (2) unseen pedalboard effects: distortion, compressor, parametric EQ, delay, reverb (36 params). The code's default VST chain differs (ZamEQ2, FlyingDelay, TAL-Reverb-4).

## Results relevant to us
- Zero-shot style classification (EQ/compression styles): AFx-Rep 0.86 avg vs MFCC 0.74, CLAP 0.56, FX-Encoder 0.69, DeepAFx-ST+ 0.78.
- Style retrieval (guitar is one of the sources, IDMT-SMT-Guitar): AFx-Rep best, but **accuracy falls as the number of effects N in the chain rises**.
- Parameter estimation (one parameter, ST-ITO): MetalTone dist rho 0.86, RoughRider sensitivity rho 0.71, pedalboard Distortion drive rho 0.94 (unseen effect), pedalboard Compressor threshold rho 0.68, Chorus mix poor (0.41).
- Real-world style transfer: evaluated with AFx-Rep similarity (circular) plus a listening test (23 participants): ST-ITO is on par with DeepAFx-ST+ overall, better on spaces/delay.

## Limitations stated by the authors (Sec. 6)
1. The user must supply an appropriate effect chain.
2. Slow: many renders per transfer (~1 min vs ~1 s for direct estimation).
3. **"The current system does not work well for challenging style transfer applications, such as guitar tone matching."**

## What this means for ToneHeist
- The amp/cab is the part AFx-Rep is least proven on. Experiment 0 tests capture identification directly.
- Outer loop must be cheap: rank captures by embedding distance without optimizing, then optimize only the top-k.
- Our evaluation must use metrics independent of the embedding being optimized.
- Opportunity: "ST-ITO fails at guitar tone matching -> diagnose -> fix with capture retrieval + guitar-specific embedding" is a clean research story.

## Open questions to check in code or by experiment
- Exactly which of the 63 plugins are amp/cab simulators (the plugin bundle on HF will show `plugins/valid` and possibly more).
- How much the side embedding matters for mono guitar (side = 0 for mono input).
