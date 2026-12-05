# Experiment 1: synthetic benchmark with ground truth

**Status:** spec only. Start after Experiment 0 gives a go (or after Plan B produces an embedder).

## Why
Real YouTube references have no ground truth, so "it sounds close" is the only possible judgment. A synthetic benchmark where the true capture and parameters are known lets us measure each stage and find where quality is lost.

## Construction
For each trial:
1. Pick a DI clip (riff A) and a *different* DI clip of the same riff for the input (or riff B, for the content-mismatch condition).
2. Sample a ground-truth tone: capture c* from the library + post-chain parameters w* (basic chain; later the VST chain).
3. Render the reference: DI -> c* -> chain(w*).
4. Conditions, from easy to realistic:
   - **C0 clean reference:** reference as is.
   - **C1 mixed:** add a backing track (openly licensed multitrack, e.g. MUSDB18 non-guitar stems) at a set guitar-to-backing ratio.
   - **C2 separated:** C1 passed through Demucs `htdemucs_6s`, guitar stem taken as reference.
   - **C3 content mismatch:** input DI is a different riff from the reference.
5. Run ToneHeist: outer loop (top-k captures by embedding) -> inner loop (CMA-ES on w for each of the k captures) -> best (c^, w^).

## Metrics (all independent of the embedding being optimized)
- Capture: top-1 / top-k hit rate of c*; amp and gain-class accuracy.
- Parameters: per-parameter absolute error |w^ - w*| (in [0, 1]) and correlation, per effect.
- Audio: render the **same held-out DI** through (c*, w*) and (c^, w^), then compare with multi-resolution STFT distance, mel L1 and MFCC distance. Also report the embedding distance, but never as the headline.
- Cost: wall time per trial, renders per trial.
- Later: small listening test (MUSHRA-style, guitarists) on a subset.

## Baselines
- Random capture + default parameters.
- Oracle capture (c* given) + inner loop only: isolates the inner loop.
- Best capture + no post-chain: isolates the post-chain's contribution.
- MFCC as embedder instead of AFx-Rep.

## Size
Start with 50 trials per condition (about 25 captures, 3 riffs). Fix seeds; save (c*, w*) and all outputs under `outputs/exp01/` for re-scoring.

## Results
_Append here._
