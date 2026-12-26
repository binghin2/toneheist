# Experiment 1: synthetic benchmark with ground truth

**Status:** spec only; an informal check is recorded under Results.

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
### 2026-12-26: informal check (6 trials, not the benchmark above)
Clean reference, same synthesized riff, 80 candidate captures, top-2 optimized for 25 iterations, final objective (DECISIONS D12). Held-out mel error averaged 1.5 dB. The exact capture was found in 0 of 6 trials: different rigs with fitted EQ can sound alike, so expect capture top-1 to understate quality.

With a synthetic guitar in a synthetic mix, Demucs returned a near-silent stem, so C1/C2 need real guitar recordings.

### 2026-12-26: informal check with two real guitars (6 trials)
Reference: Telecaster DI through a random head from the 23 above plus random effects. Input: the same song played on an Ibanez (same dataset). Top-2 optimized for 25 iterations; scored on a held-out Ibanez song. Mean mel error fell from 7.5 dB (average capture, no effects) to 3.3 dB (range 2.0-5.4). Gain class was right in 5 of 6, the exact capture in 0 of 6. The worst case was a high-gain head matched with a crunch one. No mixing or separation involved.

_Append further results here._
