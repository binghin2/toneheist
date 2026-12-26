# Experiment 0: capture retrieval

**Status:** implemented (`scripts/exp00_capture_retrieval.py`), synthetic pilot run. Waiting for real DI + hand-picked captures.

## Question
Can a tone embedding tell **which NAM capture** produced a sound, independently of **what is being played**? The outer loop assumes yes. The ST-ITO authors say their system does not work well for guitar tone matching (see `docs/papers/st-ito.md`), so this must be measured before anything is built on it.

## Hypotheses
- H1: AFx-Rep retrieves the correct capture across different riffs well above chance and better than an MFCC baseline.
- H2: AFx-Rep at least separates gain classes (clean / crunch / high) even if it confuses captures of the same amp.
- H3: tone dominates content in the embedding: sim(same capture, different riff) > sim(same riff, different capture).

## Data
See `docs/data.md`: 2-3 DI riffs (>= 10 s of playing each), 20-30 hand-picked captures with `captures.csv` (amp, gain, kind).

## Procedure
1. Set each DI to -18 dBFS RMS (`--di-rms-db`).
2. Render every riff through every capture (NAM, at the capture's sample rate, back to 48 kHz).
3. Cut each render into 2 non-overlapping 5 s segments.
4. Embed every clip with each embedder (`afx-rep`, `mfcc`). MFCC stats are z-scored over the pool.
5. Retrieval by cosine similarity:
   - **cross-segment**: query riff r / segment 0 / capture c, database riff r / segment 1 / all captures (easier: same riff, different moment).
   - **cross-riff**: query riff r / capture c, database riff r' != r / all captures (**the real use case**). All ordered riff pairs, averaged.
6. Metrics: top-1, top-5, MRR; gain-class and amp top-1 (from `captures.csv`); tone margin = sim(same capture, diff riff) - sim(same riff, diff capture). Heatmap of the cross-riff similarity matrix.

## Go / no-go (decide before looking at results)
With ~25 captures (chance top-1 = 0.04, top-5 = 0.2):

| Outcome | Condition (AFx-Rep, cross-riff) | Next |
|---|---|---|
| **Go** | top-5 >= 0.8 **and** gain-class top-1 >= 0.8 **and** tone margin > 0 **and** better than MFCC on top-5 | Build inner loop with AFx-Rep as outer-loop ranker, k = 5 |
| **Partial** | gain-class top-1 >= 0.8 but top-5 < 0.8 | Coarse filter only. Use AFx-Rep to pick gain class / family, then try a better embedder for fine ranking (DECISIONS D3.1) |
| **No-go** | gain-class top-1 < 0.8 or tone margin <= 0 | Plan B: guitar-specific embedding (DECISIONS D3.2) |

If MFCC beats AFx-Rep, report it plainly: that alone is a finding.

## Things to watch
- Head-only vs full-rig captures: report separately if both are present (`kind`).
- Captures with very different output loudness: everything is peak-normalized before embedding, but check whether errors correlate with level.
- Same-amp groups: look at the heatmap blocks. Confusion inside a group is expected; confusion across gain classes is bad.
- Run time per capture (render + embed) on the 4080 matters for the outer-loop design.

## Optional follow-ups (cheap, same script)
- `--di-rms-db` sweep (-24, -18, -12): how sensitive are rankings to input level? (DECISIONS D7)
- `--seconds` 3 / 5 / 10.
- Add FX-Encoder as a third embedder.

## Results
### 2026-12-26: synthetic pilot (not a go/no-go decision)
Two synthesized plucked-string riffs (one single-note, one power chords), 25 captures drawn at random from pelennor2170/NAM_models (heads, full rigs and pedals mixed, no `captures.csv`). Chance: top-1 0.04, top-5 0.20.

| embedder | condition | top-1 | top-5 | MRR | tone margin |
|---|---|---|---|---|---|
| afx-rep | cross-segment | 1.00 | 1.00 | 1.00 | |
| afx-rep | cross-riff | 0.76 | 1.00 | 0.85 | +0.204 |
| mfcc | cross-segment | 0.54 | 0.86 | 0.69 | |
| mfcc | cross-riff | 0.64 | 0.92 | 0.75 | +0.022 |

Encouraging for H1 and H3. H2 is untested (no gain labels). Synthetic strings are not a real DI, there is no post-amp chain in the signal, and mixing heads with full rigs may make retrieval easier, so the decision waits for real data.

_Append here: date, data used (riffs, number of captures, kinds), summary table from `outputs/exp00/summary.md`, heatmap observations, decision taken._
