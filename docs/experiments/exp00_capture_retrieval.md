# Experiment 0: capture retrieval

**Status:** implemented (`scripts/exp00_capture_retrieval.py`), run on public real-guitar DI: **borderline Go** (see Results).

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
3. Trim silence at both ends, then cut each render into 10 non-overlapping 5 s segments (originally 2; see the method correction under Results).
4. Embed every clip with each embedder (`afx-rep`, `mfcc`). MFCC stats are z-scored over the pool.
5. Retrieval by cosine similarity:
   - **cross-segment**: query riff r / segment s / capture c, database riff r / segment s+1 / all captures (easier: same riff, different moment).
   - **cross-riff**: query riff r / capture c, database riff r' != r / all captures (**the real use case**). All ordered riff pairs and segments, averaged.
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

### 2026-12-26: real guitar DI (borderline Go)
DI: three songs per guitar from the [Five guitar dataset](https://zenodo.org/records/4988354) (CC BY 4.0). Telecaster: Century, Mountain, Train. Ibanez: Century, Where, Train. Captures: 23 amp heads from pelennor2170/NAM_models, 9 amps, 7 clean / 8 crunch / 8 high gain, labelled from their file names. Ten 5 s segments per song. Chance: top-1 0.043, top-5 0.217.

Cross-riff (the real use case):

| guitar | embedder | top-1 | top-5 | MRR | gain top-1 | amp top-1 | tone margin |
|---|---|---|---|---|---|---|---|
| Telecaster | afx-rep | 0.55 | 0.89 | 0.70 | **0.78** | 0.67 | +0.169 |
| Telecaster | mfcc | 0.22 | 0.62 | 0.40 | 0.59 | 0.32 | -0.494 |
| Ibanez | afx-rep | 0.69 | 0.96 | 0.81 | 0.88 | 0.77 | +0.294 |
| Ibanez | mfcc | 0.28 | 0.66 | 0.46 | 0.62 | 0.39 | -0.383 |

The Ibanez meets every Go condition. The Telecaster misses one: gain class 0.78 against 0.8, which read strictly is a No-go for that guitar. Decision: keep AFx-Rep for shortlisting captures (it clearly beats MFCC and top-5 is high), but do not rely on it to name the amp, and keep a better embedder (DECISIONS D3) on the list.

Caveats: one dataset, heads only, no post-amp effects or separation in the signal, gain labels taken from names.

**Method correction.** The original procedure compared a single 5 s segment per riff. On the same data that gave top-5 anywhere from 0.74 to 1.00 depending on the excerpt, and silence at the file edges produced a false top-1 of 0.98. The script now trims silence and averages over 10 segments. The synthetic pilot above used the old single-segment method, so its numbers are less reliable.

_Append here: date, data used (riffs, number of captures, kinds), summary table from `outputs/exp00/summary.md`, heatmap observations, decision taken._
