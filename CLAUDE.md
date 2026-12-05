# ToneHeist: notes for Claude Code

Read this first, then `docs/DECISIONS.md` and the spec of the experiment you are working on in `docs/experiments/`.

## Who you are working with
- 병현님 (Byeonghyun Mo): M.S. student, Information & Communication Engineering, Hannam University; self-taught in deep learning. This is a **side project** that should become research-grade (target: DAFx / ISMIR LBD-quality evaluation).
- Respond in **Korean**. Address him as 병현님.
- He wants **direct, honest, critical feedback**. Do not soften problems. If an idea or result is weak, say so and say why.

## Goal
Given a recording of a guitar tone (e.g. a YouTube video), estimate the amp + effect chain behind it and turn it into presets playable in real time on his guitar + audio interface (no physical amp/pedals).

Approach (see README): (1) pick the amp from a library of NAM captures by embedding distance (outer loop, discrete), (2) tune post-amp EQ/delay/reverb with ST-ITO-style CMA-ES (inner loop, continuous).

## Current status (2026-12-05)
| Item | State |
|---|---|
| Environment (`environment.yml`, Python 3.10, torch 2.5.1) | Verified in a CPU sandbox. **Not yet run on his WSL machine.** |
| `scripts/check_env.py` | Passes in sandbox for versions / I/O / imports / basic chain / NAM. **VST chain and AFx-Rep checks never run** (sandbox could not reach Hugging Face). |
| ST-ITO CMA-ES loop with `basic` chain | Smoke-tested (runs, ~0.6 s per generation of 8 on CPU, 3 s audio). |
| Experiment 0 (`scripts/exp00_capture_retrieval.py`) | Implemented, tested on dummy data with the MFCC embedder only. **AFx-Rep path untested.** Waiting for his DI recordings + captures. |
| Inner loop / presets / separation / segmentation | Not started. |

The `setup/env-check` branch holds all of this; `main` only has the original README.

## Machine
- WSL2 (Ubuntu) on Windows, RTX 4080 16 GB, conda (he prefers conda over venv).
- Real-time playing happens on the **Windows host DAW**, never in WSL (WSL cannot drive the audio interface at low latency).

## Commands
```bash
conda env create -f environment.yml && conda activate toneheist
python -m pytest -q tests
python scripts/check_env.py --afx-rep checkpoints/afx-rep/afx-rep.ckpt --plugin-dir plugins/valid --nam <capture.nam>
python scripts/make_dummy_data.py --out tmp/dummy          # fake data for smoke tests
python scripts/exp00_capture_retrieval.py --help
```
`TONEHEIST_DEBUG=1` makes `check_env.py` print tracebacks.

## Layout
```
toneheist/
  audio.py        # load/save at 48 kHz, RMS level, segmenting, silence check
  nam_render.py   # load .nam, render mono audio through a capture
  chain.py        # post-amp chains: "basic" (pure Python) / "vst" (ZamEQ2, FlyingDelay, TAL-Reverb-4)
  embed.py        # AFx-Rep load / embed / distance
  metrics.py      # pluggable embedders (mfcc, afx-rep) + retrieval metrics
  _compat.py      # import st_ito.utils without laion_clap eating sys.argv
scripts/          # entry points: check_env, exp00_*, make_dummy_data
tests/            # pytest, no data or downloads needed
docs/
  DECISIONS.md    # why things are the way they are; append, don't rewrite
  data.md         # how to record DI / choose captures / folder layout
  papers/         # paper notes (st-ito.md)
  experiments/    # one spec per experiment, results summary appended at the end
```
Local-only folders (gitignored): `data/`, `captures/`, `checkpoints/`, `plugins/`, `outputs/`, `tmp/`.

## Gotchas (all verified)
- **Pin torch/torchaudio 2.5.1.** st-ito calls `torchaudio.load(..., backend="soundfile")`; torchaudio >= 2.9 routes this through torchcodec and raises ImportError.
- **`import st_ito.utils` parses `sys.argv`** (via `laion_clap`) and exits on unknown flags. Always go through `toneheist._compat.import_st_ito_utils()`. `st_ito.style_transfer` and `st_ito.effects` are safe to import directly.
- `[transformers] Disabling PyTorch because PyTorch >= 2.6 is required` at import is harmless: transformers is only used by st-ito's Wav2Vec2 baseline, which we don't use.
- st-ito's `scripts/run_optim.py` and `load_param_model()` without a path call `wget` into the CWD. Always pass explicit paths (`toneheist.embed.load_afx_rep`).
- st-ito plugin dict format: `{"name": {"class_path" | "vst_filepath", "num_channels", "fixed_parameters"}}`; `toneheist.chain.instantiate()` fills `instance`, `parameter_names`, `num_params` and returns the initial raw-value vector. Parameter vectors are raw values in [0, 1].
- `get_param_embeds` peak-normalizes each item and accepts mono or stereo (mono -> mid only, side = 0).
- **NAM captures are level dependent.** The same DI at different input level gives a different tone. `exp00` fixes DI RMS (`--di-rms-db`, default -18 dBFS); the "right" calibration is an open question (DECISIONS D7).
- NAM 0.13 config format: each WaveNet layer array needs a `head` dict (`out_channels`, `kernel_size`, `bias`). See `make_dummy_data.py`.
- Head-only captures (no cab) sound fizzy and will cluster apart from full-rig captures for the wrong reason. Keep `kind` in `captures.csv` and analyze separately, or add a cab IR stage.

## Hard rules
- **Never commit audio, `.nam`, checkpoints, VST bundles, or separated stems.** `.gitignore` covers them; don't override it. Demos use his own playing or openly licensed audio only.
- **Never bulk-download / scrape TONE3000** (their API terms forbid it). Captures are picked by hand; presets store a capture URL/ID.
- yt-dlp stays optional; local audio file is the default input.
- Keep `pytest` green and runnable without data or GPU.
- Every experiment: spec in `docs/experiments/` first (hypothesis, data, metrics, go/no-go criteria), script in `scripts/`, outputs in `outputs/<exp>/`, then append a results section to the spec. Record design changes in `docs/DECISIONS.md`.
- Don't evaluate with the same embedding you optimize (the ST-ITO paper's real-world eval is circular; ours must not be). Use independent metrics (capture identity, parameter error, mel/MFCC distances, listening).

## Next steps (in order)
1. Run `check_env.py` on his machine with AFx-Rep, the plugin bundle and one real capture. Fix whatever breaks (most likely: VST3 GUI libs missing in WSL, CUDA wheel mismatch, AFx-Rep config/class path).
2. Run **Experiment 0** with his DI riffs + 20-30 hand-picked captures (`docs/data.md`). Compare `afx-rep` vs `mfcc`. Apply the go/no-go rule in the spec.
3. Depending on exp00:
   - Go: build the inner loop (`toneheist/optimize.py`) around `st_ito.style_transfer.run_es` with the paper's settings (popsize 64, 25 iters, sigma0 0.3, init 0.5), outer loop = top-k by embedding distance.
   - No-go: Plan B in DECISIONS D3 (guitar-specific embedding: Open-Amp encoder or fine-tune AFx-Rep on NAM-rendered data).
4. **Experiment 1**: synthetic benchmark with ground truth (`docs/experiments/exp01_synthetic_benchmark.md`).
5. Then real references: Demucs separation, tone segmentation, preset export for the DAW.
