# Design decisions

Append new entries; mark superseded ones instead of deleting them.

## D1. Split the problem: discrete amp search + continuous post-amp optimization (2026-12-05)
YouTube gives only the processed output, so this is a blind inverse problem. ST-ITO's default chains have no amp/cab stage, and amps are the hardest, most nonlinear part. So: choose the amp from existing NAM captures (discrete), then optimize EQ/delay/reverb with CMA-ES (continuous).
Support: arXiv 2604.22276 (2026) reports that predicting the effect-type combination and then searching order/parameters worked best.

## D2. ST-ITO alone is not enough for guitar tone matching (2026-12-05)
The ST-ITO paper (Sec. 6) states that the system "does not work well for challenging style transfer applications, such as guitar tone matching". Other relevant findings:
- AFx-Rep style retrieval accuracy drops as the number of effects in the chain grows (Fig. 4). A guitar tone (drive + amp + cab + EQ + delay + reverb) is the hard end.
- AFx-Rep does not enforce content invariance, so the DI must be the same riff as the reference (or invariance must be measured).
- Their real-world evaluation scores outputs with AFx-Rep itself, which is circular.

Consequence: before building optimization, **test whether AFx-Rep can identify NAM captures at all** (Experiment 0).

## D3. Plan B if AFx-Rep can't identify captures (2026-12-05, pending exp00)
In order of effort:
1. Swap the embedder: Open-Amp guitar-effects encoder (Wright et al., ICASSP 2025), FX-Encoder (`st_ito.utils.get_fx_encoder_embeds`, checkpoint on the afx-rep HF repo).
2. Fine-tune AFx-Rep (or train a small encoder) on NAM-rendered data, Open-Amp style: random DI x random capture x random post-chain, contrastive or classification objective where positives share the capture and differ in content. This is also the most publishable contribution.
3. Zero-shot amp modeling (Chen et al., ISMIR 2024) to replace the fixed capture library later.

## D4. Python 3.10 + torch/torchaudio 2.5.1 (2026-12-05) [superseded by D9]
Newer torchaudio breaks st-ito's audio loading (torchcodec). demucs 4.1.0, neural-amp-modeler 0.13.0, pedalboard 0.9.26 and st-ito import together on this stack.

## D5. Two post-amp chains (2026-12-05) [superseded by D10]
- `basic`: st-ito's pure-Python 6-band parametric EQ + pedalboard Delay/Reverb (25 params). Portable, fast, used for prototyping and the synthetic benchmark. Presets map only approximately to DAW plugins.
- `vst`: ZamEQ2 + Flying Delay + TAL-Reverb-4 (st-ito code default). All three have Linux and Windows builds, so a preset optimized in WSL loads with identical parameters in the Windows DAW. Weakness: ZamEQ2 is a 2-band EQ. Candidate upgrade: a free cross-platform multi-band EQ, or keep `basic`'s biquad EQ and reproduce it with any parametric EQ in the DAW (frequencies/gains/Qs are explicit).
Note: the paper's VST chain differs (TubeScreamer, ZamEQ2, ZamCompX2, ZamDelay, TAL-Reverb-4; 73 params).

## D6. Analysis in WSL, playing in the Windows DAW (2026-12-05)
WSL2 cannot drive an audio interface at low latency. Live rig: guitar -> interface -> Windows DAW -> NAM plugin (chosen capture) -> EQ -> delay -> reverb, presets switched by hotkey/footswitch.

## D7. Open: DI input level calibration [partly addressed by D11]
NAM captures respond to input level. Our DI recordings and the original guitarist's signal level are unknown and differ. Exp00 fixes DI RMS at -18 dBFS. Options to study later: treat input gain as an extra optimized parameter in the outer loop; or sweep a few input gains per capture and keep the best.

## D8. Responsible use (2026-12-05)
No copyrighted audio, `.nam` files, or checkpoints in the repo; no bulk TONE3000 downloads (API terms); yt-dlp optional, local files default. Rationale and sources: README "Responsible use".

## D9. No st-ito package; Python >= 3.11, current torch (2026-12-26)
The only part of st-ito we need at run time is the AFx-Rep network, now copied (Apache-2.0) into `toneheist/afx_rep.py`. That removes laion_clap, wandb and the torchaudio 2.5.1 pin. Mono only: guitar stems are mixed to mono and the side embedding is unused.

## D10. One post-amp chain, exported as impulse responses (2026-12-26)
Highpass, low shelf, peak, high shelf, lowpass, delay, reverb from pedalboard (12 parameters). The chain is linear, so a preset exports as two IRs (`cab_eq.wav`, `delay_reverb.wav`) that any DAW can load and that reproduce the chain exactly up to level. This replaces the VST chain, whose purpose was carrying settings into the Windows DAW.

## D11. Input gain is swept, not normalized, in the pipeline (2026-12-26)
The CLI feeds the DI at its recorded level, then tries -12 / -6 / +6 / +12 dB on the best captures and stores the winner as `input_gain_db`. The analysis then matches how the guitar hits the plugin live, provided the interface gain is unchanged. Exp00 still fixes DI RMS at -18 dBFS, for comparability.

## D12. Small spectral term in the objective (2026-12-26)
Distance = AFx-Rep cosine distance + 0.01 x RMS log-mel error in dB. In 6 synthetic trials with weights 0 / 0.01 / 0.03, held-out mel error was 1.8 / 1.5 / 1.4 dB and held-out embedding distance 0.018 / 0.018 / 0.031. This is a small sample; revisit in Experiment 1. Because of this term, mel error is no longer fully independent of the objective.

## D13. The pipeline was built before Experiment 0 had run on real DI (2026-12-26)
This departs from D2. Experiment 0 has since given a borderline Go on public real-guitar DI, so the design stands.

## D14. Tone-splitting threshold 0.2, tuned on real DI (2026-12-26)
0.15 came from synthesized strings and over-split a quiet clean part. On 24 test songs built from real DI (Five guitar dataset, random heads and effects, 1-3 tones), 0.2 with 3 s windows found the right number of tones in 88% and labelled 92% of the time correctly (0.15: 79% and 90%). Songs with three tones are the weak spot (62%). The value was chosen on the same songs it is reported on, so expect somewhat less elsewhere.

## D15. The app is a local web page, not a hosted service (2026-12-26)
`toneheist-app` serves one HTML page from Python's standard library on 127.0.0.1. Hosting it would need GPUs and would make us the party downloading from YouTube. A bundled installer would be several GB because of PyTorch. The downloadable preset zip leaves out `reference.wav`, which is someone else's recording.

## D16. Live playing in the browser (2026-12-26, amends D6)
The app plays presets live with TONE3000's neural-amp-modeler-wasm 4.1.0 (MIT, unmodified, in `toneheist/engine/`): `amp.nam`, then the two exported IRs. When the server runs in WSL2 the browser is still on Windows, so the interface is reachable. Rendered offline through the same path, one preset correlated 0.997 with the Python `preview.wav`, at about 17% of real time on the development machine. Browser latency is higher than a DAW with ASIO and has not been measured with real hardware. `preset.json` now stores `output_gain_db` and `di_peak_db`, so live level and input gain can match the recording.
