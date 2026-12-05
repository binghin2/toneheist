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

## D4. Python 3.10 + torch/torchaudio 2.5.1 (2026-12-05)
Newer torchaudio breaks st-ito's audio loading (torchcodec). demucs 4.1.0, neural-amp-modeler 0.13.0, pedalboard 0.9.26 and st-ito import together on this stack.

## D5. Two post-amp chains (2026-12-05)
- `basic`: st-ito's pure-Python 6-band parametric EQ + pedalboard Delay/Reverb (25 params). Portable, fast, used for prototyping and the synthetic benchmark. Presets map only approximately to DAW plugins.
- `vst`: ZamEQ2 + Flying Delay + TAL-Reverb-4 (st-ito code default). All three have Linux and Windows builds, so a preset optimized in WSL loads with identical parameters in the Windows DAW. Weakness: ZamEQ2 is a 2-band EQ. Candidate upgrade: a free cross-platform multi-band EQ, or keep `basic`'s biquad EQ and reproduce it with any parametric EQ in the DAW (frequencies/gains/Qs are explicit).
Note: the paper's VST chain differs (TubeScreamer, ZamEQ2, ZamCompX2, ZamDelay, TAL-Reverb-4; 73 params).

## D6. Analysis in WSL, playing in the Windows DAW (2026-12-05)
WSL2 cannot drive an audio interface at low latency. Live rig: guitar -> interface -> Windows DAW -> NAM plugin (chosen capture) -> EQ -> delay -> reverb, presets switched by hotkey/footswitch.

## D7. Open: DI input level calibration
NAM captures respond to input level. Our DI recordings and the original guitarist's signal level are unknown and differ. Exp00 fixes DI RMS at -18 dBFS. Options to study later: treat input gain as an extra optimized parameter in the outer loop; or sweep a few input gains per capture and keep the best.

## D8. Responsible use (2026-12-05)
No copyrighted audio, `.nam` files, or checkpoints in the repo; no bulk TONE3000 downloads (API terms); yt-dlp optional, local files default. Rationale and sources: README "Responsible use".
