# Data preparation

Everything here stays local (gitignored).

```
data/
  di/                 # your DI recordings
    riff_a.wav
    riff_b.wav
    riff_c.wav
captures/
  exp00/              # hand-picked .nam files for Experiment 0
    <name>.nam
    captures.csv
checkpoints/afx-rep/  # afx-rep.ckpt + config.yaml
plugins/valid/        # ST-ITO VST3 bundle (Linux)
```

## DI recordings
- Guitar straight into the audio interface's Hi-Z / instrument input. **No amp sim, no effects, no monitoring plugins on the recorded track.**
- 48 kHz, 24-bit (or 32-bit float), mono WAV.
- Input gain: peaks around -12 to -6 dBFS, never clipping. Write the interface gain setting down; keep it identical across recordings.
- **At least 2 different riffs, ideally 3**, each 15-30 s of continuous playing (no long silences). Mix of single notes and chords. Same guitar and pickup position for all of them, and note which pickup.
  - Experiment 0 cuts each file into 2 non-overlapping 5 s segments, so each riff needs >= 10 s of actual playing.
- File name = riff name (`riff_a.wav`); it is used as a label.

## Captures for Experiment 0 (20-30 files)
Pick by hand on TONE3000 (no bulk download). Aim for a spread that makes the test informative:
- **Gain classes, roughly equal:** clean / crunch / high gain.
- **Same amp, different settings:** 2-3 groups where one amp is captured at 2-3 gain settings (e.g. one JCM800 at low/mid/high gain). This measures fine discrimination, which is what the outer loop actually needs.
- **Different amps at similar gain:** e.g. a Fender clean vs a Vox clean vs a Roland JC clean.
- **Prefer full-rig captures** (amp + cab). If you include head-only captures, mark them; they will need a cab IR.
- Prefer the "Standard" WaveNet architecture for consistency; note others.

### captures.csv
```
file,amp,gain,kind,url
jcm800_g3,Marshall JCM800,crunch,full_rig,https://www.tone3000.com/tones/...
jcm800_g7,Marshall JCM800,high,full_rig,https://www.tone3000.com/tones/...
twin_clean,Fender Twin Reverb,clean,full_rig,https://www.tone3000.com/tones/...
```
- `file`: file name without `.nam` (must match the file in the folder)
- `amp`: amp model (used for amp-level accuracy)
- `gain`: `clean` | `crunch` | `high`
- `kind`: `full_rig` | `head` | `pedal`
- `url`: where it came from (attribution; never redistribute the file)

## Downloads (on your machine)
```bash
mkdir -p checkpoints/afx-rep
wget -O checkpoints/afx-rep/afx-rep.ckpt https://huggingface.co/csteinmetz1/afx-rep/resolve/main/afx-rep.ckpt
wget -O checkpoints/afx-rep/config.yaml  https://huggingface.co/csteinmetz1/afx-rep/resolve/main/config.yaml
wget https://huggingface.co/csteinmetz1/afx-rep/resolve/main/plugins.tar && tar -xf plugins.tar && rm plugins.tar
```
