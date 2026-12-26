"""Getting audio in and out: decode, download, separate."""
import subprocess
import zlib
from pathlib import Path

import numpy as np
from scipy.io import wavfile

SR = 48000  # NAM captures and AFx-Rep both run at 48 kHz


def load(path, sr=SR, channels=1):
    """Decode any audio/video file. Mono -> (n,), otherwise (channels, n)."""
    path = Path(path)
    if not path.is_file():
        raise SystemExit(f"No such file: {path}")
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-i", f"file:{path}", "-vn",
           "-ac", str(channels), "-ar", str(sr), "-f", "f32le", "-"]
    try:
        out = subprocess.run(cmd, capture_output=True, check=True).stdout
    except FileNotFoundError:
        raise SystemExit("ffmpeg not found; install it first (e.g. apt install ffmpeg)")
    except subprocess.CalledProcessError as e:
        raise SystemExit(f"Cannot decode {path}: {e.stderr.decode(errors='replace').strip()}")
    x = np.frombuffer(out, np.float32).copy()
    if not x.size:
        raise SystemExit(f"No audio in {path}")
    return x if channels == 1 else x.reshape(-1, channels).T


def save(path, x, sr=SR):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(path, sr, np.asarray(x, np.float32).T)


def fetch(source, out):
    """URL or local file -> (audio file, working directory for this song)."""
    if not source.startswith(("http://", "https://")):
        path = Path(source)
        return path, Path(out) / f"{path.stem}-{zlib.crc32(str(path.resolve()).encode()):08x}"
    try:
        import yt_dlp
    except ImportError:
        raise SystemExit("URLs need yt-dlp: pip install 'toneheist[youtube]'. Or pass a local file.")

    opts = {"format": "bestaudio/best", "noplaylist": True, "quiet": True,
            "outtmpl": str(Path(out) / "%(id)s" / "source.%(ext)s"),
            "js_runtimes": {"deno": {}, "node": {}}}
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(source)
            path = Path(info["requested_downloads"][0]["filepath"])
    except yt_dlp.utils.DownloadError as e:
        raise SystemExit(f"Download failed: {e}")
    return path, path.parent


def separate(path, device, report):
    """Mono guitar stem of a mixed track, at SR."""
    import torch
    from demucs.api import Separator
    from scipy.signal import resample_poly

    sep = Separator("htdemucs_6s", device=device, callback=lambda d: report(
        "separate", d["segment_offset"] / d["audio_length"]))
    mix = torch.from_numpy(load(path, sep.samplerate, sep.audio_channels))
    guitar = sep.separate_tensor(mix, sep.samplerate)[1]["guitar"]
    if guitar.std() < 0.01 * mix.std():
        raise SystemExit("Demucs found no guitar in this mix. If the source is guitar only, "
                         "use --no-separate.")
    # ponytail: mono downmix; two hard-panned guitars with different tones blur into one
    return resample_poly(guitar.mean(0).cpu().numpy(), SR, sep.samplerate).astype(np.float32)


def fit(x, n):
    """Exactly n samples: the loudest excerpt of a long clip, or a short clip looped."""
    if len(x) <= n:
        return np.resize(x, n)
    power = np.concatenate([[0.0], np.cumsum(x.astype(np.float64) ** 2)])
    start = int(np.argmax(power[n:] - power[:-n]))
    return x[start:start + n]
