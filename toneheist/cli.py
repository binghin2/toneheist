import argparse
import re
from pathlib import Path


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        prog="toneheist", description="Turn the guitar tones in a video into playable presets.")
    ap.add_argument("source", help="YouTube URL, or a local audio/video file")
    ap.add_argument("--di", action="append", default=[], metavar="[TONE=]FILE",
                    help="your dry recording of the same riff; prefix with a tone letter (A=riff.wav) "
                         "to use it for that tone only. Omit to just list the tones")
    ap.add_argument("--captures", type=Path, default=Path("captures"),
                    help="folder of .nam files (default: %(default)s)")
    ap.add_argument("--irs", type=Path, help="folder of cabinet IR .wav files to try with each capture")
    ap.add_argument("--start", type=float, default=0, help="only use the source from this second")
    ap.add_argument("--end", type=float, help="only use the source up to this second")
    ap.add_argument("--no-separate", action="store_true", help="the source is already guitar only")
    ap.add_argument("--threshold", type=float, default=0.15,
                    help="tone-splitting distance; raise it for fewer tones (default: %(default)s)")
    ap.add_argument("--keep", type=int, default=3, help="captures to fine-tune (default: %(default)s)")
    ap.add_argument("--iters", type=int, default=40, help="optimizer steps (default: %(default)s)")
    ap.add_argument("--out", type=Path, default=Path("heist"), help="output folder (default: %(default)s)")
    ap.add_argument("--device", help="torch device (default: cuda if available, else cpu)")
    args = ap.parse_args(argv)
    if args.start < 0 or (args.end is not None and args.end <= args.start):
        ap.error("--start must be >= 0 and before --end")
    if args.keep < 1 or args.iters < 1:
        ap.error("--keep and --iters must be at least 1")
    args.dis = {}
    for di in args.di:
        tone, path = re.fullmatch(r"(?:([A-Z])=)?(.+)", di).groups()
        if not Path(path).is_file():
            ap.error(f"no such DI file: {path}")
        args.dis[tone] = path
    args.nams = sorted(args.captures.rglob("*.nam"))
    if args.dis and not args.nams:
        ap.error(f"no .nam files in {args.captures}/ (see the README for where to get them)")
    if args.irs and not args.irs.is_dir():
        ap.error(f"no such folder: {args.irs}")
    return args


def main(argv=None):
    args = parse_args(argv)  # before the slow imports, so mistakes surface at once

    import numpy as np
    import torch

    from .afx_rep import AFxRep
    from .audio import SR, fetch, load, save, separate
    from .match import CAB_TAPS, export, steal
    from .segment import segment

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    dis = {tone: load(path) for tone, path in args.dis.items()}
    for tone, di in dis.items():
        if np.abs(di).max() < 0.01:
            raise SystemExit(f"{args.dis[tone]} is nearly silent (peak below -40 dBFS)")

    print("Fetching audio")
    source, folder = fetch(args.source, args.out)
    if args.no_separate:
        guitar = load(source)
    else:
        stem = folder / "guitar.wav"
        if source.is_file() and not (stem.is_file() and stem.stat().st_mtime > source.stat().st_mtime):
            print("Separating the guitar")
            save(stem, separate(source, device))
        guitar = load(stem if stem.is_file() else source)
    guitar = guitar[int(args.start * SR):None if args.end is None else int(args.end * SR)]
    if len(guitar) < SR:
        raise SystemExit("Less than a second of audio in the selected range.")

    print("Finding tones")
    model = AFxRep.pretrained(device)
    irs = {None: None}  # None: no extra cabinet, for captures that already include one
    if args.irs:
        irs |= {str(p.relative_to(args.irs)): load(p)[:CAB_TAPS] for p in sorted(args.irs.rglob("*.wav"))}
    references = {}
    for tone, spans in zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ", segment(guitar, model, args.threshold)):
        a, b = max(spans, key=lambda s: s[1] - s[0])
        references[tone] = guitar[int(a * SR):int(b * SR)]
        save(folder / f"tone_{tone}.wav", references[tone])
        print(f"  {tone}: " + ", ".join(f"{a + args.start:.0f}-{b + args.start:.0f}s" for a, b in spans))
    unknown = dis.keys() - references.keys() - {None}
    if unknown:
        raise SystemExit(f"No such tone: {', '.join(sorted(unknown))}")

    if not dis:
        print(f"\nRecord the riff from each {folder}/tone_*.wav dry, then rerun with --di A=riff.wav ...")
        return
    for tone, reference in references.items():
        di = dis.get(tone, dis.get(None))
        if di is None:
            continue
        print(f"\nTone {tone}")
        preset = steal(di, reference, args.nams, irs, model, device, args.keep, args.iters)
        export(folder / "presets" / tone, preset, di, reference, irs, device)
        print(f"  -> {folder / 'presets' / tone}: {preset['capture'].stem}, "
              f"input {preset['input_gain_db']:+d} dB, cab {preset['cab'] or 'none'}")


if __name__ == "__main__":
    main()
