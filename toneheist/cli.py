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
    ap.add_argument("--threshold", type=float, default=0.2,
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


STAGES = {"fetch": "Fetching audio", "separate": "Separating the guitar", "tones": "Finding tones",
          "rank": "Ranking captures", "tune": "Tuning effects", "export": "Writing the preset"}


def main(argv=None):
    args = parse_args(argv)  # before the slow imports, so mistakes surface at once

    import torch

    from .afx_rep import AFxRep
    from .pipeline import analyze, load_di, load_irs, match, reference

    shown = {}

    def report(stage, done):
        quarter = int(done * 4)  # a line per stage and per 25 %
        if shown.get("last") != (stage, quarter):
            shown["last"] = (stage, quarter)
            print(f"{STAGES[stage]} {done:.0%}" if quarter else STAGES[stage], flush=True)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    dis = {tone: load_di(path) for tone, path in args.dis.items()}
    irs = load_irs(args.irs)
    model = []

    def get_model():
        if not model:
            model.append(AFxRep.pretrained(device))
        return model[0]

    folder, guitar, tones = analyze(args.source, args.out, get_model, device, report, args.start,
                                    args.end, not args.no_separate, args.threshold)
    for tone, spans in tones.items():
        print(f"  {tone}: " + ", ".join(f"{a + args.start:.0f}-{b + args.start:.0f}s" for a, b in spans))
    unknown = dis.keys() - tones.keys() - {None}
    if unknown:
        raise SystemExit(f"No such tone: {', '.join(sorted(unknown))}")
    if not dis:
        print(f"\nRecord the riff from each {folder}/tone_*.wav dry, then rerun with --di A=riff.wav ...")
        return
    for tone, spans in tones.items():
        di = dis.get(tone, dis.get(None))
        if di is None:
            continue
        print(f"\nTone {tone}")
        target, preset = match(folder, tone, reference(guitar, spans), di, args.nams, irs,
                               get_model(), device, report, args.keep, args.iters)
        print(f"  -> {target}: {preset['capture']}, input {preset['input_gain_db']:+d} dB, "
              f"cab {preset['cab'] or 'none'}, distance {preset['distance']:.3f}")


if __name__ == "__main__":
    main()
