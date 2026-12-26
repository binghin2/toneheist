"""Experiment 0: can a tone embedding identify which NAM capture made a sound?

This tests the core assumption of the outer loop before any optimization is
built. See docs/experiments/exp00_capture_retrieval.md for the full spec.

For every DI riff and every capture, render DI -> capture, cut it into
non-overlapping segments, embed everything, then run retrieval:

  cross-segment : query = riff r, segment s, capture c
                  database = riff r, segment s + 1, all captures
  cross-riff    : query = riff r, segment s, capture c
                  database = riff r' (r' != r), segment s, all captures   <- the real use case

Scores are averaged over all segments.

Example:
    python scripts/exp00_capture_retrieval.py \
        --di data/di/riff_a.wav data/di/riff_b.wav \
        --captures captures/exp00 --meta captures/exp00/captures.csv \
        --embed afx-rep mfcc
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from toneheist import audio, metrics
from toneheist.match import amp, load_capture


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--di", nargs="+", required=True, help="DI recordings, one riff per file (>= 2 for cross-riff)")
    ap.add_argument("--captures", required=True, help="folder of .nam files")
    ap.add_argument("--meta", help="CSV with columns file,amp,gain,kind (gain: clean|crunch|high; kind: full_rig|head)")
    ap.add_argument("--embed", nargs="+", default=["mfcc"], choices=["mfcc", "afx-rep"])
    ap.add_argument("--seconds", type=float, default=5.0, help="segment length (AFx-Rep was trained on ~5-11 s)")
    ap.add_argument("--segments", type=int, default=10, help="segments per riff, spread over the file (>= 2 for cross-segment)")
    ap.add_argument("--di-rms-db", type=float, default=-18.0, help="DI level fed to captures (dBFS RMS)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--save-renders", action="store_true", help="write rendered segments as wav (gitignored)")
    ap.add_argument("--out", default="outputs/exp00")
    return ap.parse_args()


def set_rms_db(x, target_db):
    """NAM captures are level-dependent, so fix the DI level across recordings (DECISIONS D7)."""
    return x * 10 ** (target_db / 20) / max(float(np.sqrt((x ** 2).mean())), 1e-8)


def trim(x):
    """Drop silence before and after the playing; otherwise retrieval compares silence, not tone."""
    hop = audio.SR // 20
    level = np.sqrt((x[:len(x) // hop * hop].reshape(-1, hop) ** 2).mean(1))
    loud = np.flatnonzero(level > 0.1 * np.quantile(level, 0.95))
    return x[loud[0] * hop:(loud[-1] + 1) * hop] if loud.size else x


def segments(x, seconds, n):
    """`n` non-overlapping, evenly spread segments."""
    length = int(seconds * audio.SR)
    if len(x) < n * length:
        sys.exit(f"need {n} x {seconds}s = {n * seconds}s of audio, got {len(x) / audio.SR:.1f}s")
    return [x[s:s + length] for s in np.linspace(0, len(x) - length, n).astype(int)]


def active(x, thresh_db=-50.0):
    """Fraction of 50 ms frames above `thresh_db`."""
    hop = audio.SR // 20
    frames = x[:len(x) // hop * hop].reshape(-1, hop)
    return float((np.sqrt((frames ** 2).mean(1)) > 10 ** (thresh_db / 20)).mean())


def load_meta(path: str | None, names: list[str]) -> dict:
    if not path:
        return {}
    meta = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            meta[os.path.splitext(os.path.basename(row["file"]))[0]] = row
    missing = [n for n in names if n not in meta]
    if missing:
        print(f"[warn] no metadata for: {missing}")
    return meta


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)

    # ---- load DI riffs ----
    riffs = {}
    for p in args.di:
        name = os.path.splitext(os.path.basename(p))[0]
        x = set_rms_db(trim(audio.load(p)), args.di_rms_db)
        riffs[name] = x
        print(f"DI {name}: {len(x) / audio.SR:.1f}s, peak {float(np.abs(x).max()):.2f}")
    riff_names = list(riffs)

    # ---- render every riff through every capture, then segment ----
    cap_paths = sorted(Path(args.captures).glob("*.nam"))
    clips: dict[tuple[str, int, str], np.ndarray] = {}
    cap_names = []
    t0 = time.time()
    for cp in cap_paths:
        cap, cap_name = load_capture(cp, args.device), cp.stem
        if cap is None:
            continue
        cap_names.append(cap_name)
        for r, x in riffs.items():
            y = amp(cap, x)
            for s, seg in enumerate(segments(y, args.seconds, args.segments)):
                if active(seg) < 0.5:
                    print(f"[warn] mostly silent: {r} seg{s} {cap_name}")
                clips[(r, s, cap_name)] = seg
                if args.save_renders:
                    d = os.path.join(args.out, "renders")
                    os.makedirs(d, exist_ok=True)
                    audio.save(os.path.join(d, f"{r}__seg{s}__{cap_name}.wav"), seg)
    if len(cap_names) < 2:
        sys.exit(f"need >= 2 usable captures in {args.captures}")
    print(f"rendered {len(cap_names)} captures x {len(riffs)} riffs in {time.time() - t0:.1f}s")

    meta = load_meta(args.meta, cap_names)
    keys = list(clips)
    index = {k: i for i, k in enumerate(keys)}

    results = {"config": vars(args), "captures": cap_names, "riffs": riff_names, "embedders": {}}
    for emb_name in args.embed:
        t0 = time.time()
        pool_clips = [clips[k] for k in keys]
        E = metrics.embed_mfcc(pool_clips) if emb_name == "mfcc" else metrics.embed_afx_rep(pool_clips, args.device)
        print(f"[{emb_name}] embedded {len(keys)} clips in {time.time() - t0:.1f}s")

        def pool(r, s):
            return E[[index[(r, s, c)] for c in cap_names]]

        res = {}
        # cross-segment: same riff, different time
        if args.segments >= 2:
            per = [metrics.retrieval(metrics.cosine_matrix(pool(r, s), pool(r, s + 1)), cap_names, cap_names)
                   for r in riff_names for s in range(args.segments - 1)]
            res["cross_segment"] = _mean(per)
        # cross-riff: different riff (the real use case)
        if len(riff_names) >= 2:
            per, sims = [], []
            for s in range(args.segments):  # results swing with the excerpt, so average over many
                for ra, rb in itertools.permutations(riff_names, 2):
                    sim = metrics.cosine_matrix(pool(ra, s), pool(rb, s))
                    sims.append(sim)
                    per.append(metrics.retrieval(sim, cap_names, cap_names))
            res["cross_riff"] = _mean(per)
            n_pairs = len(per) // args.segments
            res["cross_riff"]["top5_per_segment"] = [
                sum(p["top5"] for p in per[i:i + n_pairs]) / n_pairs for i in range(0, len(per), n_pairs)]
            for col in ("gain", "amp"):
                if meta and all(c in meta and meta[c].get(col) for c in cap_names):
                    g = [meta[c][col] for c in cap_names]
                    res["cross_riff"][f"{col}_top1"] = sum(metrics.group_accuracy(s, g, g) for s in sims) / len(sims)
            _heatmap(sims[0], cap_names, f"{emb_name}: {riff_names[0]} vs {riff_names[1]}", os.path.join(args.out, f"sim_{emb_name}.png"))

        # Does the embedding care more about tone or about what is played?
        res["tone_vs_content"] = _tone_vs_content(E, index, riff_names, cap_names, args.segments)
        results["embedders"][emb_name] = res
        print(f"[{emb_name}] " + json.dumps({k: {m: v for m, v in d.items() if m != 'ranks'} for k, d in res.items()}, indent=1))

    n = len(cap_names)
    results["chance"] = {"top1": 1 / n, "top5": min(5, n) / n}
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    _summary(results, os.path.join(args.out, "summary.md"))
    print(f"\nwrote {args.out}/results.json, summary.md")


def _mean(per: list[dict]) -> dict:
    out = {k: sum(p[k] for p in per) / len(per) for k in per[0] if k != "ranks"}
    out["ranks"] = [p["ranks"] for p in per]
    return out


def _tone_vs_content(E, index, riffs, caps, n_segments) -> dict:
    """mean cos-sim(same capture, different riff) - mean cos-sim(same riff, different capture).

    > 0: embedding is dominated by tone (what we want). < 0: dominated by content.
    """
    En = E / np.linalg.norm(E, axis=1, keepdims=True)
    same_cap, same_riff = [], []
    for s in range(n_segments):
        for c in caps:
            for ra, rb in itertools.combinations(riffs, 2):
                same_cap.append(float(En[index[(ra, s, c)]] @ En[index[(rb, s, c)]]))
        for r in riffs:
            for ca, cb in itertools.combinations(caps, 2):
                same_riff.append(float(En[index[(r, s, ca)]] @ En[index[(r, s, cb)]]))
    out = {"sim_same_riff_diff_capture": sum(same_riff) / len(same_riff)}
    if same_cap:
        out["sim_same_capture_diff_riff"] = sum(same_cap) / len(same_cap)
        out["tone_margin"] = out["sim_same_capture_diff_riff"] - out["sim_same_riff_diff_capture"]
    return out


def _heatmap(sim, labels, title, path):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    n = len(labels)
    fig, ax = plt.subplots(figsize=(max(6, n * 0.35), max(5, n * 0.3)))
    im = ax.imshow(sim, cmap="viridis")
    ax.set_xticks(range(n), labels, rotation=90, fontsize=6)
    ax.set_yticks(range(n), labels, fontsize=6)
    ax.set_xlabel("database capture")
    ax.set_ylabel("query capture")
    ax.set_title(title)
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _summary(results, path):
    lines = [
        "# Experiment 0 results",
        "",
        f"{len(results['captures'])} captures, riffs: {', '.join(results['riffs'])}",
        f"chance: top1 {results['chance']['top1']:.3f}, top5 {results['chance']['top5']:.3f}",
        "",
        "| embedder | condition | top1 | top5 | MRR | gain top1 | amp top1 |",
        "|---|---|---|---|---|---|---|",
    ]
    for emb, res in results["embedders"].items():
        for cond in ("cross_segment", "cross_riff"):
            if cond in res:
                r = res[cond]
                g = f"{r['gain_top1']:.3f}" if "gain_top1" in r else "-"
                a = f"{r['amp_top1']:.3f}" if "amp_top1" in r else "-"
                lines.append(f"| {emb} | {cond} | {r['top1']:.3f} | {r['top5']:.3f} | {r['mrr']:.3f} | {g} | {a} |")
    lines += ["", "| embedder | sim(same capture, diff riff) | sim(same riff, diff capture) | tone margin |", "|---|---|---|---|"]
    for emb, res in results["embedders"].items():
        t = res["tone_vs_content"]
        sc = t.get("sim_same_capture_diff_riff")
        lines.append(
            f"| {emb} | {sc:.3f} | {t['sim_same_riff_diff_capture']:.3f} | {t['tone_margin']:+.3f} |"
            if sc is not None
            else f"| {emb} | - | {t['sim_same_riff_diff_capture']:.3f} | - |"
        )
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
