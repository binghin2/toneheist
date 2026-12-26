"""Split a guitar track into tones by clustering AFx-Rep embeddings of short windows."""
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage

from .audio import SR

WIN, HOP = 3 * SR, SR


def segment(guitar, model, threshold=0.15, min_seconds=4):
    """Return tones in order of appearance, each a list of (start_s, end_s) spans."""
    if len(guitar) < WIN:
        return [[(0.0, len(guitar) / SR)]]
    windows = np.lib.stride_tricks.sliding_window_view(guitar, WIN)[::HOP]
    level = np.sqrt((windows ** 2).mean(1))
    active = np.flatnonzero(level > 0.05 * np.quantile(level, 0.95))  # 26 dB below the loud parts
    if not active.size:
        raise SystemExit("The guitar track is silent.")
    labels = np.zeros(len(windows), int)  # 0 = silence
    labels[active] = 1
    if active.size > 1:
        labels[active] = fcluster(linkage(model.describe(windows[active])[0], "average", "cosine"),
                                  threshold, "distance")
    # Windows straddling a change blend both sides and can form a "tone" of their own. Runs too
    # short to hold one clean window go to their neighbours, half each.
    edges = np.concatenate([[0], np.flatnonzero(np.diff(labels)) + 1, [len(labels)]])
    raw = labels.copy()
    for a, b in zip(edges[:-1], edges[1:]):
        before = raw[a - 1] if a else 0
        after = raw[b] if b < len(raw) else 0
        if raw[a] and b - a < WIN // HOP and (before or after):
            mid = (a + b) // 2
            labels[a:mid] = before or after
            labels[mid:b] = after or before
    # Each window stands for the HOP around its centre; the end windows reach the clip edges.
    edges = np.concatenate([[0], np.flatnonzero(np.diff(labels)) + 1, [len(labels)]])
    tones = {}
    for a, b in zip(edges[:-1], edges[1:]):
        start = 0 if a == 0 else a * HOP + (WIN - HOP) // 2
        end = len(guitar) if b == len(labels) else b * HOP + (WIN - HOP) // 2
        if labels[a]:
            tones.setdefault(labels[a], []).append((float(start / SR), float(end / SR)))
    kept = [t for t in tones.values() if sum(b - a for a, b in t) >= min_seconds]
    return kept or [max(tones.values(), key=lambda t: sum(b - a for a, b in t))]
