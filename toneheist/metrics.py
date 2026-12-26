"""Tone embedders and retrieval metrics for the experiments.

An embedder maps equal-length mono clips (N, samples) at 48 kHz to an (N, D) array.
Similarity is cosine.
"""
import numpy as np

from .audio import SR


def embed_mfcc(clips, n_mfcc=20):
    """Baseline: MFCC mean and std, z-scored over the pool (raw MFCCs share a large offset)."""
    import librosa

    rows = []
    for x in clips:
        m = librosa.feature.mfcc(y=x / max(np.abs(x).max(), 1e-8), sr=SR, n_mfcc=n_mfcc,
                                 n_fft=2048, hop_length=512, n_mels=64)
        rows.append(np.concatenate([m.mean(1), m.std(1)]))
    return standardize(np.array(rows))


def embed_afx_rep(clips, device):
    from .afx_rep import AFxRep

    return AFxRep.pretrained(device).describe(clips)[0]


def standardize(e):
    return (e - e.mean(0)) / np.maximum(e.std(0), 1e-8)


def cosine_matrix(q, db):
    unit = [m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-8) for m in (q, db)]
    return unit[0] @ unit[1].T


def retrieval(sim, q_labels, db_labels, ks=(1, 5)):
    """Top-k accuracy, mean reciprocal rank, and each query's rank of its true item (1 = best)."""
    order = np.argsort(-sim, axis=1, kind="stable")
    ranks = [[db_labels[j] for j in row].index(label) + 1 for row, label in zip(order, q_labels)]
    r = np.array(ranks)
    return {**{f"top{k}": float((r <= k).mean()) for k in ks}, "mrr": float((1 / r).mean()),
            "ranks": ranks}


def group_accuracy(sim, q_groups, db_groups):
    """Top-1 accuracy at a coarser level (e.g. gain class or amp family)."""
    return float(np.mean([g == db_groups[j] for g, j in zip(q_groups, sim.argmax(1))]))
