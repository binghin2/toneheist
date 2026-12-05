"""Tone embeddings (pluggable) and retrieval metrics.

An embedder maps a batch of audio (B, C, T) at 48 kHz to a (B, D) tensor.
Similarity is cosine; embedders with `standardize=True` are z-scored over
the whole pool before comparison (needed for raw feature baselines like MFCC).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
import torchaudio

from toneheist.audio import SR


@dataclass
class Embedder:
    name: str
    fn: Callable[[torch.Tensor], torch.Tensor]
    standardize: bool = False


def mfcc_embedder(n_mfcc: int = 20) -> Embedder:
    tf = torchaudio.transforms.MFCC(
        sample_rate=SR, n_mfcc=n_mfcc, melkwargs={"n_fft": 2048, "hop_length": 512, "n_mels": 64}
    )

    def fn(x: torch.Tensor) -> torch.Tensor:
        x = x.mean(1)  # mono
        x = x / x.abs().amax(-1, keepdim=True).clamp_min(1e-8)
        m = tf(x)  # (B, n_mfcc, frames)
        return torch.cat([m.mean(-1), m.std(-1)], dim=-1)

    return Embedder("mfcc", fn, standardize=True)


def afx_rep_embedder(ckpt_path: str, use_gpu: bool | None = None) -> Embedder:
    from toneheist.embed import embed, load_afx_rep

    model = load_afx_rep(ckpt_path, use_gpu=use_gpu)

    def fn(x: torch.Tensor) -> torch.Tensor:
        e = embed(x, model, SR)
        # As in the paper: L2-normalized mid and side embeddings, concatenated.
        return torch.cat([e["mid"], e["side"]], dim=-1).cpu()

    return Embedder("afx-rep", fn)


def get(name: str, **kw) -> Embedder:
    if name == "mfcc":
        return mfcc_embedder()
    if name == "afx-rep":
        return afx_rep_embedder(kw["afx_rep_ckpt"])
    raise ValueError(f"unknown embedder: {name}")


@torch.no_grad()
def embed_all(emb: Embedder, clips: list[torch.Tensor], batch: int = 8) -> torch.Tensor:
    """clips: list of (C, T) of equal length -> (N, D)."""
    out = []
    for i in range(0, len(clips), batch):
        out.append(emb.fn(torch.stack(clips[i : i + batch])))
    return torch.cat(out)


def standardize(*pools: torch.Tensor) -> list[torch.Tensor]:
    allz = torch.cat(pools)
    mu, sd = allz.mean(0), allz.std(0).clamp_min(1e-8)
    return [(p - mu) / sd for p in pools]


def cosine_matrix(q: torch.Tensor, db: torch.Tensor) -> torch.Tensor:
    q = torch.nn.functional.normalize(q, dim=-1)
    db = torch.nn.functional.normalize(db, dim=-1)
    return q @ db.T


def retrieval(sim: torch.Tensor, q_labels: list, db_labels: list, ks=(1, 5)) -> dict:
    """Rank db items for each query by similarity.

    Returns top-k accuracy, mean reciprocal rank and each query's rank of
    its true item (1 = best).
    """
    order = sim.argsort(dim=1, descending=True)
    ranks = []
    for i, lab in enumerate(q_labels):
        ranked = [db_labels[j] for j in order[i].tolist()]
        ranks.append(ranked.index(lab) + 1)
    r = torch.tensor(ranks, dtype=torch.float32)
    out = {f"top{k}": float((r <= k).float().mean()) for k in ks}
    out["mrr"] = float((1 / r).mean())
    out["ranks"] = ranks
    return out


def group_accuracy(sim: torch.Tensor, q_groups: list, db_groups: list) -> float:
    """Top-1 accuracy at a coarser level (e.g. gain class or amp family)."""
    best = sim.argmax(dim=1).tolist()
    return float(sum(q_groups[i] == db_groups[j] for i, j in enumerate(best)) / len(best))
