"""AFx-Rep audio-effect embeddings (from ST-ITO).

Download once (not committed; ~1.2 GB):

    mkdir -p checkpoints/afx-rep
    wget -O checkpoints/afx-rep/afx-rep.ckpt https://huggingface.co/csteinmetz1/afx-rep/resolve/main/afx-rep.ckpt
    wget -O checkpoints/afx-rep/config.yaml  https://huggingface.co/csteinmetz1/afx-rep/resolve/main/config.yaml
"""

from __future__ import annotations

import os

import torch

from toneheist._compat import import_st_ito_utils

DEFAULT_CKPT = os.path.join("checkpoints", "afx-rep", "afx-rep.ckpt")


def load_afx_rep(ckpt_path: str = DEFAULT_CKPT, use_gpu: bool | None = None):
    load_param_model = import_st_ito_utils().load_param_model

    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"AFx-Rep checkpoint not found: {ckpt_path} (see toneheist/embed.py)")
    if not os.path.isfile(os.path.join(os.path.dirname(ckpt_path), "config.yaml")):
        raise FileNotFoundError("config.yaml must sit next to afx-rep.ckpt")
    if use_gpu is None:
        use_gpu = torch.cuda.is_available()
    return load_param_model(ckpt_path, use_gpu=use_gpu)


def embed(audio: torch.Tensor, model, sample_rate: int) -> dict:
    """audio: (batch, channels, samples). Returns {'mid','side'}: (batch, 512), L2-normalized."""
    return import_st_ito_utils().get_param_embeds(audio, model, sample_rate)


def distance(a: dict, b: dict) -> torch.Tensor:
    """Cosine distance averaged over mid/side, as in ST-ITO."""
    d = [1 - torch.nn.functional.cosine_similarity(a[k], b[k], dim=-1) for k in ("mid", "side")]
    return torch.stack(d).mean(0)
