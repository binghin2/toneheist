"""AFx-Rep audio-effect embedding.

The network is the Cnn14 from st-ito (https://github.com/csteinmetz1/st-ito, Apache-2.0,
st_ito/models/panns.py), itself adapted from audioset_tagging_cnn (MIT). It is copied and
reduced to inference on mono input because st-ito is not on PyPI and pulls in CLAP, wandb, etc.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from torchlibrosa.stft import LogmelFilterBank, Spectrogram

from .audio import SR

REPO, REVISION = "csteinmetz1/afx-rep", "6582cb5414094146759319819a4242967ecc7e39"

SPECTRUM_WEIGHT = 0.01  # per dB of RMS spectral error


class ConvBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1, bias=False)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.bn2 = nn.BatchNorm2d(cout)

    def forward(self, x):
        return F.relu(self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x))))))


class AFxRep(nn.Module):
    def __init__(self):
        super().__init__()
        self.spectrogram_extractor = Spectrogram(2048, 1024, 2048)
        self.logmel_extractor = LogmelFilterBank(
            sr=SR, n_fft=2048, n_mels=128, fmin=20, fmax=20000, ref=1.0, amin=1e-10, top_db=None)
        widths = [1, 64, 128, 256, 512, 1024, 2048]
        for i in range(6):
            self.add_module(f"conv_block{i + 1}", ConvBlock(widths[i], widths[i + 1]))
        self.fc_mid = nn.Linear(2048, 512)

    @classmethod
    def pretrained(cls, device):
        ckpt = torch.load(hf_hub_download(REPO, "afx-rep.ckpt", revision=REVISION),
                          map_location="cpu", weights_only=True, mmap=True)
        model = cls()
        state = {k.removeprefix("encoder."): v for k, v in ckpt["state_dict"].items()
                 if k.startswith("encoder.")}
        missing = model.load_state_dict(state, strict=False).missing_keys
        assert not missing, missing  # bn0 and fc_side are unused here
        return model.eval().to(device)

    def forward(self, x):
        """Waveforms (batch, samples) -> embedding, time-averaged log-mel spectrum in dB."""
        logmel = self.logmel_extractor(self.spectrogram_extractor(x))
        x = (logmel.clamp(-80, 40) + 80) / 60 - 1
        for i in range(1, 7):
            x = getattr(self, f"conv_block{i}")(x)
            if i < 6:
                x = F.avg_pool2d(x, 2)
        x = x.mean(3)
        return self.fc_mid(x.amax(2) + x.mean(2)), logmel.clamp(min=-60).mean((1, 2))

    @torch.inference_mode()
    def describe(self, clips, batch=16):
        """(clips, samples) -> unit-norm embeddings, level-free spectra. Both level-invariant."""
        embeddings, spectra = [], []
        for i in range(0, len(clips), batch):
            x = torch.as_tensor(np.asarray(clips[i:i + batch]), dtype=torch.float32,
                                device=self.fc_mid.weight.device)
            x = x / x.abs().amax(1, keepdim=True).clamp(min=1e-8)
            e, m = self(x)
            embeddings.append(F.normalize(e, dim=1).cpu())
            spectra.append((m - m.mean(1, keepdim=True)).cpu())
        return torch.cat(embeddings).numpy(), torch.cat(spectra).numpy()

    def distance(self, clips, reference):
        """Distance of each clip to a one-clip describe() result; 0 is identical."""
        e, m = self.describe(clips)
        e_ref, m_ref = reference
        return 1 - e @ e_ref[0] + SPECTRUM_WEIGHT * np.sqrt(((m - m_ref) ** 2).mean(1))
