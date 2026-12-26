"""Offline checks: no model downloads, no GPU, no real captures."""
import json

import numpy as np
import pytest
from scipy.signal import fftconvolve

from toneheist import match
from toneheist.audio import SR, fit, load, save
from toneheist.cli import parse_args
from toneheist.segment import segment

RNG = np.random.default_rng(0)


def write_nam(path, gain):
    path.write_text(json.dumps({"version": "0.5.0", "architecture": "Linear", "sample_rate": SR,
                                "config": {"receptive_field": 1, "bias": False}, "weights": [gain]}))


class SpectrumModel:
    """Stands in for AFx-Rep: the 'embedding' is a coarse spectrum."""

    def describe(self, clips):
        clips = np.asarray(clips)
        frames = clips[:, :clips.shape[1] // 4096 * 4096].reshape(len(clips), -1, 4096)
        power = (np.abs(np.fft.rfft(frames)) ** 2).mean(1)
        e = np.log10(power[:, :2048].reshape(len(power), 64, -1).mean(2) + 1e-6)
        e -= e.mean(1, keepdims=True)
        return e / np.linalg.norm(e, axis=1, keepdims=True), e

    def distance(self, clips, reference):
        return 1 - self.describe(clips)[0] @ reference[0][0]


def test_fit_loops_short_and_picks_loudest():
    assert fit(np.arange(3.0), 7).tolist() == [0, 1, 2, 0, 1, 2, 0]
    x = np.r_[np.zeros(50), np.ones(10), np.zeros(50)]
    assert fit(x, 10).tolist() == [1] * 10


def test_audio_roundtrip(tmp_path):
    x = RNG.uniform(-0.5, 0.5, SR // 10).astype(np.float32)
    save(tmp_path / "x.wav", x)
    np.testing.assert_allclose(load(tmp_path / "x.wav"), x, atol=1e-6)


def test_exported_irs_reproduce_the_effect_chain():
    x = RNG.uniform(-0.1, 0.1, SR).astype(np.float32)
    irs = {None: None, "cab": np.exp(-np.arange(400) / 40).astype(np.float32)}
    for cab in irs:
        p = match.decode(RNG.uniform(0.2, 0.8, len(match.PARAMS)))
        want = match.effects(match.cabinet(x, irs[cab]), p)
        a, b = match.impulse_responses({"effects": p, "cab": cab}, irs)
        got = fftconvolve(fftconvolve(x, a), b)[:len(x)]
        assert np.sqrt(np.mean((got - want) ** 2) / np.mean(want ** 2)) < 0.01


def test_modernize_legacy_and_a2_layouts():
    def wavenet(size):
        return {"architecture": "WaveNet", "config": {"layers": [{"head_size": size, "head_bias": True}]}}

    a2 = {"architecture": "SlimmableContainer", "config": {"submodels": [
        {"max_value": 1.0, "model": wavenet(8)}, {"max_value": 0.5, "model": wavenet(3)}]}}
    head = {"out_channels": 8, "kernel_size": 1, "bias": True}
    assert match.modernize(wavenet(8))["config"]["layers"] == [{"head": head}]
    assert match.modernize(a2)["config"]["layers"] == [{"head": head}]


def test_segment_groups_returning_tone_and_ignores_silence():
    noise = RNG.normal(0, 0.1, 10 * SR)
    dark = np.convolve(noise, np.ones(64) / 8, "same")
    bright = np.diff(noise, prepend=0)
    x = np.concatenate([bright, np.zeros(10 * SR), dark, bright]).astype(np.float32)
    a, b = segment(x, SpectrumModel())
    assert len(a) == 2 and len(b) == 1
    np.testing.assert_allclose(b[0], (20, 30), atol=1.5)


def test_steal_and_export(tmp_path):
    write_nam(tmp_path / "ok.nam", 0.5)
    (tmp_path / "broken.nam").write_text("{}")
    x = RNG.normal(0, 0.1, 2 * SR).astype(np.float32)
    p = match.decode(np.full(len(match.PARAMS), 0.3))
    irs = {None: None}
    preset = match.steal(x, match.effects(x, p), sorted(tmp_path.glob("*.nam")), irs,
                         SpectrumModel(), "cpu", keep=1, iters=3)
    assert preset["capture"].name == "ok.nam"
    assert preset["distance"] < preset["amp_only_distance"]
    match.export(tmp_path / "A", preset, x, x, irs, "cpu")
    assert {f.name for f in (tmp_path / "A").iterdir()} == {
        "amp.nam", "cab_eq.wav", "delay_reverb.wav", "preview.wav", "reference.wav", "preset.json"}
    assert json.loads((tmp_path / "A" / "preset.json").read_text())["capture"] == "ok.nam"


def test_cli_assigns_dis_to_tones(tmp_path):
    write_nam(tmp_path / "x.nam", 1)
    di = tmp_path / "a=b.wav"
    di.touch()
    args = parse_args(["song.mp3", "--di", str(di), "--di", f"B={di}", "--captures", str(tmp_path)])
    assert args.dis == {None: str(di), "B": str(di)}
    with pytest.raises(SystemExit):
        parse_args(["song.mp3", "--di", str(di), "--captures", str(tmp_path / "none")])
