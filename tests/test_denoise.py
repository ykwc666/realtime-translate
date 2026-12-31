"""GTCRN MicDenoiser smoke (skip if model missing / disabled)."""
from __future__ import annotations

import numpy as np

from app import config
from app.denoise import MicDenoiser


def test_denoise_passthrough_when_disabled(monkeypatch):
    monkeypatch.setattr(config, "MIC_DENOISE", False)
    d = MicDenoiser()
    assert not d.enabled
    x = np.random.randn(1600).astype(np.float32) * 0.05
    y = d.process(x)
    assert y.shape == x.shape
    assert np.allclose(x, y)


def test_denoise_online_when_enabled(monkeypatch):
    if not config.GTCRN_MODEL.is_file():
        return
    monkeypatch.setattr(config, "MIC_DENOISE", True)
    d = MicDenoiser()
    assert d.enabled
    fr = 256
    total = 0
    for _ in range(8):
        x = np.random.randn(fr).astype(np.float32) * 0.05
        y = d.process(x)
        total += int(y.size)
    # after first empty frame, should emit audio
    assert total >= fr * 6


def test_denoise_auto_mode_bypasses_quiet_and_engages_on_noise(monkeypatch):
    if not config.GTCRN_MODEL.is_file():
        return
    monkeypatch.setattr(config, "MIC_DENOISE", False)
    monkeypatch.setattr(config, "MIC_DENOISE_MODE", "auto")
    d = MicDenoiser()
    assert d.enabled
    assert not d.active

    # 1) 安静麦克风（RMS ~0.0005）-> 保持直通，不烧 GTCRN
    quiet = np.random.default_rng(1).normal(0, 0.0005, 256 * 12).astype(np.float32)
    out_q = d.process(quiet)
    assert out_q.size == quiet.size
    assert not d.active
    assert d.frames_bypassed >= 10
    assert d.frames_denoised == 0

    # 2) 持续风扇噪声（RMS ~0.025）-> 自动迟滞切入 GTCRN 并显著压低噪声
    noisy = np.random.default_rng(2).normal(0, 0.025, 256 * 40).astype(np.float32)
    out_n = d.process(noisy)
    assert d.active
    assert d.frames_denoised > 0
    tail_rms = float(np.sqrt(np.mean(out_n[-256 * 10 :] ** 2)))
    assert tail_rms < 0.008, f"Expected GTCRN noise suppression, got rms={tail_rms:.4f}"
