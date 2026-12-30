"""Software AEC: verifies >=10dB ERLE on synthetic delayed echo."""
from __future__ import annotations

import numpy as np

from app.aec import SoftwareAec, measure_erle_db


def test_aec_cancels_delayed_echo() -> None:
    rng = np.random.default_rng(42)
    sr = 16000
    n = sr * 2  # 2 seconds
    far = (rng.standard_normal(n) * 0.25).astype(np.float32)

    # 合成简单房间回声脉冲响应（延迟 20 样本 + 多径衰减）
    echo_ir = np.zeros(64, dtype=np.float32)
    echo_ir[20] = 0.65
    echo_ir[31] = -0.22
    echo_ir[45] = 0.10
    mic_echo = np.convolve(far, echo_ir, mode="full")[:n].astype(np.float32)

    aec = SoftwareAec(sample_rate=sr, filter_len=128, mu=0.4)
    block = 1600
    cleaned_blocks = []
    for i in range(0, n, block):
        cleaned_blocks.append(
            aec.process_mic(mic_echo[i : i + block], reference=far[i : i + block])
        )
    cleaned = np.concatenate(cleaned_blocks)

    # 收敛后半段 ERLE 应 >= 10 dB
    erle_tail = measure_erle_db(mic_echo[sr:], cleaned[sr:])
    assert erle_tail >= 10.0, f"Expected ERLE >= 10dB, got {erle_tail:.2f}dB"


def test_aec_passthrough_without_reference() -> None:
    aec = SoftwareAec()
    mic = np.ones(160, dtype=np.float32) * 0.1
    out = aec.process_mic(mic)
    np.testing.assert_allclose(out, mic)
