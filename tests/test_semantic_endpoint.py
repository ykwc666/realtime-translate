"""SemanticTurnDetector & EndpointArbiter integration."""
from __future__ import annotations

from app import config
from app.endpoint_arbiter import ArbiterAction, EndpointArbiter
from app.semantic_endpoint import SemanticTurnDetector


def test_detector_zh_and_en_completeness() -> None:
    d = SemanticTurnDetector(fast_silence_sec=0.25, normal_silence_sec=0.45, hold_silence_sec=1.0)

    # 未完句
    for txt in ["我觉得这个方案", "因为延迟太高所以", "今天是星期", "We need to talk about", "I think we should"]:
        a = d.assess(txt)
        assert a.state == "incomplete", f"Expected incomplete for {txt!r}, got {a}"
        assert a.recommended_silence_sec >= 0.95

    # 高置信完整句
    for txt in ["好的", "没问题", "今天天气怎么样？", "你明天有空吗", "Sounds good", "Got it", "Let's wrap up today."]:
        a = d.assess(txt)
        assert a.state == "complete", f"Expected complete for {txt!r}, got {a}"
        assert a.recommended_silence_sec == 0.25


def test_arbiter_respects_semantic_flag(monkeypatch) -> None:
    arb = EndpointArbiter()

    # 默认关闭：普通未完连词仍立即 CUT（保持 V2 冻结行为）
    monkeypatch.setattr(config, "ENDPOINT_SEMANTIC_ENABLED", False)
    arb.reset()
    arb.on_vad_candidate(asr_seq=1, now=10.0)
    dec_off = arb.on_partial("我觉得这个方案", asr_seq=2, now=10.01)
    assert dec_off.action == ArbiterAction.CUT

    # 开启后：未完连词进入 WAIT_COMPLETION，补全后立即 CUT
    monkeypatch.setattr(config, "ENDPOINT_SEMANTIC_ENABLED", True)
    arb.reset()
    arb.on_vad_candidate(asr_seq=1, now=20.0)
    dec_hold = arb.on_partial("我觉得这个方案", asr_seq=2, now=20.01)
    assert dec_hold.action == ArbiterAction.WAIT_COMPLETION
    dec_done = arb.tick("我觉得这个方案挺好的。", asr_seq=3, now=20.2)
    assert dec_done.action == ArbiterAction.CUT


def test_whisper_log_mel_shape_and_smart_turn_onnx() -> None:
    import numpy as np
    from app.semantic_endpoint import extract_whisper_log_mel

    wav = np.zeros(16000 * 2, dtype=np.float32)
    feats = extract_whisper_log_mel(wav)
    assert feats.shape == (1, 80, 800)
    assert feats.dtype == np.float32
    assert np.isfinite(feats).all()

    d = SemanticTurnDetector(fast_silence_sec=0.25, normal_silence_sec=0.45, hold_silence_sec=1.0)
    if d.has_onnx_model():
        # 中性文本 + 音频 -> 走 Smart Turn ONNX 融合分支并返回 audio_prob
        ass = d.assess("We discussed the release schedule", audio=wav)
        assert ass.audio_prob is not None
        assert 0.0 <= ass.audio_prob <= 1.0
        assert ass.reason.startswith("smart_turn_")
        # 同一段音频再次调用命中缓存（infer_count 不涨）
        c1 = d._onnx_runner.infer_count
        ass2 = d.assess("We discussed the release schedule", audio=wav)
        assert ass2.audio_prob == ass.audio_prob
        assert d._onnx_runner.infer_count == c1
