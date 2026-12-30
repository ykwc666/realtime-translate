"""Regression tests for ruthless code audit Batch A fixes."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest

from app import config
from app.aec import SoftwareAec
from app.dual_track import DualTrackEngine
from app.session_record import SessionRecorder
from app.settings import PipelineConfig
from app.subtitle import SubtitleWriter
from app.tts_play import TtsResult
from app.tts_queue import TtsQueue


class _DummyTts:
    def speak(self, text: str, lang: str, save_wav: bool = False):
        return TtsResult(path=None, ms=1.0, voice="dummy", audio=None, sample_rate=22050), 0.05


def test_loopback_mute_fires_even_when_tts_mute_mic_false(monkeypatch) -> None:
    monkeypatch.setattr(config, "TTS_MUTE_MIC", False)
    monkeypatch.setattr(config, "LOOPBACK_MUTE_ON_TTS", True)
    monkeypatch.setattr(config, "PLAYBACK_MUTE_PAD_SEC", 0.0)
    mic_events: list[bool] = []
    lb_events: list[bool] = []
    q = TtsQueue(
        _DummyTts(),
        mute_cb=mic_events.append,
        loopback_mute_cb=lb_events.append,
        enabled=True,
    )
    q.submit("hello", "en", utt_id=1, seq=1, version=1)
    q.wait_idle(timeout=3.0)
    assert mic_events == []
    assert lb_events == [True, False]


def test_aec_feed_reference_lock_free_resample() -> None:
    aec = SoftwareAec(sample_rate=16000, filter_len=64, mu=0.2)
    ref_22k = np.ones(2205, dtype=np.float32) * 0.2
    aec.feed_reference(ref_22k, sample_rate=22050)
    mic = np.ones(1600, dtype=np.float32) * 0.1
    out = aec.process_mic(mic)
    assert out.shape == (1600,)


def test_pipeline_config_parses_llm_fields_and_fails_fast(tmp_path: Path) -> None:
    cfg = PipelineConfig.from_yaml("local_hymt_hybrid")
    assert cfg.MT_SMART_ROUTE_SIMPLE is True
    assert cfg.MT_LOCAL_GGUF_PATH.endswith("HY-MT1.5-1.8B-Q4_K_M.gguf")

    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("UNKNOWN_TYPO_KEY: 123\n", encoding="utf-8")
    with pytest.raises(ValueError, match="UNKNOWN_TYPO_KEY"):
        PipelineConfig.from_yaml(bad_yaml)


def test_reset_utt_passes_minus_one_to_draft_mt() -> None:
    from unittest.mock import MagicMock

    eng = DualTrackEngine.__new__(DualTrackEngine)
    eng.buf = MagicMock()
    eng.tracker = MagicMock()
    eng.arbiter = MagicMock()
    eng._probe_reset = MagicMock()
    seen: list[int] = []
    eng._draft_mt = MagicMock(reset=seen.append)
    eng._utt_id = 7
    eng.reset_utt()
    assert seen == [-1]


def test_subtitle_writer_in_place_refine(tmp_path: Path) -> None:
    w = SubtitleWriter(tmp_path / "s.json", write_disk=False)
    try:
        w.final_channel("me", "你好", "hi draft", src_lang="zh", tgt_lang="en", utt_id=42, provisional=True)
        w.refine_channel(42, "me", "Hello there!", src_lang="zh", tgt_lang="en", done=True)
        deadline = time.time() + 2.0
        data: dict = {}
        while time.time() < deadline:
            data = json.loads(w.get_snapshot_json())
            if (data.get("last") or {}).get("tgt") == "Hello there!":
                break
            time.sleep(0.01)
        assert data["state"] == "final"
        assert data["last"]["tgt"] == "Hello there!"
        assert data["last"]["provisional"] is False
        assert data["last"]["en"] == "Hello there!"
    finally:
        w.close()


def test_session_recorder_duplex_no_unbounded_pending(tmp_path: Path) -> None:
    sess = tmp_path / "long_sess"
    rec = SessionRecorder(session_dir=sess, mode="duplex", sample_rate=16000)
    chunk = np.zeros(1600, dtype=np.float32)
    # 模拟对端静音 50 块不写入：mic 必须直接流式落盘无待处理堆积
    for _ in range(50):
        rec.write_chunk(chunk)
    assert not hasattr(rec, "_mic_pending")
    rec.close()
    assert (sess / "mic_raw.wav").is_file()
    assert (sess / "peer_raw.wav").is_file()
