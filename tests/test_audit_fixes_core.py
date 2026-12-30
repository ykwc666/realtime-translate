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


def _make_hybrid_test_engine(tmp_path: Path, translator, *, force_src_lang: str = "zh"):
    from unittest.mock import MagicMock

    from app.asr_stream import AsrResult
    from app.dual_track import DualTrackStats
    from app.event_bus import EventBus
    from app.stable_prefix import StablePrefixTracker

    bus = EventBus()
    sw = SubtitleWriter(tmp_path / "sub.json", write_disk=False, event_bus=bus)
    eng = DualTrackEngine.__new__(DualTrackEngine)
    eng.asr = MagicMock()
    eng.asr.is_true_streaming = False
    eng.asr._2pass = False
    eng.asr.finalize_stream_pair = lambda audio, state: (
        AsrResult(text="placeholder", ms=1.0, audio_samples=len(audio)),
        None,
        AsrResult(text="placeholder", ms=1.0, audio_samples=len(audio)),
    )
    eng.translator = translator
    eng.tts = None
    eng.play = False
    eng.force_src_lang = force_src_lang
    eng.label = "mic" if force_src_lang == "zh" else "loopback"
    eng.channel = "peer" if force_src_lang == "en" else "me"
    eng.on_utt_final = None
    eng._mic_probe = None
    eng.subtitle_writer = sw
    eng.event_bus = bus
    eng._draft_mt = None
    eng.endpoint = MagicMock()
    eng.tracker = StablePrefixTracker(agree_needed=2, min_commit_chars=2)
    eng._lock = __import__("threading").Lock()
    eng._partial_busy = False
    eng._last_partial_text = ""
    eng._pending_src = ""
    eng._pending_since = 0.0
    eng._translated_src = ""
    eng._utt_id = 1
    eng._asr_seq = 0
    eng._tts_seq = 0
    eng._tts_version = 0
    eng._asr_state = MagicMock()
    eng.buf = MagicMock()
    eng.buf.size = 16000
    eng.buf.asarray.return_value = np.zeros(16000, dtype=np.float32)
    eng.arbiter = MagicMock()
    eng.tts_q = MagicMock()
    eng.tts_q.enabled = False
    eng.tts_q.stats = MagicMock(synth_ms=[], dropped=0)
    eng._utt_stats = {}
    eng._utt_speech_end = {}
    eng.spec_counters = {}
    eng.in_speech = True
    eng.audio_sec = 1.0
    eng.utt_t0 = time.perf_counter()
    eng.mt_ms_sum = 0.0
    eng.tts_ms_sum = 0.0
    eng.translated_bits = []
    eng.tgt_lang = "en" if force_src_lang == "zh" else "zh"
    eng._unchanged_partials = 0
    eng._utt_announced = True
    eng._forced_truncation = False
    eng._pending_refine_specs = []
    eng._last_final_provisional = False
    eng._holding_cut = False
    eng._hold_t0 = 0.0
    eng._asr_loop = False
    eng._loop_hits = 0
    eng._cut_ready = None
    eng._spec = None
    eng._spec_starts_utt = 0
    eng._engine_silence_sec = 0.0
    eng._probe_open_peak = None
    eng._probe_open_rms = None
    eng._probe_open_prob = None
    eng._probe_emit_path = None
    eng._probe_cut_reason = "vad_endpoint"
    eng._probe_reset = MagicMock()
    eng._probe_finalize = MagicMock()
    eng.stats = DualTrackStats()
    return eng, sw, bus


def test_async_hybrid_refine_fires_after_final_channel(tmp_path: Path, monkeypatch) -> None:
    from app.asr_stream import AsrResult
    from app.translate import Translator
    from app.vad_stream import SpeechSegment

    monkeypatch.setattr(config, "MT_HYBRID_ASYNC_REFINE", True)
    monkeypatch.setattr(config, "MT_SMART_ROUTE_SIMPLE", True)
    monkeypatch.setattr(config, "ASR_PUNCT_DISPLAY", True)
    monkeypatch.setattr(config, "FINALIZE_WAIT_TTS", False)
    monkeypatch.setattr(config, "VAD_MIN_UTT_SEC", 0.0)
    monkeypatch.setattr(
        "app.punct.add_punctuation",
        lambda txt: (time.sleep(0.15) or (txt + "。", 150.0)),
    )

    tr = Translator.__new__(Translator)
    tr.engine = "hybrid"
    tr.memory = None
    tr.glossary = None
    tr._translate_ct2_or_tf = lambda txt, s, t: ("draft text", "draft text", False)
    tr.refine_with_llm = lambda txt, s, t, channel="me", on_token=None: (
        on_token("Refined ") if on_token else None,
        on_token("translation.") if on_token else None,
        "Refined translation.",
    )[2]

    eng, sw, _bus = _make_hybrid_test_engine(tmp_path, tr, force_src_lang="zh")
    try:
        eng.asr.finalize_stream_pair = lambda audio, state: (
            AsrResult(text="这个方案的延迟指标怎么优化", ms=1.0, audio_samples=len(audio)),
            None,
            AsrResult(text="这个方案的延迟指标怎么优化", ms=1.0, audio_samples=len(audio)),
        )
        seg = SpeechSegment(audio=np.zeros(16000, dtype=np.float32), start_sample=0, end_sample=16000)
        eng._finalize_utt(seg)

        deadline = time.time() + 2.0
        entry = {}
        while time.time() < deadline:
            hist = sw.get_full_history()
            if hist and hist[-1].get("tgt") == "Refined translation." and hist[-1].get("provisional") is False:
                entry = hist[-1]
                break
            time.sleep(0.01)
        assert entry.get("tgt") == "Refined translation."
        assert entry.get("provisional") is False
    finally:
        sw.close()


def test_async_hybrid_multi_clause_joins_all_refined_clauses(tmp_path: Path, monkeypatch) -> None:
    from app.asr_stream import AsrResult
    from app.translate import Translator
    from app.vad_stream import SpeechSegment

    monkeypatch.setattr(config, "MT_HYBRID_ASYNC_REFINE", True)
    monkeypatch.setattr(config, "MT_SMART_ROUTE_SIMPLE", False)
    monkeypatch.setattr(config, "ASR_PUNCT_DISPLAY", False)
    monkeypatch.setattr(config, "FINALIZE_WAIT_TTS", False)
    monkeypatch.setattr(config, "VAD_MIN_UTT_SEC", 0.0)

    mapping = {
        "我们要先确认接口延迟。": ("draft1", "First sentence refined."),
        "然后再看并发吞吐量。": ("draft2", "Second sentence refined."),
        "我们要先确认接口延迟。然后再看并发吞吐量。": (
            "draft1 draft2",
            "First sentence refined. Second sentence refined.",
        ),
    }
    llm_calls: list[str] = []
    tr = Translator.__new__(Translator)
    tr.engine = "hybrid"
    tr.memory = None
    tr.glossary = None
    tr._translate_ct2_or_tf = lambda txt, s, t: (mapping[txt][0], mapping[txt][0], False)
    tr.refine_with_llm = lambda txt, s, t, channel="me", on_token=None: (
        llm_calls.append(txt),
        on_token(mapping[txt][1]) if on_token else None,
        mapping[txt][1],
    )[2]

    eng, sw, _bus = _make_hybrid_test_engine(tmp_path, tr, force_src_lang="zh")
    try:
        full_src = "我们要先确认接口延迟。然后再看并发吞吐量。"
        eng.asr.finalize_stream_pair = lambda audio, state: (
            AsrResult(text=full_src, ms=1.0, audio_samples=len(audio)),
            None,
            AsrResult(text=full_src, ms=1.0, audio_samples=len(audio)),
        )
        seg = SpeechSegment(audio=np.zeros(16000, dtype=np.float32), start_sample=0, end_sample=16000)
        eng._finalize_utt(seg)

        deadline = time.time() + 2.0
        entry = {}
        expected = "First sentence refined. Second sentence refined."
        while time.time() < deadline:
            hist = sw.get_full_history()
            if hist and hist[-1].get("provisional") is False and hist[-1].get("tgt") == expected:
                entry = hist[-1]
                break
            time.sleep(0.01)
        assert entry.get("tgt") == expected
        assert entry.get("provisional") is False
        assert llm_calls == [full_src]  # 整句合并单次 LLM 精修，不再 2x 重复 prefill
    finally:
        sw.close()


def test_async_hybrid_respects_smart_route_simple(tmp_path: Path, monkeypatch) -> None:
    from app.asr_stream import AsrResult
    from app.context_memory import DialogueMemory
    from app.translate import Translator
    from app.vad_stream import SpeechSegment

    monkeypatch.setattr(config, "MT_HYBRID_ASYNC_REFINE", True)
    monkeypatch.setattr(config, "MT_SMART_ROUTE_SIMPLE", True)
    monkeypatch.setattr(config, "ASR_PUNCT_DISPLAY", False)
    monkeypatch.setattr(config, "FINALIZE_WAIT_TTS", False)
    monkeypatch.setattr(config, "VAD_MIN_UTT_SEC", 0.0)

    mem = DialogueMemory(max_turns=10)
    calls: list[str] = []
    tr = Translator.__new__(Translator)
    tr.engine = "hybrid"
    tr.memory = mem
    tr.glossary = None
    tr._translate_ct2_or_tf = lambda txt, s, t: ("Okay.", "Okay.", True)
    tr.refine_with_llm = lambda txt, s, t, channel="me", on_token=None: (calls.append(txt) or "LLM")

    eng, sw, _bus = _make_hybrid_test_engine(tmp_path, tr, force_src_lang="zh")
    try:
        eng.asr.finalize_stream_pair = lambda audio, state: (
            AsrResult(text="好的", ms=1.0, audio_samples=len(audio)),
            None,
            AsrResult(text="好的", ms=1.0, audio_samples=len(audio)),
        )
        seg = SpeechSegment(audio=np.zeros(16000, dtype=np.float32), start_sample=0, end_sample=16000)
        eng._finalize_utt(seg)
        time.sleep(0.1)
        hist = sw.get_full_history()
        assert calls == []
        assert len(hist) == 1
        assert hist[0].get("tgt") == "Okay."
        assert not hist[0].get("provisional", False)
        assert len(mem.recent()) == 1
        assert mem.recent()[0].src == "好的"
    finally:
        sw.close()


def test_llm_sse_stream_decodes_utf8_without_charset_header() -> None:
    import json as _json
    from unittest.mock import MagicMock

    from app.mt_llm import LlmMtConfig, LlmTranslator

    fake_resp = MagicMock()
    fake_resp.status_code = 200
    fake_resp.encoding = "ISO-8859-1"
    line1 = ("data: " + _json.dumps({"choices": [{"delta": {"content": "你好，"}}]}, ensure_ascii=False)).encode("utf-8")
    line2 = ("data: " + _json.dumps({"choices": [{"delta": {"content": "联名账户"}}]}, ensure_ascii=False)).encode("utf-8")
    fake_resp.iter_lines = lambda decode_unicode=False: (
        [line1, line2, b"data: [DONE]"]
        if not decode_unicode
        else [line1.decode("latin-1"), line2.decode("latin-1"), "data: [DONE]"]
    )
    fake_resp.close = MagicMock()

    cli = LlmTranslator(LlmMtConfig(base_url="http://127.0.0.1:9999/v1", model="HY-MT1.5-1.8B-Q4_K_M.gguf"))
    cli._session.post = MagicMock(return_value=fake_resp)
    tokens: list[str] = []
    out = cli.chat_text([{"role": "user", "content": "hi"}], stream=True, on_token=tokens.append)
    assert out == "你好，联名账户"
    assert "".join(tokens) == "你好，联名账户"


def test_build_translation_messages_caps_long_context() -> None:
    from app.context_memory import Turn
    from app.mt_llm import build_translation_messages

    long_turns = [
        Turn(channel="peer", src_lang="en", tgt_lang="zh", src="A" * 500, tgt="甲" * 500)
        for _ in range(5)
    ]
    msgs = build_translation_messages(
        "hello", "en", "zh", context_turns=long_turns, model_name="HY-MT1.5-1.8B-Q4_K_M.gguf"
    )
    assert len(msgs) == 1
    assert len(msgs[0]["content"]) < 900


def test_semantic_turn_en_ignores_cjk_filler_noise() -> None:
    from app.semantic_endpoint import SemanticTurnDetector

    td = SemanticTurnDetector()
    res = td.assess("嗯", force_src_lang="en")
    assert res.state == "uncertain"
    assert res.reason == "en_non_latin_noise"


def test_dedupe_display_punct_cleans_mixed_ascii_cjk() -> None:
    from app.asr_obs import dedupe_display_punct

    assert dedupe_display_punct("Hello ,，world .。") == "Hello,world."
    assert dedupe_display_punct("What?？") == "What?"
