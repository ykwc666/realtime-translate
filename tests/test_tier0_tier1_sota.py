"""Regression & unit tests for BabelLive Tier 0 + Tier 1 SOTA upgrades."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from app import config
from app.context_memory import DialogueMemory, Turn
from app.dual_track import RefineScheduler
from app.endpoint_arbiter import EndpointArbiter
from app.glossary import GlossaryStore
from app.meeting_copilot import MeetingCopilot, _turns_to_monolingual
from app.mt_llm import LlmUnavailableError, LocalLlamaTranslator, build_translation_messages
from app.subtitle import SubtitleWriter
from app.tts_play import TtsPlayer, TtsResult
from app.tts_queue import RefCountedMute, TtsQueue
from app.vad_stream import SpeechGatedAgc, _vad_is_speech_detected


def test_vad_is_speech_detected_calls_bound_method() -> None:
    class _MethodVadFalse:
        def is_speech_detected(self) -> bool:
            return False

    class _MethodVadTrue:
        def is_speech_detected(self) -> bool:
            return True

    class _BoolAttrVad:
        is_speech_detected = False

    assert _vad_is_speech_detected(_MethodVadFalse()) is False
    assert _vad_is_speech_detected(_MethodVadTrue()) is True
    assert _vad_is_speech_detected(_BoolAttrVad()) is False


def test_speech_gated_agc_boosts_quiet_speech_not_flat_noise() -> None:
    agc = SpeechGatedAgc(sample_rate=16000)
    sr = 16000
    t = np.arange(512, dtype=np.float32) / sr
    quiet_speech = 0.01 * np.sin(2 * np.pi * 440.0 * t).astype(np.float32)
    out = None
    for _ in range(10):
        out = agc.process(quiet_speech)
    rms_in = float(np.sqrt(np.mean(np.square(quiet_speech))))
    rms_out = float(np.sqrt(np.mean(np.square(out))))
    assert rms_out > rms_in * 3.0

    agc_noise = SpeechGatedAgc(sample_rate=16000)
    rng = np.random.default_rng(0)
    tiny_noise = (rng.standard_normal(512) * 0.0003).astype(np.float32)
    for _ in range(10):
        n_out = agc_noise.process(tiny_noise)
    assert float(np.sqrt(np.mean(np.square(n_out)))) < 0.001


def test_endpoint_arbiter_passes_force_src_lang(monkeypatch) -> None:
    monkeypatch.setattr(config, "ENDPOINT_SEMANTIC_ENABLED", True)
    arb = EndpointArbiter()
    incomplete, _win, reason = arb._is_incomplete("嗯", force_src_lang="en")
    assert incomplete is False
    assert reason == "en_non_latin_noise"


def test_ref_counted_mute_prevents_early_unmute() -> None:
    events: list[bool] = []
    rc = RefCountedMute(events.append)
    rc.acquire("mic")
    rc.acquire("loopback")
    rc.release("mic")
    assert events == [True]
    rc.release("loopback")
    assert events == [True, False]


def test_tts_player_owner_scoped_stop() -> None:
    player = TtsPlayer.__new__(TtsPlayer)
    player._stop = threading.Event()
    player._gen = 0
    player._persist_need_pcm = False
    player._persist_q = __import__("queue").Queue()
    player._persist_lock = threading.Lock()
    player._persist_leftover = np.zeros(0, dtype=np.float32)
    player._persist_play_done = threading.Event()
    player.last_play_timing = None
    player._active_owner = "loopback"

    player.stop(owner="mic")
    assert not player._stop.is_set()
    player.stop(owner="loopback")
    assert player._stop.is_set()


def test_tts_queue_caps_depth_drops_oldest() -> None:
    class _SlowTts:
        def __init__(self) -> None:
            self.gate = threading.Event()
            self.seen: list[str] = []

        def set_active_owner(self, owner: str | None) -> None:
            pass

        def stop(self, owner: str | None = None) -> None:
            pass

        def speak(self, text: str, lang: str, save_wav: bool = False):
            self.seen.append(text)
            self.gate.wait(timeout=1.0)
            return TtsResult(None, 1.0, "slow", audio=None, sample_rate=22050), 0.01

        def synthesize(self, text: str, lang: str, save_wav: bool = False):
            return TtsResult(None, 1.0, "slow", audio=None, sample_rate=22050)

    tts = _SlowTts()
    q = TtsQueue(tts, enabled=True, channel="mic", max_queue_depth=2)
    try:
        q.submit("m1", "zh", utt_id=1, seq=1, version=1)
        time.sleep(0.05)
        for i in range(2, 7):
            q.submit(f"m{i}", "zh", utt_id=1, seq=i, version=1)
        assert q.stats.dropped >= 2
        tts.gate.set()
        q.wait_idle(timeout=2.0)
    finally:
        tts.gate.set()
        q.close()


def test_subtitle_writer_lossless_control_and_sticky_done(tmp_path: Path) -> None:
    sw = SubtitleWriter(tmp_path / "sub.json", write_disk=False)
    try:
        sw.final_channel("me", "第一句", "draft1", src_lang="zh", tgt_lang="en", utt_id=1, provisional=True)
        for i in range(80):
            sw.refine_channel(1, "me", f"tok-{i}", src_lang="zh", tgt_lang="en", done=False)
        sw.refine_channel(1, "me", "FINAL REFINED", src_lang="zh", tgt_lang="en", done=True)
        sw.refine_channel(1, "me", "LATE STALE", src_lang="zh", tgt_lang="en", done=False)
        sw.final_channel("peer", "Hello", "你好", src_lang="en", tgt_lang="zh", utt_id=2, provisional=False)
        sw.set_ready("llm", "ready")

        deadline = time.time() + 2.0
        while time.time() < deadline:
            hist = sw.get_full_history()
            snap = json.loads(sw.get_snapshot_json())
            if len(hist) == 2 and (snap.get("ready") or {}).get("llm") == "ready":
                break
            time.sleep(0.01)

        hist = sw.get_full_history()
        assert len(hist) == 2
        assert hist[0]["tgt"] == "FINAL REFINED"
        assert hist[0]["provisional"] is False
        assert hist[1]["src"] == "Hello"
        snap = json.loads(sw.get_snapshot_json())
        assert snap["ready"]["llm"] == "ready"
    finally:
        sw.close()


def test_refine_scheduler_bounds_per_channel_and_pauses() -> None:
    sched = RefineScheduler(max_per_channel=2, staleness_sec=5.0)
    ran: list[str] = []
    dropped: list[str] = []
    try:
        sched.set_paused(True)
        for i in range(5):
            sched.submit("me", lambda idx=i: ran.append(f"me-{idx}"), on_drop=lambda idx=i: dropped.append(f"me-{idx}"))
        assert sched.dropped == 3
        assert dropped == ["me-0", "me-1", "me-2"]
        assert ran == []
        sched.set_paused(False)
        deadline = time.time() + 2.0
        while time.time() < deadline and len(ran) < 2:
            time.sleep(0.01)
        assert ran == ["me-3", "me-4"]
    finally:
        sched.close()


def test_dialogue_memory_prefix_stable_and_prompt_ordering() -> None:
    mem = DialogueMemory(max_turns=5, history_cap=50)
    for i in range(8):
        mem.add_turn(channel="me", src_lang="zh", tgt_lang="en", src=f"句{i}", tgt=f"s{i}")
    p1 = mem.recent_prefix_stable(block_size=8, keep_after_compact=2)
    assert len(p1) == 8
    assert p1[0].src == "句0"
    mem.add_turn(channel="me", src_lang="zh", tgt_lang="en", src="句8", tgt="s8")
    p2 = mem.recent_prefix_stable(block_size=8, keep_after_compact=2)
    assert [t.src for t in p2] == ["句7", "句8"]

    msgs = build_translation_messages(
        "检查延迟指标",
        "zh",
        "en",
        context_turns=p2,
        glossary_entries=[{"src": "延迟", "tgt": "latency"}],
        model_name="HY-MT1.5-1.8B-Q4_K_M.gguf",
    )
    content = msgs[0]["content"]
    assert content.index("句7 -> s7") < content.index("参考下面的翻译")


def test_local_llama_circuit_breaker_opens() -> None:
    tr = LocalLlamaTranslator.__new__(LocalLlamaTranslator)
    tr.model_path = Path("fake.gguf")
    tr._fail_times = __import__("collections").deque(maxlen=8)
    tr._circuit_open_until = 0.0
    tr._req_lock = threading.Lock()
    tr._ensure_loaded = MagicMock(side_effect=LlmUnavailableError("boom"))

    for _ in range(3):
        with pytest.raises(LlmUnavailableError, match="boom"):
            tr.chat_text([{"role": "user", "content": "hi"}])
    with pytest.raises(LlmUnavailableError, match="熔断"):
        tr.chat_text([{"role": "user", "content": "hi"}])


def test_copilot_monolingual_and_schema(tmp_path: Path) -> None:
    mem = DialogueMemory(max_turns=10)
    mem.add_turn(channel="me", src_lang="zh", tgt_lang="en", src="我想查余额", tgt="I want to check my balance")
    mem.add_turn(channel="peer", src_lang="en", tgt_lang="zh", src="Sure, one second", tgt="好的，请稍等")
    zh_only = _turns_to_monolingual(mem.recent(), "zh")
    en_only = _turns_to_monolingual(mem.recent(), "en")
    assert "我想查余额" in zh_only and "check my balance" not in zh_only
    assert "Sure, one second" in en_only and "好的，请稍等" not in en_only

    seen_rf: list[dict] = []
    paused_events: list[bool] = []
    fake_llm = MagicMock()
    fake_llm.model_path = "Qwen3.5-0.8B-Q4_K_M.gguf"

    def _chat(messages, **kwargs):
        seen_rf.append(kwargs.get("response_format"))
        return '{"summary":"摘要","key_points":["要点1"],"open_questions":[]}'

    fake_llm.chat_text = _chat
    gs = GlossaryStore(path=tmp_path / "g.json")
    cp = MeetingCopilot(mem, gs, llm_client=fake_llm, pause_refine_cb=paused_events.append)
    res = cp.summarize_recent(window_sec=120)
    assert res["used_llm"] is True
    assert seen_rf and seen_rf[0]["type"] == "json_schema"
    assert paused_events == [True, False]


def test_dual_track_engine_preroll_captures_onset_chunks(monkeypatch) -> None:
    from unittest.mock import MagicMock

    from app.audio_buf import AudioBuffer
    from app.dual_track import DualTrackEngine, DualTrackStats
    from app.stable_prefix import StablePrefixTracker

    monkeypatch.setattr(config, "ENGINE_PREROLL_SEC", 0.50)
    monkeypatch.setattr(config, "ENDPOINT_SEMANTIC_ENABLED", False)
    monkeypatch.setattr(config, "VAD_EMPTY_ABORT_SEC", 0.0)
    monkeypatch.setattr(config, "VAD_MAX_UTT_SEC", 0.0)
    monkeypatch.setattr(config, "PARTIAL_INTERVAL_SEC", 99.0)

    eng = DualTrackEngine.__new__(DualTrackEngine)
    eng.asr = MagicMock(is_true_streaming=True)
    eng.translator = MagicMock()
    eng.tts = None
    eng.play = False
    eng.force_src_lang = "zh"
    eng.label = "mic"
    eng.channel = "me"
    eng.endpoint = MagicMock()
    eng.endpoint.in_speech = False
    eng.endpoint.feed.return_value = None
    eng.tracker = StablePrefixTracker(agree_needed=2, min_commit_chars=2)
    eng._lock = threading.Lock()
    eng._partial_busy = False
    eng._last_partial_text = ""
    eng._pending_src = ""
    eng._pending_since = 0.0
    eng._translated_src = ""
    eng._utt_id = 0
    eng._asr_seq = 0
    eng._tts_seq = 0
    eng._tts_version = 0
    eng._asr_state = MagicMock()
    eng.buf = AudioBuffer()
    eng._pre_buf = __import__("collections").deque()
    eng._pre_samples = 0
    eng.arbiter = MagicMock()
    eng.tts_q = MagicMock(enabled=False)
    eng._utt_stats = {}
    eng._utt_speech_end = {}
    eng.spec_counters = {}
    eng._draft_mt = None
    eng._probe_reset = MagicMock()
    eng.stats = DualTrackStats()
    eng.reset_utt()

    # 空闲阶段喂 3 块（每块 1600 采样 = 0.1s），分别标记为 1/2/3
    for val in (0.1, 0.2, 0.3):
        eng.feed_chunk(np.full(1600, val, dtype=np.float32), allow_async_partial=False)
    assert eng.buf.size == 0
    assert eng._pre_samples == 4800

    # 第 4 块开口：endpoint.in_speech 转为 True
    eng.endpoint.in_speech = True
    eng.feed_chunk(np.full(1600, 0.4, dtype=np.float32), allow_async_partial=False)
    arr = eng.buf.asarray()
    assert arr.size == 6400
    assert np.isclose(arr[0], 0.1)
    assert np.isclose(arr[1600], 0.2)
    assert np.isclose(arr[3200], 0.3)
    assert np.isclose(arr[4800], 0.4)

    eng.reset_utt()
    assert eng._pre_samples == 0
    assert len(eng._pre_buf) == 0


def test_asr_dual_track_selects_online_en_and_norm() -> None:
    from app.asr_stream import StreamingAsr, _norm_online_text

    asr = StreamingAsr.__new__(StreamingAsr)
    asr.online = object()
    asr.online_en = object()
    rec_en, is_zf_en = asr._select_online("en")
    rec_zh, is_zf_zh = asr._select_online("zh")
    assert rec_en is asr.online_en and is_zf_en is True
    assert rec_zh is asr.online and is_zf_zh is False
    assert _norm_online_text("  I WOULD  LIKE A COFFEE ", True) == "i would like a coffee"
    assert _norm_online_text("你好", False) == "你好"


def test_dual_track_passes_force_src_lang_to_asr() -> None:
    from unittest.mock import MagicMock

    from app.asr_stream import AsrResult
    from app.audio_buf import AudioBuffer
    from app.dual_track import DualTrackEngine, DualTrackStats
    from app.stable_prefix import StablePrefixTracker

    seen_langs: list[str | None] = []
    asr = MagicMock(is_true_streaming=True)
    asr.feed_stream = lambda new_audio, state, *, lang=None: (
        seen_langs.append(lang),
        AsrResult("hello there", 1.0, len(new_audio)),
    )[1]

    eng = DualTrackEngine.__new__(DualTrackEngine)
    eng.asr = asr
    eng.force_src_lang = "en"
    eng._asr_state = MagicMock()
    eng.stats = DualTrackStats()
    eng.utt_t0 = time.perf_counter()
    eng._utt_announced = True
    eng._last_partial_text = ""
    eng._unchanged_partials = 0
    eng._loop_hits = 0
    eng._asr_loop = False
    eng._holding_cut = False
    eng._lock = threading.Lock()
    eng.tracker = StablePrefixTracker(agree_needed=2, min_commit_chars=2)
    eng.subtitle_writer = None
    eng.event_bus = None
    eng.channel = "peer"
    eng._draft_mt = None
    eng.buf = AudioBuffer()
    eng._announce_utt = MagicMock()

    eng._run_partial(None, np.zeros(1600, dtype=np.float32), seq=1)
    assert seen_langs == ["en"]


def test_asr_prefers_parakeet_tdt_for_en_2pass(monkeypatch) -> None:
    from app.asr_stream import StreamingAsr

    asr = StreamingAsr.__new__(StreamingAsr)
    asr.recognizer = object()
    asr._real_sensevoice_loaded = True
    asr._recognizers_by_lang = {}
    asr._lang_rec_lock = threading.Lock()
    fake_parakeet = object()
    asr._try_load_parakeet_en_offline = lambda: fake_parakeet

    monkeypatch.setattr(config, "ASR_EXPLICIT_LANG_2PASS", True)
    got = asr._get_offline_recognizer("en")
    assert got is fake_parakeet
    # 缓存命中且无 lang 时回退默认 recognizer
    assert asr._get_offline_recognizer("en") is fake_parakeet
    assert asr._get_offline_recognizer(None) is asr.recognizer
