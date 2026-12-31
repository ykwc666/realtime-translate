"""Wave 1 性能与并发修复回归测试：Smart Turn 缓存、KV-Cache 前缀稳定性、草稿精确复用、调度器线程安全。"""
from __future__ import annotations

import threading
import time

import numpy as np

from app.context_memory import DialogueMemory
from app.dual_track import get_refine_scheduler
from app.mt_llm import _cap_context_turns
from app.semantic_endpoint import SemanticTurnDetector
from app.stream_mt import StreamingDraftTranslator


def test_smart_turn_singleton_and_growing_silence_cache_hit() -> None:
    d1 = SemanticTurnDetector()
    d2 = SemanticTurnDetector()
    assert d1._onnx_runner is d2._onnx_runner
    if not d1.has_onnx_model():
        return

    rng = np.random.default_rng(7)
    speech = (rng.normal(0, 0.08, 16000)).astype(np.float32)
    base_count = d1._onnx_runner.infer_count

    # 模拟停顿期间连续追加 5 个 100ms 静音块：缓存应 100% 命中，仅执行 1 次 ONNX 推理
    probs = []
    for k in range(1, 6):
        wav = np.concatenate([speech, np.zeros(1600 * k, dtype=np.float32)])
        ass = d1.assess("neutral partial text", audio=wav)
        probs.append(ass.audio_prob)

    assert d1._onnx_runner.infer_count == base_count + 1
    assert len(set(probs)) == 1


def test_kv_cache_prefix_stays_byte_identical_across_turns() -> None:
    mem = DialogueMemory(max_turns=8)
    # 连续添加 6 轮较长的中英双语对话（超过旧的 650 字符限制）
    prefixes = []
    for i in range(6):
        mem.add_turn(
            channel="peer" if i % 2 else "me",
            src_lang="en" if i % 2 else "zh",
            tgt_lang="zh" if i % 2 else "en",
            src=f"Turn {i} discussing latency optimization and KV-cache prefix reuse on Ryzen CPU.",
            tgt=f"第{i}轮讨论在锐龙CPU上的延迟优化与KV缓存前缀复用策略。",
        )
        capped = _cap_context_turns(mem.recent_prefix_stable(block_size=8, keep_after_compact=2))
        prefixes.append(capped)

    # 第 1 轮到第 6 轮的头部前缀必须严格保持不变（第 0 轮不被提前弹出破坏 KV-Cache！）
    assert prefixes[0][0] == prefixes[3][0] == prefixes[5][0]
    assert len(prefixes[5]) == 6


def test_draft_to_final_exact_hit_cache() -> None:
    class _CountingTr:
        def __init__(self) -> None:
            self.calls = 0

        def _translate_ct2_or_tf(self, text: str, src: str, tgt: str):
            self.calls += 1
            return f"EN:{text}", f"EN:{text}", False

    tr = _CountingTr()
    st = StreamingDraftTranslator(
        tr, event_bus=None, channel="me", min_interval_sec=0.01, min_chars=2, min_delta_chars=1
    )
    assert st.offer("今天我们讨论架构", src_lang="zh", utt_id=42) is True
    time.sleep(0.08)
    assert tr.calls == 1
    # 即使 _finalize_utt 先调用 reset(-1)，同 utt_id 精确缓存仍应可供 0ms 复用
    st.reset(-1)
    hit = st.lookup_cached_draft(42, "今天我们讨论架构", "zh")
    assert hit == ("EN:今天我们讨论架构", "EN:今天我们讨论架构", False)
    assert st.lookup_cached_draft(43, "今天我们讨论架构", "zh") is None


def test_get_refine_scheduler_thread_safe_singleton() -> None:
    class _DummyTr:
        pass

    tr = _DummyTr()
    got: list = []
    barrier = threading.Barrier(8)

    def _w() -> None:
        barrier.wait()
        got.append(get_refine_scheduler(tr))

    threads = [threading.Thread(target=_w) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len({id(x) for x in got}) == 1
    got[0].close()
