"""StreamingDraftTranslator: debounced, coalesced, visual-only, discards stale."""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace

from app import config
from app.event_bus import DraftMtEvent, EventBus
from app.stream_mt import StreamingDraftTranslator


class _SlowDraftTr:
    def __init__(self, delay: float = 0.05) -> None:
        self.delay = delay
        self.calls: list[str] = []
        self._lock = threading.Lock()

    def _translate_ct2_or_tf(self, text: str, src: str, tgt: str):
        time.sleep(self.delay)
        with self._lock:
            self.calls.append(text)
        return f"DRAFT:{text}", f"DRAFT:{text}", False


def test_stream_draft_mt_emits_and_discards_stale(monkeypatch) -> None:
    monkeypatch.setattr(config, "STREAM_DRAFT_MT_ENABLED", True)
    bus = EventBus()
    events: list[DraftMtEvent] = []
    bus.subscribe(events.append, event_types=(DraftMtEvent,))

    tr = _SlowDraftTr(delay=0.05)
    st = StreamingDraftTranslator(
        tr, event_bus=bus, channel="me", min_interval_sec=0.05, min_chars=3, min_delta_chars=2
    )

    assert st.offer("你", src_lang="zh", utt_id=1) is False
    assert st.offer("今天天气", src_lang="zh", utt_id=1) is True
    # 立即连续提交：应被防抖忽略
    assert st.offer("今天天气怎么", src_lang="zh", utt_id=1) is False
    time.sleep(0.12)
    assert len(events) == 1
    assert events[0].draft_tgt == "DRAFT:今天天气"

    # 切到新 utt 后立即 reset -> 在途旧稿不得发布
    st2 = StreamingDraftTranslator(
        _SlowDraftTr(delay=0.12),
        event_bus=bus,
        channel="me",
        min_interval_sec=0.01,
        min_chars=3,
        min_delta_chars=1,
    )
    events.clear()
    assert st2.offer("旧句内容很长", src_lang="zh", utt_id=10) is True
    time.sleep(0.02)
    st2.reset(utt_id=11)
    time.sleep(0.20)
    assert events == []
    assert isinstance(SimpleNamespace(), object)


def test_local_agreement_2_locks_prefix_and_reduces_flicker() -> None:
    from app.stream_mt import LocalAgreementPolicy

    pol = LocalAgreementPolicy(n=2)
    # Step 1: 第一次假设，尚未有 2 次一致 -> committed 为空
    r1 = pol.update("We need to review the", tgt_lang="en")
    assert r1.committed_tgt == ""
    assert r1.display_tgt == "We need to review the"

    # Step 2: 连续两次公共前缀 "We need to review" 锁定！
    r2 = pol.update("We need to review our architecture", tgt_lang="en")
    assert r2.committed_tgt == "We need to review"
    assert r2.provisional_tgt == "our architecture"
    assert r2.display_tgt == "We need to review our architecture"

    # Step 3: 即使模型抖动把开头改写成 "I must review our architecture plan"，
    # 已锁定前缀 "We need to review" 绝不回退闪烁！
    r3 = pol.update("I must review our architecture plan", tgt_lang="en")
    assert r3.committed_tgt == "We need to review"
    assert r3.display_tgt.startswith("We need to review")
    assert "plan" in r3.display_tgt
    assert r3.effective_erased < r3.raw_erased

    stats = pol.stats()
    assert stats["flicker_reduction_ratio"] > 0.5
    assert stats["committed_updates"] >= 1


def test_local_agreement_2_zh_stream_emits_committed_prefix(monkeypatch) -> None:
    monkeypatch.setattr(config, "STREAM_DRAFT_MT_ENABLED", True)
    bus = EventBus()
    events: list[DraftMtEvent] = []
    bus.subscribe(events.append, event_types=(DraftMtEvent,))

    class _SeqTr:
        def __init__(self) -> None:
            self._outs = iter(
                [
                    "我们今天需要讨论",
                    "我们今天需要复盘一下架构",
                    "今天我们要复盘一下架构细节",
                ]
            )

        def _translate_ct2_or_tf(self, text: str, src: str, tgt: str):
            val = next(self._outs)
            return val, val, False

    st = StreamingDraftTranslator(
        _SeqTr(),
        event_bus=bus,
        channel="peer",
        min_interval_sec=0.01,
        min_chars=3,
        min_delta_chars=1,
        agreement_n=2,
    )
    assert st.offer("We need to discuss", src_lang="en", utt_id=7) is True
    time.sleep(0.04)
    assert st.offer("We need to review the arch", src_lang="en", utt_id=7) is True
    time.sleep(0.04)
    assert st.offer("We need to review the arch details", src_lang="en", utt_id=7) is True
    time.sleep(0.06)

    assert len(events) == 3
    assert events[1].committed_tgt == "我们今天需要"
    # 第三次虽有开头抖动，展示前缀仍稳固锁定 "我们今天需要"
    assert events[2].draft_tgt.startswith("我们今天需要")
    assert "细节" in events[2].draft_tgt
    assert st.agreement.stats()["flicker_reduction_ratio"] > 0.0
