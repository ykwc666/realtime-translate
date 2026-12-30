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
