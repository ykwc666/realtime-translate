"""线程安全的内存事件总线：解耦音频、ASR、翻译、字幕、AEC 与 UI。"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np


@dataclass(frozen=True)
class ReadyStatusEvent:
    component: str  # asr_online | asr_2pass | mt | tts | punct | aec | llm
    status: str  # loading | ready | error | skipped
    ms: float | None = None
    detail: str = ""
    ts: float = field(default_factory=time.time)


@dataclass(frozen=True)
class PartialEvent:
    channel: str  # me | peer
    text: str
    src_lang: str = "zh"
    ts: float = field(default_factory=time.time)


@dataclass(frozen=True)
class DraftMtEvent:
    channel: str  # me | peer
    src: str
    draft_tgt: str
    src_lang: str = "zh"
    tgt_lang: str = "en"
    ts: float = field(default_factory=time.time)
    utt_id: int = 0
    committed_tgt: str = ""
    provisional_tgt: str = ""


@dataclass(frozen=True)
class FinalEvent:
    channel: str  # me | peer
    src: str
    tgt: str
    src_lang: str = "zh"
    tgt_lang: str = "en"
    ts: float = field(default_factory=time.time)
    utt_id: int = 0
    engine: str = "ct2"
    fallback_used: bool = False
    provisional: bool = False
    speaker: str = ""


@dataclass(frozen=True)
class FinalRefineEvent:
    """两阶段乐观上屏：按 utt_id 原地流式替换/精修已定稿译文。"""

    utt_id: int
    channel: str  # me | peer
    src: str
    tgt: str
    src_lang: str = "zh"
    tgt_lang: str = "en"
    done: bool = True
    ts: float = field(default_factory=time.time)
    speaker: str = ""


@dataclass(frozen=True)
class AudioRefEvent:
    samples: np.ndarray
    sample_rate: int
    source: str  # tts | loopback
    ts: float = field(default_factory=time.time)


EventType = ReadyStatusEvent | PartialEvent | DraftMtEvent | FinalEvent | FinalRefineEvent | AudioRefEvent
Subscriber = Callable[[Any], None]


class EventBus:
    """轻量线程安全 Pub/Sub；锁内只拷贝订阅列表，回调绝不持锁执行。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._subs: list[tuple[int, tuple[type, ...] | None, Subscriber]] = []
        self._next_id = 1
        self._ready: dict[str, str] = {}

    def subscribe(
        self,
        callback: Subscriber,
        event_types: tuple[type, ...] | list[type] | None = None,
    ) -> Callable[[], None]:
        types_tuple = tuple(event_types) if event_types is not None else None
        with self._lock:
            sub_id = self._next_id
            self._next_id += 1
            self._subs.append((sub_id, types_tuple, callback))

        def _unsubscribe() -> None:
            with self._lock:
                self._subs = [s for s in self._subs if s[0] != sub_id]

        return _unsubscribe

    def publish(self, event: Any) -> None:
        if isinstance(event, ReadyStatusEvent):
            with self._lock:
                self._ready[event.component] = event.status
                snapshot = list(self._subs)
        else:
            with self._lock:
                snapshot = list(self._subs)

        for _sub_id, types_tuple, cb in snapshot:
            if types_tuple is not None and not isinstance(event, types_tuple):
                continue
            try:
                cb(event)
            except Exception as exc:  # noqa: BLE001
                # 单个订阅者异常不得影响其他订阅者或热路径
                print(f"[event_bus] subscriber error for {type(event).__name__}: {exc}")

    def snapshot_ready(self) -> dict[str, str]:
        with self._lock:
            return dict(self._ready)
