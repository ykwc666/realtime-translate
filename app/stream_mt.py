"""双层流式草稿译文调度器（视觉层与 TTS 语音层彻底解耦）。

在说话中途，仅当 partial 稳定且达到防抖间隔时，用单工作线程后台跑一次
轻量 CT2 草稿翻译，并发布 DraftMtEvent 推向字幕页（浅灰斜体实时预览）。
绝不写入 DialogueMemory，也绝不入队 TTS。
"""
from __future__ import annotations

import threading
import time
from typing import Any

from . import config
from .event_bus import DraftMtEvent, EventBus


class StreamingDraftTranslator:
    """单工作线程 + 合并丢弃过期请求（coalescing）的视觉草稿译者。"""

    def __init__(
        self,
        translator: Any,
        event_bus: EventBus | None = None,
        *,
        channel: str = "me",
        min_interval_sec: float | None = None,
        min_chars: int | None = None,
        min_delta_chars: int | None = None,
    ) -> None:
        self.translator = translator
        self.event_bus = event_bus
        self.channel = "peer" if channel == "peer" else "me"
        self.min_interval_sec = float(
            min_interval_sec
            if min_interval_sec is not None
            else getattr(config, "STREAM_MT_MIN_INTERVAL_SEC", 0.9)
        )
        self.min_chars = int(
            min_chars
            if min_chars is not None
            else getattr(config, "STREAM_MT_MIN_CHARS", 4)
        )
        self.min_delta_chars = int(
            min_delta_chars
            if min_delta_chars is not None
            else getattr(config, "STREAM_MT_MIN_DELTA_CHARS", 2)
        )
        self._lock = threading.Lock()
        self._utt_id = 0
        self._last_src = ""
        self._last_submit_t = 0.0
        self._pending: tuple[int, str, str] | None = None
        self._worker_busy = False
        self.emitted_count = 0

    def reset(self, utt_id: int = 0) -> None:
        with self._lock:
            self._utt_id = int(utt_id)
            self._last_src = ""
            self._last_submit_t = 0.0
            self._pending = None

    def offer(self, text: str, *, src_lang: str = "zh", utt_id: int = 0) -> bool:
        """非阻塞提交 partial；符合防抖与增量门槛时返回 True 并异步翻译。"""
        if not bool(getattr(config, "STREAM_DRAFT_MT_ENABLED", True)):
            return False
        s = (text or "").strip()
        if len(s) < self.min_chars:
            return False
        now = time.perf_counter()
        with self._lock:
            if int(utt_id) != self._utt_id:
                self._utt_id = int(utt_id)
                self._last_src = ""
                self._last_submit_t = 0.0
                self._pending = None
            if s == self._last_src:
                return False
            if self._last_src and abs(len(s) - len(self._last_src)) < self.min_delta_chars:
                # 若内容前缀完全不同仍允许更新，避免等长纠错被抑制
                if s.startswith(self._last_src[: max(1, len(self._last_src) - 1)]):
                    return False
            if self._last_submit_t > 0 and (now - self._last_submit_t) < self.min_interval_sec:
                return False
            self._last_src = s
            self._last_submit_t = now
            # 覆盖未执行的旧请求（coalesce）
            self._pending = (int(utt_id), s, src_lang)
            if self._worker_busy:
                return True
            self._worker_busy = True

        threading.Thread(target=self._drain, name="draft-mt", daemon=True).start()
        return True

    def _drain(self) -> None:
        while True:
            with self._lock:
                job = self._pending
                self._pending = None
                if job is None:
                    self._worker_busy = False
                    return
                utt_id, src, src_lang = job
                cur_utt = self._utt_id
            if utt_id != cur_utt:
                continue
            try:
                tgt_lang = "en" if src_lang == "zh" else "zh"
                # 只做极速草稿，不污染对话记忆
                draft_fn = getattr(self.translator, "_translate_ct2_or_tf", None)
                if callable(draft_fn):
                    draft_text, _raw, _tm = draft_fn(src, src_lang, tgt_lang)
                else:
                    res = self.translator.translate(src, src_lang=src_lang)
                    draft_text = getattr(res, "text", "") or ""
                draft_text = (draft_text or "").strip()
                if not draft_text:
                    continue
                with self._lock:
                    if utt_id != self._utt_id:
                        continue
                    self.emitted_count += 1
                bus = self.event_bus
                if bus is not None:
                    bus.publish(
                        DraftMtEvent(
                            channel=self.channel,
                            src=src,
                            draft_tgt=draft_text,
                            src_lang=src_lang,
                            tgt_lang=tgt_lang,
                            utt_id=utt_id,
                        )
                    )
            except Exception as exc:  # noqa: BLE001
                print(f"[draft-mt] error: {exc}")
