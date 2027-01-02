"""单 Worker 有界异步精修调度器（从 DualTrackEngine 拆出，防线程风暴 + 支持 Copilot 暂停让核）。"""
from __future__ import annotations

import threading
import time


class RefineScheduler:
    """单 Worker 有界异步精修调度器（每通道有界队列 + 陈旧任务自动丢弃 + Copilot 让核暂停）。"""

    def __init__(self, *, max_per_channel: int = 2, staleness_sec: float = 4.5) -> None:
        self._max_per_channel = max(1, int(max_per_channel))
        self._staleness_sec = max(0.5, float(staleness_sec))
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._queue: list[tuple[str, float, object]] = []  # (channel, submitted_t, fn)
        self._paused = False
        self._running = False
        self._closed = False
        self._dropped = 0
        self._thread = threading.Thread(
            target=self._run, name="mt-refine-worker", daemon=True
        )
        self._thread.start()

    @property
    def dropped(self) -> int:
        with self._lock:
            return self._dropped

    def is_busy(self) -> bool:
        """返回后台翻译精修器当前是否正在运行或有排队任务（供 Agent Stage-2 礼让 CPU 核心）。"""
        with self._lock:
            return bool(self._running or self._queue)

    def set_paused(self, paused: bool) -> None:
        with self._cv:
            self._paused = bool(paused)
            if not self._paused:
                self._cv.notify_all()

    def submit(self, channel: str, fn, *, on_drop=None) -> None:  # noqa: ANN001
        now = time.perf_counter()
        dropped_fns: list = []
        with self._cv:
            ch = str(channel or "me")
            # 同一通道超上限时丢弃最旧未执行任务（保留最新句）
            ch_indices = [i for i, (c, _t, _f) in enumerate(self._queue) if c == ch]
            while len(ch_indices) >= self._max_per_channel:
                rm_idx = ch_indices.pop(0)
                _c, _t, old_fn = self._queue.pop(rm_idx)
                self._dropped += 1
                if callable(getattr(old_fn, "_on_drop", None)):
                    dropped_fns.append(old_fn._on_drop)
                ch_indices = [i for i, (c, _t, _f) in enumerate(self._queue) if c == ch]
            if on_drop is not None:
                setattr(fn, "_on_drop", on_drop)
            self._queue.append((ch, now, fn))
            self._cv.notify()
        for df in dropped_fns:
            try:
                df()
            except Exception:  # noqa: BLE001
                pass

    def close(self) -> None:
        with self._cv:
            self._closed = True
            self._queue.clear()
            self._cv.notify_all()

    def _run(self) -> None:
        while True:
            with self._cv:
                while (self._paused or not self._queue) and not self._closed:
                    self._cv.wait(timeout=0.5)
                if self._closed:
                    return
                _ch, sub_t, fn = self._queue.pop(0)
            age = time.perf_counter() - sub_t
            if age > self._staleness_sec:
                with self._lock:
                    self._dropped += 1
                drop_cb = getattr(fn, "_on_drop", None)
                if callable(drop_cb):
                    try:
                        drop_cb()
                    except Exception:  # noqa: BLE001
                        pass
                continue
            with self._lock:
                self._running = True
            try:
                fn()
            except Exception as exc:  # noqa: BLE001
                print(f"[mt-refine-worker error] {exc}")
            finally:
                with self._lock:
                    self._running = False


_REFINE_SCHED_LOCK = threading.Lock()


def get_refine_scheduler(translator: object) -> RefineScheduler:
    sched = getattr(translator, "_refine_scheduler", None)
    if isinstance(sched, RefineScheduler):
        return sched
    with _REFINE_SCHED_LOCK:
        sched = getattr(translator, "_refine_scheduler", None)
        if isinstance(sched, RefineScheduler):
            return sched
        sched = RefineScheduler()
        try:
            setattr(translator, "_refine_scheduler", sched)
        except Exception:  # noqa: BLE001
            pass
        return sched
