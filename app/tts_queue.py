"""乐观异步 TTS，按 utterance/seq 失效。"""
from __future__ import annotations

import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from . import config
from .tts_play import PlayTiming, TtsPlayer, TtsResult


@dataclass
class TtsJob:
    text: str
    lang: str
    utt_id: int = 0
    seq: int = 0
    version: int = 0
    submit_t: float = 0.0


@dataclass
class TtsPlayEvent:
    """单条任务的播放结果；绝对时间用 perf_counter。"""

    utt_id: int
    seq: int
    version: int
    submit_t: float
    first_pcm_ready_t: float | None = None
    first_callback_t: float | None = None
    persistent: bool = False
    stream_reused: bool = False
    stream_open_ms: float = 0.0
    active_underruns: int = 0
    samples_expected: int = 0
    samples_written: int = 0
    interrupted: bool = False
    callback_valid: bool = False


@dataclass
class TtsQueueStats:
    jobs: int = 0
    dropped: int = 0
    synth_ms: list[float] = field(default_factory=list)


def _event_from_timing(
    job: TtsJob,
    timing: PlayTiming | None,
    *,
    first_pcm_ready_t: float | None,
    interrupted: bool,
) -> TtsPlayEvent:
    if timing is None:
        return TtsPlayEvent(
            utt_id=job.utt_id,
            seq=job.seq,
            version=job.version,
            submit_t=job.submit_t,
            first_pcm_ready_t=first_pcm_ready_t,
            interrupted=interrupted,
        )
    return TtsPlayEvent(
        utt_id=job.utt_id,
        seq=job.seq,
        version=job.version,
        submit_t=job.submit_t,
        first_pcm_ready_t=timing.first_pcm_ready_t or first_pcm_ready_t,
        first_callback_t=timing.first_callback_t if timing.callback_valid else None,
        persistent=bool(timing.persistent),
        stream_reused=bool(timing.stream_reused),
        stream_open_ms=float(timing.stream_open_ms),
        active_underruns=int(timing.active_underruns),
        samples_expected=int(timing.samples_expected),
        samples_written=int(timing.samples_written),
        interrupted=bool(timing.interrupted or interrupted),
        callback_valid=bool(timing.callback_valid),
    )


class RefCountedMute:
    """线程安全的引用计数静音锁：避免双工两路互相提前 unmute 引发回声环路。"""

    def __init__(self, cb: Callable[[bool], None]) -> None:
        self._cb = cb
        self._lock = threading.Lock()
        self._owners: set[str] = set()

    def acquire(self, owner: str) -> None:
        fire = False
        with self._lock:
            was_empty = not self._owners
            self._owners.add(str(owner))
            fire = was_empty
        if fire:
            self._cb(True)

    def release(self, owner: str) -> None:
        fire = False
        with self._lock:
            if str(owner) in self._owners:
                self._owners.remove(str(owner))
                fire = not self._owners
        if fire:
            self._cb(False)

    def __call__(self, muted: bool, owner: str = "default") -> None:
        if muted:
            self.acquire(owner)
        else:
            self.release(owner)


class TtsQueue:
    """入队可播报单元；按 (utt_id, seq, version) 丢弃过期任务。"""

    def __init__(
        self,
        tts: TtsPlayer | None,
        mute_cb: Callable[[bool], None] | None = None,
        enabled: bool = True,
        on_play_event: Callable[[TtsPlayEvent], None] | None = None,
        loopback_mute_cb: Callable[[bool], None] | None = None,
        *,
        channel: str | None = None,
        max_queue_depth: int = 3,
    ) -> None:
        self.tts = tts
        self.mute_cb = mute_cb
        self.loopback_mute_cb = loopback_mute_cb
        self.channel = channel
        self._max_queue_depth = max(1, int(max_queue_depth))
        self.enabled = enabled and tts is not None
        self.on_play_event = on_play_event
        self.stats = TtsQueueStats()
        self._q: queue.Queue[TtsJob | None] = queue.Queue()
        self._idle = threading.Event()
        self._idle.set()
        self._pending = 0
        self._lock = threading.Lock()
        self._min_seq: dict[int, int] = {}
        self._min_version: dict[int, int] = {}
        self._thread: threading.Thread | None = None
        if self.enabled:
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()

    def set_mute_cb(self, mute_cb: Callable[[bool], None] | None) -> None:
        self.mute_cb = mute_cb

    def set_loopback_mute_cb(self, loopback_mute_cb: Callable[[bool], None] | None) -> None:
        self.loopback_mute_cb = loopback_mute_cb

    def set_on_play_event(
        self, cb: Callable[[TtsPlayEvent], None] | None
    ) -> None:
        self.on_play_event = cb

    def invalidate(
        self, utt_id: int, min_seq: int, min_version: int | None = None
    ) -> None:
        """丢弃本 utt 队列中 seq/version 低于阈值的未播任务。

        同时中止进行中的硬件播放，避免 barge-in / 最终改写
        在下一轮仍继续播报。
        """
        with self._lock:
            prev = self._min_seq.get(utt_id, 0)
            self._min_seq[utt_id] = max(prev, min_seq)
            if min_version is not None:
                prev_v = self._min_version.get(utt_id, 0)
                self._min_version[utt_id] = max(prev_v, min_version)
        stop = getattr(self.tts, "stop", None)
        if callable(stop):
            try:
                stop(owner=self.channel)
            except TypeError:
                stop()

    def submit(
        self,
        text: str,
        lang: str,
        utt_id: int = 0,
        seq: int = 0,
        version: int = 0,
    ) -> None:
        text = (text or "").strip()
        if not text:
            return
        if not self.enabled:
            return
        with self._lock:
            if seq < self._min_seq.get(utt_id, 0):
                self.stats.dropped += 1
                return
            if version < self._min_version.get(utt_id, 0):
                self.stats.dropped += 1
                return
            # 有界背压：积压超上限时丢弃最旧未播任务，避免快速连续发言导致播报滞后失控
            while self._q.qsize() >= self._max_queue_depth:
                try:
                    dropped_item = self._q.get_nowait()
                except queue.Empty:
                    break
                if dropped_item is None:
                    self._q.put(None)
                    break
                self.stats.dropped += 1
                self._pending = max(0, self._pending - 1)
            self._pending += 1
            self._idle.clear()
        self._q.put(
            TtsJob(
                text=text,
                lang=lang,
                utt_id=utt_id,
                seq=seq,
                version=version,
                submit_t=time.perf_counter(),
            )
        )

    def wait_idle(self, timeout: float = 30.0) -> None:
        self._idle.wait(timeout=timeout)

    def close(self) -> None:
        if not self.enabled:
            return
        self._q.put(None)
        if self._thread:
            self._thread.join(timeout=5)

    def _alive(self, job: TtsJob) -> bool:
        with self._lock:
            if job.seq < self._min_seq.get(job.utt_id, 0):
                return False
            if job.version < self._min_version.get(job.utt_id, 0):
                return False
            return True

    def _emit(self, ev: TtsPlayEvent) -> None:
        cb = self.on_play_event
        if cb is None:
            return
        try:
            cb(ev)
        except Exception as exc:  # noqa: BLE001
            print(f"[TTS-q event error] {exc}")

    def _loop(self) -> None:
        assert self.tts is not None
        # 预取：队列有下一任务时，synth(N+1) 与 play(N) 重叠。
        pref_job: TtsJob | None = None
        pref_syn: TtsResult | None = None
        while True:
            item = pref_job if pref_job is not None else self._q.get()
            pref_job = None
            syn_ready = pref_syn
            pref_syn = None
            if item is None:
                self._idle.set()
                break
            if not self._alive(item):
                self.stats.dropped += 1
                with self._lock:
                    self._pending = max(0, self._pending - 1)
                    if self._pending == 0 and self._q.empty():
                        self._idle.set()
                continue
            mute_mic = bool(getattr(config, "TTS_MUTE_MIC", False)) and (
                self.mute_cb is not None
            )
            mute_lb = bool(getattr(config, "LOOPBACK_MUTE_ON_TTS", True)) and (
                self.loopback_mute_cb is not None
            )
            if mute_mic:
                self.mute_cb(True)
            if mute_lb:
                self.loopback_mute_cb(True)
            interrupted = False
            shutdown_seen = False
            used_owner_kw = False
            set_owner = getattr(self.tts, "set_active_owner", None)
            try:
                if not self._alive(item):
                    self.stats.dropped += 1
                else:
                    _empty = object()
                    raw_nxt: object = _empty
                    try:
                        raw_nxt = self._q.get_nowait()
                    except queue.Empty:
                        raw_nxt = _empty
                    nxt: TtsJob | None = None
                    if raw_nxt is None:
                        shutdown_seen = True
                    elif raw_nxt is not _empty:
                        nxt = raw_nxt  # type: ignore[assignment]
                    pref_thread: threading.Thread | None = None
                    pref_box: list = [None]
                    if nxt is not None:
                        pref_job = nxt
                        if self._alive(nxt):

                            def _pref() -> None:
                                try:
                                    pref_box[0] = self.tts.synthesize(
                                        nxt.text, nxt.lang, save_wav=False
                                    )
                                except Exception as exc:  # noqa: BLE001
                                    print(f"[TTS-q prefetch error] {exc}")

                            pref_thread = threading.Thread(
                                target=_pref, daemon=True
                            )
                            pref_thread.start()
                    play_sec = 0.0
                    first_pcm_t: float | None = None
                    if syn_ready is not None:
                        # 已预取整段音频 → 仅可中断播放
                        first_pcm_t = getattr(syn_ready, "first_pcm_ready_t", None)
                        speak_t0 = time.perf_counter()
                        if syn_ready.audio is not None and syn_ready.audio.size:
                            try:
                                play_sec = self.tts.play_array(
                                    syn_ready.audio,
                                    syn_ready.sample_rate,
                                    speak_t0=speak_t0,
                                    first_pcm_ready_t=first_pcm_t,
                                    owner=self.channel,
                                )
                                used_owner_kw = True
                            except TypeError:
                                if callable(set_owner):
                                    set_owner(self.channel)
                                play_sec = self.tts.play_array(
                                    syn_ready.audio,
                                    syn_ready.sample_rate,
                                    speak_t0=speak_t0,
                                    first_pcm_ready_t=first_pcm_t,
                                )
                        elif syn_ready.path and syn_ready.path.exists():
                            try:
                                play_sec = self.tts.play_file(
                                    syn_ready.path, owner=self.channel
                                )
                                used_owner_kw = True
                            except TypeError:
                                if callable(set_owner):
                                    set_owner(self.channel)
                                play_sec = self.tts.play_file(syn_ready.path)
                    else:
                        try:
                            syn_ready, play_sec = self.tts.speak(
                                item.text,
                                item.lang,
                                save_wav=False,
                                owner=self.channel,
                            )
                            used_owner_kw = True
                        except TypeError:
                            if callable(set_owner):
                                set_owner(self.channel)
                            syn_ready, play_sec = self.tts.speak(
                                item.text, item.lang, save_wav=False
                            )
                        first_pcm_t = getattr(syn_ready, "first_pcm_ready_t", None)
                    interrupted = not self._alive(item)
                    if pref_thread is not None:
                        # 若当前已被打断，不再傻等预取线程 30s
                        pref_thread.join(timeout=0.05 if interrupted else 30)
                        if not pref_thread.is_alive():
                            pref_syn = pref_box[0]
                    timing = getattr(self.tts, "last_play_timing", None)
                    if syn_ready is not None and getattr(syn_ready, "play_timing", None):
                        timing = syn_ready.play_timing or timing
                    self._emit(
                        _event_from_timing(
                            item,
                            timing,
                            first_pcm_ready_t=first_pcm_t,
                            interrupted=interrupted and play_sec <= 0.05,
                        )
                    )
                    if interrupted and play_sec <= 0.05:
                        self.stats.dropped += 1
                    else:
                        self.stats.jobs += 1
                        self.stats.synth_ms.append(syn_ready.ms if syn_ready else 0.0)
                        ttfa = (
                            getattr(syn_ready, "ttfa_ms", 0.0) if syn_ready else 0.0
                        ) or 0.0
                        print(
                            f"[TTS-q synth={getattr(syn_ready, 'ms', 0):.0f}ms "
                            f"ttfa={ttfa:.0f}ms "
                            f"utt={item.utt_id}#{item.seq}v{item.version}] {item.text}"
                        )
            except Exception as exc:  # noqa: BLE001
                print(f"[TTS-q error] {exc}")
                self._emit(
                    _event_from_timing(
                        item, None, first_pcm_ready_t=None, interrupted=True
                    )
                )
            finally:
                if not used_owner_kw and callable(set_owner):
                    set_owner(None)
                if mute_mic or mute_lb:
                    if not bool(getattr(config, "FINALIZE_WAIT_TTS", True)):
                        pad = float(
                            getattr(config, "PLAYBACK_MUTE_PAD_SEC", 0.0) or 0.0
                        )
                        if pad > 0:
                            time.sleep(pad)
                    if mute_mic and self.mute_cb is not None:
                        self.mute_cb(False)
                    if mute_lb and self.loopback_mute_cb is not None:
                        self.loopback_mute_cb(False)
                with self._lock:
                    self._pending = max(0, self._pending - 1)
                    if (
                        shutdown_seen
                        or (self._pending == 0 and self._q.empty() and pref_job is None)
                    ):
                        self._idle.set()
            if shutdown_seen:
                break
