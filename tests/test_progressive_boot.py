"""Progressive parallel boot: init returns immediately; background tasks run concurrently."""
from __future__ import annotations

import threading
import time

from app import pipeline as pipe_mod
from app.event_bus import EventBus, ReadyStatusEvent


class _FakeAsr:
    def __init__(self, *, lazy_2pass: bool = False) -> None:
        self.lazy_2pass = lazy_2pass
        self._2pass = not lazy_2pass
        self._done = threading.Event()
        if not lazy_2pass:
            self._done.set()

    def start_2pass_load(self, on_status=None) -> None:
        def _run() -> None:
            if on_status:
                on_status("loading", None, "")
            time.sleep(0.15)
            self._2pass = True
            self._done.set()
            if on_status:
                on_status("ready", 150.0, "")

        threading.Thread(target=_run, daemon=True).start()

    def wait_2pass_ready(self, timeout: float = 30.0) -> bool:
        return self._done.wait(timeout=timeout)


class _FakeTranslator:
    def __init__(self, *, lazy_init: bool = False, **_k) -> None:
        self.lazy_init = lazy_init
        self._done = threading.Event()
        if not lazy_init:
            self._done.set()

    def start_async_init(self, on_status=None) -> None:
        def _run() -> None:
            if on_status:
                on_status("loading", None, "")
            time.sleep(0.15)
            self._done.set()
            if on_status:
                on_status("ready", 150.0, "")

        threading.Thread(target=_run, daemon=True).start()

    def wait_ready(self, timeout: float = 60.0) -> bool:
        return self._done.wait(timeout=timeout)

    def translate(self, text: str, **_k):
        self.wait_ready()
        return None


class _FakeTts:
    output_device = None

    def warmup(self, langs):
        time.sleep(0.15)
        return {k: 150.0 for k in langs}

    def preload_background(self, _langs) -> None:
        return

    def wait_preload(self, timeout: float = 0.0) -> bool:
        return True


def test_progressive_boot_nonblocking_and_parallel(monkeypatch) -> None:
    monkeypatch.setattr(pipe_mod, "StreamingAsr", _FakeAsr)
    monkeypatch.setattr(pipe_mod, "Translator", _FakeTranslator)
    monkeypatch.setattr(pipe_mod, "TtsPlayer", _FakeTts)
    monkeypatch.setattr(pipe_mod.config, "ASR_PUNCT_DISPLAY", False)

    bus = EventBus()
    events: list[ReadyStatusEvent] = []
    bus.subscribe(events.append, event_types=(ReadyStatusEvent,))

    t0 = time.perf_counter()
    p = pipe_mod.TranslatePipeline(
        enable_tts=True,
        event_bus=bus,
        progressive_boot=True,
        tts_warmup_langs=("en",),
    )
    init_elapsed = time.perf_counter() - t0
    assert init_elapsed < 0.12, f"progressive boot blocked for {init_elapsed:.3f}s"

    assert p.wait_all_ready(timeout=5.0)
    total_elapsed = time.perf_counter() - t0
    # 3 个 0.15s 任务并行应显著快于串行 0.45s
    assert total_elapsed < 0.40, f"expected parallel warmup, got {total_elapsed:.3f}s"

    ready = bus.snapshot_ready()
    assert ready["asr_online"] == "ready"
    assert ready["asr_2pass"] == "ready"
    assert ready["mt"] == "ready"
    assert ready["tts"] == "ready"
    p.close()
