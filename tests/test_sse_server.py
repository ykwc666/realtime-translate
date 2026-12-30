"""SSE /events and in-memory /state endpoints."""
from __future__ import annotations

import json
import threading
import time
import urllib.request
from pathlib import Path

from app.event_bus import EventBus, ReadyStatusEvent
from app.subtitle import SubtitleWriter
from scripts.subtitle_server import serve_in_thread


def test_sse_receives_live_final_event(tmp_path: Path) -> None:
    bus = EventBus()
    w = SubtitleWriter(tmp_path / "s.json", write_disk=False, event_bus=bus)
    httpd, _t = serve_in_thread(
        host="127.0.0.1", port=0, state_path=w.path, subtitle_writer=w, event_bus=bus
    )
    port = httpd.server_address[1]
    got: list[dict] = []

    def _reader() -> None:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/events", timeout=3.0) as resp:
            for raw in resp:
                line = raw.decode("utf-8").strip()
                if line.startswith("data: "):
                    got.append(json.loads(line[6:]))
                    if any((d.get("last") or {}).get("src") == "测试SSE" for d in got):
                        return

    th = threading.Thread(target=_reader, daemon=True)
    th.start()
    try:
        time.sleep(0.08)
        t0 = time.perf_counter()
        bus.publish(ReadyStatusEvent(component="asr_online", status="ready"))
        w.final_channel("me", "测试SSE", "Testing SSE", src_lang="zh", tgt_lang="en")
        th.join(timeout=2.0)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert any((d.get("last") or {}).get("src") == "测试SSE" for d in got)
        assert elapsed_ms < 1000.0

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/state", timeout=2.0) as resp:
            st = json.loads(resp.read().decode("utf-8"))
        assert st["last"]["src"] == "测试SSE"
        assert st["ready"]["asr_online"] == "ready"
    finally:
        httpd.shutdown()
        httpd.server_close()
        w.close()
