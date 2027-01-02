"""Regression tests for ruthless code audit Batch B UX & endpoint fixes."""
from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

from app.semantic_endpoint import SemanticTurnDetector
from app.subtitle import SubtitleWriter
from scripts.subtitle_server import make_server, serve_in_thread


def test_http_server_daemon_threads_and_full_history_api(tmp_path: Path) -> None:
    w = SubtitleWriter(tmp_path / "sub.json", write_disk=False)
    for i in range(12):
        w.final_channel("me", f"第{i}句", f"Line {i}", src_lang="zh", tgt_lang="en", utt_id=i + 1)

    srv = make_server(host="127.0.0.1", port=0, state_path=w.path, subtitle_writer=w)
    assert srv.daemon_threads is True
    assert srv.allow_reuse_address is (sys.platform != "win32")
    srv.server_close()

    httpd, _t = serve_in_thread(host="127.0.0.1", port=0, state_path=w.path, subtitle_writer=w)
    port = httpd.server_address[1]
    try:
        # 等写线程消费完 12 条
        import time

        deadline = time.time() + 2.0
        while time.time() < deadline and len(w.get_full_history()) < 12:
            time.sleep(0.02)

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/history", timeout=2.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        assert len(data["entries"]) == 12
        assert data["entries"][0]["src"] == "第0句"
        assert data["entries"][-1]["src"] == "第11句"
    finally:
        w.close()
        httpd.shutdown()
        httpd.server_close()


def test_english_semantic_endpoint_does_not_cut_unpunctuated_long_clause() -> None:
    d = SemanticTurnDetector(fast_silence_sec=0.25, normal_silence_sec=0.45, hold_silence_sec=1.0)
    # 句中换气（>=5 词无句末标点）不得误判 complete
    a1 = d.assess("Yesterday we talked to the client")
    assert a1.state == "uncertain"
    # 显式句末标点才快切
    a2 = d.assess("Yesterday we talked to the client.")
    assert a2.state == "complete"
    assert a2.recommended_silence_sec == 0.25
