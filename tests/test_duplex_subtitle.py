"""Dual-channel subtitle state: me/peer partials never collide; zh/en never swap."""
from __future__ import annotations

import json
import time
from pathlib import Path

from app.subtitle import SubtitleWriter


def _wait_snap(w: SubtitleWriter, pred, timeout: float = 2.0) -> dict:
    deadline = time.time() + timeout
    data: dict = {}
    while time.time() < deadline:
        data = json.loads(w.get_snapshot_json())
        if pred(data):
            return data
        time.sleep(0.01)
    raise AssertionError(f"condition not met: last={data!r}")


def test_dual_channel_partials_isolated_and_peer_lang_normalized(tmp_path: Path) -> None:
    w = SubtitleWriter(tmp_path / "sub.json", write_disk=False)
    try:
        w.speaking_channel("me", "你好", src_lang="zh")
        w.speaking_channel("peer", "Hello there", src_lang="en")
        data = _wait_snap(
            w,
            lambda d: "me" in (d.get("partials") or {})
            and "peer" in (d.get("partials") or {}),
        )
        assert data["partials"]["me"]["text"] == "你好"
        assert data["partials"]["peer"]["text"] == "Hello there"

        w.final_channel("peer", "Hello there", "你好呀", src_lang="en", tgt_lang="zh")
        data = _wait_snap(
            w,
            lambda d: d.get("state") == "final" and (d.get("last") or {}).get("channel") == "peer",
        )
        last = data["last"]
        assert last["channel"] == "peer"
        assert last["src"] == "Hello there"
        assert last["tgt"] == "你好呀"
        # zh 始终为中文，en 始终为英文
        assert last["zh"] == "你好呀"
        assert last["en"] == "Hello there"
        # peer 定稿只清空 peer partial，不误清 me
        assert "peer" not in (data.get("partials") or {})
        assert data["partials"]["me"]["text"] == "你好"
    finally:
        w.close()
