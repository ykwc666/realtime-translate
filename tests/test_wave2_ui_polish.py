"""Wave 2 前端与契约修复回归测试：LA-2 防擦除、历史不跳变、说话人改名、会后纪要与术语飞轮 API。"""
from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

from app.context_memory import DialogueMemory
from app.glossary import GlossaryStore
from app.meeting_copilot import MeetingCopilot
from app.subtitle import SubtitleWriter
from scripts.subtitle_server import serve_in_thread

_LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def test_subtitle_preserves_la2_committed_and_unifies_history_len(tmp_path: Path) -> None:
    sw = SubtitleWriter(tmp_path / "sub.json", write_disk=False)
    try:
        # 写入 10 条历史，验证 final_ch 不再截断回 6 条造成 30↔6 跳变
        for i in range(10):
            sw.final_channel("me", f"第{i}句", f"Sentence {i}", src_lang="zh", tgt_lang="en", utt_id=i + 1)
        time.sleep(0.10)
        snap = json.loads(sw.get_snapshot_json())
        assert len(snap["history"]) == 10

        # 验证 speaking_ch 不会擦掉 LocalAgreement-2 的 committed_tgt / provisional_tgt
        sw.set_draft(
            "peer",
            "We need to review our architecture",
            "我们需要复盘架构",
            src_lang="en",
            committed_tgt="我们需要",
            provisional_tgt="复盘架构",
        )
        time.sleep(0.05)
        sw.speaking_channel("peer", "We need to review our architecture today", src_lang="en")
        time.sleep(0.06)
        snap2 = json.loads(sw.get_snapshot_json())
        p = snap2["partials"]["peer"]
        assert p["committed_tgt"] == "我们需要"
        assert p["provisional_tgt"] == "复盘架构"
    finally:
        sw.close()


def test_speaker_rename_and_post_studio_flywheel_endpoints(tmp_path: Path) -> None:
    sw = SubtitleWriter(tmp_path / "sub.json", write_disk=False)
    mem = DialogueMemory(max_turns=10)
    gs = GlossaryStore(tmp_path / "glossary.json")
    cp = MeetingCopilot(mem, gs, llm_client=None)

    sw.final_channel(
        "peer",
        "Let us check the Kubernetes latency budget.",
        "我们检查一下 Kubernetes 的延迟预算。",
        src_lang="en",
        tgt_lang="zh",
        speaker="Peer-1",
    )
    mem.add_turn(
        channel="peer",
        src_lang="en",
        tgt_lang="zh",
        src="Let us check the Kubernetes latency budget.",
        tgt="我们检查一下 Kubernetes 的延迟预算。",
        speaker="Peer-1",
    )
    time.sleep(0.08)

    httpd, _ = serve_in_thread(
        host="127.0.0.1",
        port=0,
        state_path=sw.path,
        subtitle_writer=sw,
        glossary_store=gs,
        copilot=cp,
        memory=mem,
    )
    port = httpd.server_address[1]
    try:
        # 1) 说话人改名 Peer-1 -> Alex（同步更新 SubtitleWriter + DialogueMemory）
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/speakers/rename",
            method="POST",
            data=json.dumps({"id": "Peer-1", "name": "Alex"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with _LOCAL.open(req, timeout=3.0) as resp:
            r = json.loads(resp.read().decode("utf-8"))
        assert r["ok"] is True
        assert r["memory_updated"] == 1
        assert mem.recent(1)[0].role_label() == "Alex"
        time.sleep(0.08)
        snap = json.loads(sw.get_snapshot_json())
        assert snap["last"]["speaker"] == "Alex"

        # 2) 会后纪要与候选术语抽取
        req2 = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/session/summary",
            method="POST",
            data=b"{}",
            headers={"Content-Type": "application/json"},
        )
        with _LOCAL.open(req2, timeout=3.0) as resp:
            sres = json.loads(resp.read().decode("utf-8"))
        assert "summary" in sres
        cands = sres["glossary_suggestions"]
        assert any(c["src"] == "Kubernetes" for c in cands)

        # 3) 一键采纳候选术语入库
        req3 = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/glossary/apply-suggestions",
            method="POST",
            data=json.dumps({"terms": [{"src": "Kubernetes", "tgt": "K8s"}]}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with _LOCAL.open(req3, timeout=3.0) as resp:
            ares = json.loads(resp.read().decode("utf-8"))
        assert ares["added"] == 1
        assert any(e["src"] == "Kubernetes" and e["tgt"] == "K8s" for e in gs.list_entries())
    finally:
        httpd.shutdown()
        httpd.server_close()
        sw.close()
