"""MeetingCopilot: live summary, 3 replies, post-meeting summary & glossary flywheel."""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from types import SimpleNamespace

from app.context_memory import DialogueMemory
from app.glossary import GlossaryStore
from app.meeting_copilot import MeetingCopilot, apply_glossary_suggestions
from app.mt_llm import LlmError
from scripts.subtitle_server import serve_in_thread


class _MockLlm:
    def __init__(self, mode: str = "ok") -> None:
        self.mode = mode

    def chat_text(self, messages, **_k) -> str:
        if self.mode == "error":
            raise LlmError("offline")
        sys_txt = messages[0]["content"]
        if "Summarize" in sys_txt:
            return json.dumps(
                {
                    "summary": "双方确认了网关 P95 延迟优化方案。",
                    "key_points": ["延迟降到 300ms 以下"],
                    "open_questions": ["是否周五上线？"],
                },
                ensure_ascii=False,
            )
        if "reply" in sys_txt:
            return json.dumps(
                {
                    "replies": [
                        {"style": "concise", "text": "Sounds good, let's ship Friday."},
                        {"style": "polite", "text": "Thank you, Friday works well for us."},
                        {"style": "technical", "text": "We'll verify P95 latency before rollout."},
                    ]
                }
            )
        return json.dumps(
            {"summary": "会议纪要测试", "decisions": ["周五上线"], "actions": ["检查监控"]}
        )


def test_copilot_llm_and_offline_fallback(tmp_path: Path) -> None:
    mem = DialogueMemory(max_turns=10)
    mem.add_turn(channel="peer", src_lang="en", tgt_lang="zh", src="Can we ship Friday?", tgt="周五能上线吗？")
    mem.add_turn(channel="me", src_lang="zh", tgt_lang="en", src="需要确认 P95 延迟", tgt="We need to verify P95 latency")
    gs = GlossaryStore(tmp_path / "g.json")

    cp_ok = MeetingCopilot(mem, gs, llm_client=_MockLlm("ok"))
    s = cp_ok.summarize_recent(120.0)
    assert s["used_llm"] is True and "P95" in s["summary"]
    r = cp_ok.suggest_replies(3)
    assert r["used_llm"] is True and len(r["replies"]) == 3

    cp_off = MeetingCopilot(mem, gs, llm_client=_MockLlm("error"))
    s2 = cp_off.summarize_recent(120.0)
    assert s2["used_llm"] is False and len(s2["key_points"]) == 2
    r2 = cp_off.suggest_replies(3)
    assert r2["used_llm"] is False and len(r2["replies"]) == 3


def test_post_meeting_summary_and_glossary_flywheel(tmp_path: Path) -> None:
    sess = tmp_path / "sess"
    gs = GlossaryStore(tmp_path / "g.json")
    cp = MeetingCopilot(DialogueMemory(), gs, llm_client=None)
    segs = [
        SimpleNamespace(speaker="对方", src="Let's check Redis latency and QPS on Kubernetes.", tgt="我们看一下 Kubernetes 上的 Redis 延迟和 QPS。"),
        SimpleNamespace(speaker="我", src="好的，我会跟进 SLA 指标并确认。", tgt="Okay, I will follow up on SLA metrics and confirm."),
    ]
    res = cp.generate_post_meeting_summary(segs, sess)
    assert Path(res["summary_path"]).is_file()
    sug_path = Path(res["suggestions_path"])
    assert sug_path.is_file()
    assert res["suggestions_count"] >= 2

    md = Path(res["summary_path"]).read_text(encoding="utf-8")
    assert "关键决策" in md and "待办事项" in md

    added = apply_glossary_suggestions(sess, gs)
    assert len(added) >= 2
    assert any(e["src"] == "QPS" for e in gs.list_entries())


def test_copilot_http_endpoints(tmp_path: Path) -> None:
    mem = DialogueMemory()
    mem.add_turn(channel="peer", src_lang="en", tgt_lang="zh", src="Ready to deploy?", tgt="准备好了吗？")
    gs = GlossaryStore(tmp_path / "g.json")
    cp = MeetingCopilot(mem, gs, llm_client=_MockLlm("ok"))
    httpd, _t = serve_in_thread(host="127.0.0.1", port=0, state_path=tmp_path / "s.json", copilot=cp)
    port = httpd.server_address[1]
    try:
        for ep, key in [("/api/copilot/summary", "summary"), ("/api/copilot/replies", "replies")]:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}{ep}",
                data=b"{}",
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=2.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            assert key in data
    finally:
        httpd.shutdown()
        httpd.server_close()
