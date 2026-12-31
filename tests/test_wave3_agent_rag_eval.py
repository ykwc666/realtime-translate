"""Wave 3 主动式会议 Agent、三层持久化记忆/Hybrid RAG、术语边界匹配与基准套件测试。"""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path

from app.event_bus import EventBus, FinalEvent, FinalRefineEvent
from app.glossary import GlossaryStore
from app.meeting_agent import ProactiveMeetingAgent
from app.memory_store import PersistentMemoryStore
from scripts.subtitle_server import serve_in_thread

_LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def test_glossary_ascii_word_boundary_prevents_false_positives(tmp_path: Path) -> None:
    gs = GlossaryStore(tmp_path / "g.json")
    gs.add("AI", "人工智能")
    gs.add("延迟", "latency")
    # "said" 包含 "ai" 子串，但不应误命中 "AI"
    assert gs.match_relevant("She said we should wait.") == []
    hits = gs.match_relevant("Our AI system cuts latency.")
    assert any(e["src"] == "AI" for e in hits)
    zh_hits = gs.match_relevant("这个方案的延迟指标不错。")
    assert any(e["src"] == "延迟" for e in zh_hits)


def test_persistent_memory_3tier_hybrid_rag_and_speaker_rename(tmp_path: Path) -> None:
    store = PersistentMemoryStore(tmp_path / "mem.db")
    try:
        store.add_turn(
            session_id="2026-12-20",
            channel="peer",
            speaker="Peer-1",
            src="We decided to keep f16 KV cache on AVX2 CPUs.",
            tgt="我们决定在 AVX2 CPU 上保留 f16 KV 缓存。",
            utt_id=7,
        )
        store.add_turn(
            session_id="2026-12-22",
            channel="me",
            speaker="Me",
            src="我已经把麦克风预录调到了 0.6 秒。",
            tgt="I tuned mic pre-roll to 0.6 seconds.",
            utt_id=3,
        )
        # 说话人持久化改名 Peer-1 -> Alex
        store.rename_speaker("Peer-1", "Alex")
        assert store.get_speaker_aliases()["Peer-1"] == "Alex"

        hits = store.search_hybrid("AVX2 KV 缓存", exclude_session="2026-12-31", top_k=3)
        assert len(hits) >= 1
        assert hits[0].session_id == "2026-12-20"
        assert hits[0].speaker == "Alex"
        assert "[2026-12-20 #7 · Alex]" == hits[0].citation
    finally:
        store.close()


def test_proactive_agent_event_bus_tools_rag_and_hitl(tmp_path: Path) -> None:
    store = PersistentMemoryStore(tmp_path / "agent.db")
    gs = GlossaryStore(tmp_path / "g.json")
    bus = EventBus()
    try:
        # 预置上周历史会议记录供跨会议 RAG 主动召回
        store.add_turn(
            session_id="2026-12-24",
            channel="peer",
            speaker="Alex",
            src="We agreed to freeze the OpenAI JSON schema by Friday.",
            tgt="我们同意在周五前冻结 OpenAI JSON 规范。",
            utt_id=12,
        )
        agent = ProactiveMeetingAgent(
            session_id="2026-12-31",
            event_bus=bus,
            memory_store=store,
            glossary_store=gs,
        )

        # 1) provisional=True 暂缓，等 FinalRefineEvent(done=True) 再记账，防重复触发
        bus.publish(
            FinalEvent(
                channel="peer",
                src="As we discussed last week, I'll own the Kubernetes rollout by Friday.",
                tgt="草稿",
                src_lang="en",
                tgt_lang="zh",
                utt_id=5,
                provisional=True,
                speaker="Alex",
            )
        )
        assert agent.snapshot()["action_items"] == []

        bus.publish(
            FinalRefineEvent(
                utt_id=5,
                channel="peer",
                src="As we discussed last week, I'll own the Kubernetes rollout by Friday.",
                tgt="正如上周讨论的，我来负责周五前完成 Kubernetes 上线。",
                src_lang="en",
                tgt_lang="zh",
                done=True,
                speaker="Alex",
            )
        )
        snap = agent.snapshot()
        assert len(snap["action_items"]) == 1
        assert snap["action_items"][0]["owner"] == "Alex"
        assert snap["action_items"][0]["evidence_utt_id"] == 5
        assert len(snap["rag_citations"]) >= 1
        assert any(p["src"] == "Kubernetes" for p in snap["pending_terms"])

        # 2) HITL 一键确认术语入库
        assert agent.approve_term("Kubernetes", tgt="K8s") is True
        assert any(e["src"] == "Kubernetes" and e["tgt"] == "K8s" for e in gs.list_entries())
        assert not any(p["src"] == "Kubernetes" for p in agent.snapshot()["pending_terms"])

        # 3) HTTP API 验证
        httpd, _ = serve_in_thread(
            host="127.0.0.1",
            port=0,
            state_path=tmp_path / "s.json",
            glossary_store=gs,
            memory_store=store,
            agent=agent,
        )
        port = httpd.server_address[1]
        try:
            with _LOCAL.open(f"http://127.0.0.1:{port}/api/agent/state", timeout=3.0) as resp:
                st = json.loads(resp.read().decode("utf-8"))
            assert len(st["action_items"]) == 1

            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/agent/rag",
                method="POST",
                data=json.dumps({"query": "freeze JSON schema"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with _LOCAL.open(req, timeout=3.0) as resp:
                rag = json.loads(resp.read().decode("utf-8"))
            assert len(rag["hits"]) >= 1
            assert rag["hits"][0]["session_id"] == "2026-12-24"
        finally:
            httpd.shutdown()
            httpd.server_close()
            agent.close()
    finally:
        store.close()
