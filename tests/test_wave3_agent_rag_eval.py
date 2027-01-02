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


def test_sqlite_dense_embedding_migration_async_backfill_and_fallback(tmp_path: Path) -> None:
    import sqlite3
    import numpy as np
    from app.local_embedder import blob_to_vec, vec_to_blob

    # 1) float16 BLOB 往返精度
    v = np.array([0.6, 0.8, 0.0, 0.0], dtype=np.float32)
    v2 = blob_to_vec(vec_to_blob(v))
    assert v2.shape == (4,)
    assert abs(float(np.dot(v, v2)) - 1.0) < 1e-3

    # 2) 模拟无 embedding 列的旧版 SQLite 自动迁移
    db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE turns (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            utt_id INTEGER NOT NULL DEFAULT 0,
            ts REAL NOT NULL,
            channel TEXT NOT NULL,
            speaker TEXT NOT NULL DEFAULT '',
            src_lang TEXT NOT NULL DEFAULT 'zh',
            tgt_lang TEXT NOT NULL DEFAULT 'en',
            src TEXT NOT NULL DEFAULT '',
            tgt TEXT NOT NULL DEFAULT '',
            search_blob TEXT NOT NULL DEFAULT ''
        );
        CREATE VIRTUAL TABLE turns_fts USING fts5(search_blob, content='turns', content_rowid='id');
        INSERT INTO turns(session_id, utt_id, ts, channel, speaker, src, tgt, search_blob)
        VALUES ('old-sess', 1, 1.0, 'peer', 'Alex', 'trim cloud bills by thirty percent', '削减三成云开支', 'cloud bills');
        INSERT INTO turns_fts(rowid, search_blob) VALUES (1, 'cloud bills');
        """
    )
    conn.commit()
    conn.close()

    # 3) 用可控桩编码器验证零字面重合的语义检索 + 历史 backfill + 异步写入 + 无稠密降级
    class _StubEmbedder:
        def encode_passage(self, text: str) -> np.ndarray:
            if "cloud" in text or "云开支" in text:
                return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            return np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)

        def encode_passages(self, texts: list[str]) -> np.ndarray:
            return np.vstack([self.encode_passage(t) for t in texts])

        def encode_query(self, text: str) -> np.ndarray:
            if "服务器经费" in text:
                return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            return np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)

    store = PersistentMemoryStore(db_path, embedder=_StubEmbedder(), enable_dense=True)
    try:
        # 迁移自动加列并 backfill 历史记录
        assert store.backfill_embeddings() == 1
        # 异步写入一条无关干扰项
        store.add_turn(
            session_id="old-sess",
            channel="me",
            speaker="Me",
            src="今天天气真不错",
            tgt="Nice weather today",
            utt_id=2,
            embed_async=True,
        )
        store.flush_embeddings(timeout=5.0)

        # 零字面重合查询：BM25 查不到，Dense + Hybrid 精准命中第 1 名
        assert store.search_bm25("服务器经费压缩了多少") == []
        dense_hits = store.search_dense("服务器经费压缩了多少", top_k=2)
        assert len(dense_hits) >= 1 and int(dense_hits[0][1]["utt_id"]) == 1
        hyb_hits = store.search_hybrid("服务器经费压缩了多少", top_k=2, use_dense=True)
        assert len(hyb_hits) >= 1 and hyb_hits[0].utt_id == 1

        # use_dense=False 优雅降级走 BM25+N-gram
        lex_hits = store.search_hybrid("cloud bills", top_k=2, use_dense=False)
        assert len(lex_hits) >= 1 and lex_hits[0].utt_id == 1
    finally:
        store.close()


def test_agent_stage1_delegation_stage2_llm_refinement_and_ui_drawer(tmp_path: Path) -> None:
    from app.meeting_agent import extract_delegated_owner
    from app.refine_scheduler import RefineScheduler

    # 1) Stage-1 0ms 跨人头委派识别
    assert extract_delegated_owner("Bob, could you fix the Redis lock before Friday?", "", "Alex") == ("Bob", True)
    assert extract_delegated_owner("请 Alex 明天之前核对接口文档。", "", "Me") == ("Alex", True)
    assert extract_delegated_owner("让小李下周跟进压测。", "", "Me") == ("小李", True)
    assert extract_delegated_owner("I'll own the overlay fix by Friday.", "", "Alex") == ("Alex", False)

    # 2) Stage-2 异步本地 LLM GBNF 精修 + 礼让翻译精修调度器 + RAG 答案合成
    busy_checks = {"n": 0}

    def _is_busy() -> bool:
        busy_checks["n"] += 1
        return busy_checks["n"] == 1  # 第 1 次检查返回忙，验证礼让等待

    class _FakeLlm:
        model_path = "models/llm/Qwen3.5-0.8B-Q4_K_M.gguf"

        def chat_text(self, messages, **kwargs) -> str:  # noqa: ANN001
            sys_prompt = messages[0]["content"]
            user_msg = messages[1]["content"]
            if "past-meeting evidence" in sys_prompt:
                return json.dumps(
                    {
                        "answer": "上次会议决定本季度削减云端算力开支三成。",
                        "citation": "[2026-12-26 #1 · Alex]",
                    },
                    ensure_ascii=False,
                )
            if "small talk" in user_msg.lower() or "weather" in user_msg.lower():
                return json.dumps({"is_action": False, "owner": "", "task": "", "deadline": ""})
            return json.dumps(
                {
                    "is_action": True,
                    "owner": "Bob",
                    "task": "修复 Redis 分布式锁并发竞态",
                    "deadline": "Friday",
                },
                ensure_ascii=False,
            )

    store = PersistentMemoryStore(tmp_path / "s2.db", enable_dense=False)
    bus = EventBus()
    sched = RefineScheduler()
    assert sched.is_busy() is False
    try:
        store.add_turn(
            session_id="2026-12-26",
            channel="peer",
            speaker="Alex",
            src="We decided to trim cloud infrastructure bills by thirty percent.",
            tgt="我们决定削减三成云算力开支。",
            utt_id=1,
        )
        agent = ProactiveMeetingAgent(
            session_id="2027-01-02",
            event_bus=bus,
            memory_store=store,
            llm_client=_FakeLlm(),
            is_refine_busy_cb=_is_busy,
        )
        bus.publish(
            FinalEvent(
                channel="peer",
                src="Bob, could you fix the Redis lock race before Friday?",
                tgt="Bob，周五前能修好 Redis 锁吗？",
                src_lang="en",
                tgt_lang="zh",
                utt_id=10,
                speaker="Alex",
            )
        )
        bus.publish(
            FinalEvent(
                channel="peer",
                src="As we discussed last week about cloud bills, how much did we cut?",
                tgt="正如上周讨论的云开支，我们削减了多少？",
                src_lang="en",
                tgt_lang="zh",
                utt_id=11,
                speaker="Alex",
            )
        )
        agent.flush_stage2(timeout=5.0)
        snap = agent.snapshot()
        assert busy_checks["n"] >= 2
        assert snap["stage2_llm_enabled"] is True
        assert snap["stage2_refined_count"] >= 2
        assert snap["action_items"][0]["owner"] == "Bob"
        assert snap["action_items"][0]["task"] == "修复 Redis 分布式锁并发竞态"
        assert snap["action_items"][0]["stage"] == "llm_refined"
        assert any(
            "削减云端算力开支三成" in str(c.get("synthesized_answer") or "")
            for c in snap["rag_citations"]
        )

        # 3) 验证 Web 驾驶舱 Agent 抽屉 HTML + /api/session/summary 修复（返回真实 action_items）
        httpd, _ = serve_in_thread(
            host="127.0.0.1",
            port=0,
            state_path=tmp_path / "sub.json",
            memory_store=store,
            agent=agent,
        )
        port = httpd.server_address[1]
        try:
            with _LOCAL.open(f"http://127.0.0.1:{port}/", timeout=3.0) as resp:
                html = resp.read().decode("utf-8")
            assert 'id="drawerAgent"' in html
            assert 'id="btnAgent"' in html
            assert "/api/agent/rag" in html

            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/session/summary",
                method="POST",
                data=b"{}",
                headers={"Content-Type": "application/json"},
            )
            with _LOCAL.open(req, timeout=3.0) as resp:
                summ = json.loads(resp.read().decode("utf-8"))
            assert any("Bob" in a and "Redis" in a for a in summ["actions"])
        finally:
            httpd.shutdown()
            httpd.server_close()
            agent.close()
    finally:
        sched.close()
        store.close()
