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


def test_agent_delegation_owner_extraction_and_web_ui_drawer(tmp_path: Path) -> None:
    from app.meeting_agent import extract_delegated_owner

    # 1) 0ms 跨人头委派识别（含非贪婪中文人名匹配）
    assert extract_delegated_owner("Bob, could you fix the Redis lock before Friday?", "", "Alex") == ("Bob", True)
    assert extract_delegated_owner("请 Alex 明天之前核对接口文档。", "", "Me") == ("Alex", True)
    assert extract_delegated_owner("让小李下周跟进压测。", "", "Me") == ("小李", True)
    assert extract_delegated_owner("I'll own the overlay fix by Friday.", "", "Alex") == ("Alex", False)

    # 2) 验证事件驱动委派归属 + Web 驾驶舱 Agent 抽屉 HTML + /api/session/summary 修复
    store = PersistentMemoryStore(tmp_path / "ui.db", enable_dense=False)
    bus = EventBus()
    try:
        agent = ProactiveMeetingAgent(
            session_id="2027-01-02",
            event_bus=bus,
            memory_store=store,
        )
        bus.publish(
            FinalEvent(
                channel="peer",
                src="Hey Bob, could you fix the Redis lock race before Friday afternoon?",
                tgt="嘿 Bob，周五下午前能修好 Redis 锁吗？",
                src_lang="en",
                tgt_lang="zh",
                utt_id=10,
                speaker="Alex",
            )
        )
        snap = agent.snapshot()
        assert snap["action_items"][0]["owner"] == "Bob"
        assert "Friday afternoon" in snap["action_items"][0]["deadline"]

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
        store.close()


def test_rag_augmented_copilot_and_cross_meeting_voiceprint_persistence(tmp_path: Path) -> None:
    import numpy as np
    from app.context_memory import DialogueMemory
    from app.meeting_copilot import MeetingCopilot
    from app.speaker_id import OnlineSpeakerTracker

    # --- 1) RAG-Augmented Copilot：回复建议自动查跨会议记忆并注入 Prompt ---
    store = PersistentMemoryStore(tmp_path / "w2.db", enable_dense=False)
    gs = GlossaryStore(tmp_path / "g.json")
    mem = DialogueMemory(max_turns=8)
    try:
        store.add_turn(
            session_id="2026-12-26",
            channel="peer",
            speaker="Alex",
            src="We decided to trim quarterly cloud infrastructure bills by thirty percent.",
            tgt="本季度我们决定把云端算力开支削减三成。",
            utt_id=1,
        )
        mem.add_turn(
            channel="peer",
            src="How much did we trim from quarterly cloud infrastructure bills?",
            tgt="我们季度云基础设施开支削减了多少？",
            src_lang="en",
            tgt_lang="zh",
            speaker="Bob",
        )

        captured_prompts: list[str] = []

        class _CaptureLlm:
            model_path = "models/llm/Qwen3.5-0.8B-Q4_K_M.gguf"

            def chat_text(self, messages, **kwargs) -> str:  # noqa: ANN001
                captured_prompts.append(messages[1]["content"])
                return json.dumps(
                    {
                        "replies": [
                            {"style": "concise", "text": "We agreed on a 30% cut this quarter."},
                            {"style": "polite", "text": "Per our Dec 26 meeting, we set a 30% reduction."},
                            {"style": "technical", "text": "Cloud infra spend target is down 30% per [2026-12-26 #1 · Alex]."},
                        ]
                    }
                )

        cp = MeetingCopilot(
            mem, gs, llm_client=_CaptureLlm(), memory_store=store, session_id="2027-01-02"
        )
        res = cp.suggest_replies(n=3)
        assert res["used_llm"] is True
        assert len(res["rag_citations"]) >= 1
        assert res["rag_citations"][0]["citation"] == "[2026-12-26 #1 · Alex]"
        assert captured_prompts and "Past meeting facts" in captured_prompts[0]
        assert "thirty percent" in captured_prompts[0]

        # 离线回退也自动带出真实跨会议引用
        cp_off = MeetingCopilot(
            mem, gs, llm_client=None, memory_store=store, session_id="2027-01-02"
        )
        res_off = cp_off.suggest_replies(n=3)
        assert res_off["used_llm"] is False
        assert any("[2026-12-26 #1 · Alex]" in r["text"] for r in res_off["replies"])

        # --- 2) 跨会议 192 维 CAM++ 声纹持久化（杜绝次日 Bob 误占 Peer-1→Alex） ---
        rng = np.random.default_rng(7)
        alex_vec = rng.standard_normal(192).astype(np.float32)
        alex_vec /= np.linalg.norm(alex_vec)
        bob_vec = rng.standard_normal(192).astype(np.float32)
        bob_vec -= np.dot(bob_vec, alex_vec) * alex_vec  # 正交，确保为不同说话人
        bob_vec /= np.linalg.norm(bob_vec)

        # 会议 1：Alex 首次开口标为 Peer-1，随后经 HTTP API 改名为 Alex 并持久化 192 维声纹
        trk1 = OnlineSpeakerTracker(threshold=0.52)
        m1 = trk1.assign_embedding(alex_vec)
        assert m1.speaker_id == "Peer-1"

        httpd, _ = serve_in_thread(
            host="127.0.0.1",
            port=0,
            state_path=tmp_path / "sub2.json",
            memory_store=store,
            speaker_tracker_getter=lambda: trk1,
        )
        port = httpd.server_address[1]
        try:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/speakers/rename",
                method="POST",
                data=json.dumps({"id": "Peer-1", "name": "Alex"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with _LOCAL.open(req, timeout=3.0) as resp:
                rn = json.loads(resp.read().decode("utf-8"))
            assert rn["ok"] is True
            assert rn["voiceprint_saved"] is True
        finally:
            httpd.shutdown()
            httpd.server_close()

        # 同一场会议 Alex 再次发言直接输出 Alex
        alex_noisy = alex_vec + 0.08 * rng.standard_normal(192).astype(np.float32)
        alex_noisy /= np.linalg.norm(alex_noisy)
        assert trk1.assign_embedding(alex_noisy).speaker_id == "Alex"

        # 会议 2：新建 tracker 并加载持久化声纹；Bob 先开口不会冒领 Alex，而是拿到 Peer-1；Alex 后开口直接认出本人！
        saved_vps = store.list_speaker_voiceprints()
        assert len(saved_vps) == 1 and saved_vps[0][0] == "Alex"
        assert saved_vps[0][1].shape == (192,)

        trk2 = OnlineSpeakerTracker(threshold=0.52)
        assert trk2.seed_profiles(saved_vps) == 1
        assert trk2.assign_embedding(bob_vec).speaker_id == "Peer-1"
        assert trk2.assign_embedding(alex_noisy).speaker_id == "Alex"
    finally:
        store.close()


def test_rag_multi_signal_gate_blocks_off_topic_chitchat(tmp_path: Path) -> None:
    """多信号自适应门禁：全库无关闲聊（中/英）必须 0 误召回，彻底修复 Min-Max 矮子里拔将军漏洞。"""
    from app.context_memory import DialogueMemory
    from app.meeting_copilot import MeetingCopilot
    from app.memory_store import RetrievedTurn, filter_relevant_hits

    # 1) 纯函数契约验证：即使融合分被 Min-Max 拉伸到 0.65，低绝对分或低背景 Z-Score 必须拦截
    fake_chitchat = [
        RetrievedTurn(
            session_id="2026-12-20",
            utt_id=1,
            ts=100.0,
            channel="peer",
            speaker="Alex",
            src="We finalized v2.4 launch date.",
            tgt="我们敲定了 v2.4 发布日期。",
            score=0.65,
            citation="[2026-12-20 #1 · Alex]",
            raw_dense=0.832,
            raw_bm25=0.0,
            dense_z=1.95,
            dense_margin=0.011,
            bg_count=10,
        )
    ]
    assert filter_relevant_hits(fake_chitchat, has_dense=True) == []

    # 2) Elbow Cut 验证：Top-1 强命中 + Top-2 断崖下跌，只保留 Top-1
    fake_elbow = [
        RetrievedTurn(
            session_id="2026-12-20",
            utt_id=1,
            ts=100.0,
            channel="peer",
            speaker="Alex",
            src="v2.4 launch date June 15 budget $50k",
            tgt="v2.4 发布日期 6 月 15 日预算 5 万美元",
            score=0.89,
            citation="[2026-12-20 #1 · Alex]",
            raw_dense=0.895,
            raw_bm25=6.2,
            dense_z=4.8,
            dense_margin=0.06,
            bg_count=10,
        ),
        RetrievedTurn(
            session_id="2026-12-20",
            utt_id=2,
            ts=101.0,
            channel="me",
            speaker="Me",
            src="I will send latency report Friday",
            tgt="周五前发压测报告",
            score=0.61,
            citation="[2026-12-20 #2 · Me]",
            raw_dense=0.835,
            raw_bm25=2.1,
            dense_z=2.6,
            dense_margin=0.026,
            bg_count=10,
        ),
    ]
    kept = filter_relevant_hits(fake_elbow, has_dense=True)
    assert len(kept) == 1 and kept[0].utt_id == 1

    # 3) 端到端真实库验证（若本地已下载 e5-small 则走真向量检索）
    store = PersistentMemoryStore(tmp_path / "gate.db", enable_dense=True)
    gs = GlossaryStore(tmp_path / "g.json")
    try:
        rows = [
            ("2026-12-20", 1, "Alex", "We decided to keep f16 KV cache on AVX2 CPUs because q8 KV was slower.", "我们在 AVX2 CPU 上保留 f16 KV 缓存。"),
            ("2026-12-20", 2, "Bob", "The canary deployment rollback threshold is set to p99 latency above 200ms.", "灰度回滚阈值设为 p99 超过 200ms。"),
            ("2026-12-22", 1, "Alex", "We finalized the v2.4 launch date for June 15, 2026 with a $50,000 budget cap.", "我们定好 v2.4 发布日期 2026-06-15，预算上限 5 万美元。"),
            ("2026-12-22", 2, "Bob", "Redis segmented locks cut cold-cache database queries from 16 down to 1.", "Redis 分段锁把冷缓存回源从 16 次降到 1 次。"),
            ("2026-12-24", 1, "Me", "我们禁用了剧毒有机磷药剂并强制要求五天采收间隔期。", "We prohibited toxic organophosphate chemicals and enforced a five-day harvest buffer."),
            ("2026-12-24", 2, "Bob", "Circuit breaker opens after three failures within sixty seconds.", "熔断器 60 秒失败 3 次触发。"),
        ]
        for sid, uid, spk, s, t in rows:
            store.add_turn(
                session_id=sid,
                utt_id=uid,
                channel="peer" if spk != "Me" else "me",
                speaker=spk,
                src=s,
                tgt=t,
            )

        for chitchat in [
            "今天午饭吃什么？",
            "What is the weather like tomorrow?",
            "咖啡凉了，我去倒杯水。",
            "Happy birthday to you!",
        ]:
            mem = DialogueMemory(max_turns=4)
            mem.add_turn(channel="peer", src_lang="zh", tgt_lang="en", src=chitchat, tgt="", speaker="Alex")
            cp = MeetingCopilot(mem, gs, llm_client=None, memory_store=store, session_id="2026-12-31")
            res = cp.suggest_replies(n=3)
            assert res["rag_citations"] == [], f"Off-topic query leaked citation: {chitchat} -> {res['rag_citations']}"

        # 真实业务追问仍能精准命中唯一对应历史事实
        mem_ok = DialogueMemory(max_turns=4)
        mem_ok.add_turn(
            channel="peer",
            src_lang="en",
            tgt_lang="zh",
            src="When is the v2.4 launch date and what is the budget cap?",
            tgt="v2.4 发布日期和预算上限是多少？",
            speaker="Alex",
        )
        cp_ok = MeetingCopilot(mem_ok, gs, llm_client=None, memory_store=store, session_id="2026-12-31")
        res_ok = cp_ok.suggest_replies(n=3)
        assert len(res_ok["rag_citations"]) == 1
        assert "June 15" in res_ok["rag_citations"][0]["src"]
    finally:
        store.close()


def test_plan2_glossary_agent_lifecycle_ask_agent_and_security(tmp_path: Path) -> None:
    """回归覆盖 Plan 2 关键修复：术语边界防破词、改名限 session 防脏库、否定/完工状态机、ask_agent 与本机防 CSRF。"""
    import urllib.error

    # 1) 术语 apply_exact_hints 词边界 + lang=any 双向匹配
    gs = GlossaryStore(tmp_path / "g2.json")
    gs.add("AI", "人工智能", lang="any")
    gs.add("canary deployment", "灰度发布", lang="any")
    out = gs.apply_exact_hints("AI is said to work well.", "AI is said to work well.")
    assert "人工智能" in out and "said" in out and "s人工智能d" not in out
    rev_hits = gs.match_relevant("我们明天上线灰度发布方案")
    assert any(h["src"] == "灰度发布" and h["tgt"] == "canary deployment" for h in rev_hits)

    # 2) 改名按 session_id 隔离，绝不污染历史会议里的匿名 Peer-1
    store = PersistentMemoryStore(tmp_path / "scoped.db")
    bus = EventBus()
    try:
        store.add_turn(
            session_id="2026-12-01",
            utt_id=1,
            channel="peer",
            speaker="Peer-1",
            src="Old meeting speaker said hello.",
            tgt="旧会议说话人打招呼。",
        )
        store.add_turn(
            session_id="2026-12-31",
            utt_id=1,
            channel="peer",
            speaker="Peer-1",
            src="Current meeting Alex owns the Redis lock fix.",
            tgt="当前会议 Alex 负责修 Redis 锁。",
        )
        store.rename_speaker("Peer-1", "Alex", session_id="2026-12-31")
        old_hits = store.search_hybrid("Old meeting speaker", top_k=2, use_dense=False)
        assert old_hits and old_hits[0].speaker == "Peer-1"
        new_hits = store.search_hybrid("Alex Redis lock", top_k=2, use_dense=False)
        assert new_hits and new_hits[0].speaker == "Alex"

        # 3) Agent 否定/闲聊防误报 + 完工自动关闭行动项 + ask_agent 多步工具调用轨迹
        agent = ProactiveMeetingAgent(
            session_id="2026-12-31",
            event_bus=bus,
            memory_store=store,
            glossary_store=gs,
        )
        # 否定与闲聊不应生成行动项或决议
        bus.publish(FinalEvent(channel="peer", src="I won't fix that today.", tgt="我今天不修那个。", src_lang="en", tgt_lang="zh", utt_id=10, speaker="Alex"))
        bus.publish(FinalEvent(channel="me", src="下周放假我们休息吧。", tgt="Next week is a holiday.", src_lang="zh", tgt_lang="en", utt_id=11, speaker="Me"))
        assert agent.snapshot()["action_items"] == []

        # 正常委派 + 完工自动关闭
        bus.publish(FinalEvent(channel="peer", src="Bob, could you fix the Redis lock race before Friday?", tgt="Bob，周五前修一下 Redis 锁竞态？", src_lang="en", tgt_lang="zh", utt_id=12, speaker="Alex"))
        snap1 = agent.snapshot()
        assert len(snap1["action_items"]) == 1 and snap1["action_items"][0]["owner"] == "Bob"
        assert snap1["action_items"][0]["status"] == "open"

        bus.publish(FinalEvent(channel="peer", src="I finished the Redis lock race fix.", tgt="我把 Redis 锁竞态修好了。", src_lang="en", tgt_lang="zh", utt_id=13, speaker="Bob"))
        snap2 = agent.snapshot()
        assert len(snap2["action_items"]) == 1 and snap2["action_items"][0]["status"] == "done"

        # Deliberative Tool-Calling ask_agent + HTTP /api/agent/ask + CSRF Origin 防护
        httpd, _ = serve_in_thread(
            host="127.0.0.1",
            port=0,
            state_path=tmp_path / "sec.json",
            memory_store=store,
            agent=agent,
        )
        port = httpd.server_address[1]
        try:
            req_ask = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/agent/ask",
                method="POST",
                data=json.dumps({"question": "What action items does Bob have?"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with _LOCAL.open(req_ask, timeout=5.0) as resp:
                asked = json.loads(resp.read().decode("utf-8"))
            assert asked["answer"] and len(asked["trace"]) >= 1

            # 跨站恶意 Origin 必须返回 403
            req_csrf = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/copilot/speak",
                method="POST",
                data=json.dumps({"text": "pwned", "lang": "en"}).encode("utf-8"),
                headers={"Origin": "https://evil.example.com", "Content-Type": "text/plain"},
            )
            try:
                _LOCAL.open(req_csrf, timeout=3.0)
                raise AssertionError("Cross-origin POST should be rejected with 403")
            except urllib.error.HTTPError as exc:
                assert exc.code == 403
        finally:
            httpd.shutdown()
            httpd.server_close()
        agent.close()
    finally:
        store.close()
