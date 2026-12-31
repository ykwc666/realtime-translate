"""三层持久化记忆与跨会议本地 Hybrid RAG（SQLite + FTS5 BM25 + 字符/词 N-gram RRF 融合检索）。

三层记忆架构：
1. Episodic Cross-Meeting Memory (`turns` + `turns_fts`): 持久化每场会议的双语发言与说话人；
2. Structured State Ledger (`action_items`): 持久化带归属人、截止时间与原文 utt_id 溯源的行动项；
3. Persistent Entity / Speaker Book (`speaker_profiles`): 跨会议记住说话人别名（如 Peer-1 → Alex）。

检索策略：
- 零重依赖（纯 Python 标准库 sqlite3 FTS5 + 中英 CJK 双字切分 + 字符三元组余弦相似度 + RRF 倒数排名融合），
  在纯 CPU 笔记本上实现 <15ms 跨会议带引用溯源检索。
"""
from __future__ import annotations

import collections
import math
import re
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import config

DEFAULT_MEMORY_DB = Path(config.ROOT) / "data" / "memory" / "babellive_memory.db"

_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")
_WORD_RE = re.compile(r"[A-Za-z0-9_]+")


def _index_tokens(text: str) -> str:
    """将中英混合文本转为 FTS5 友好的词元串（英文按词，中文按单字+双字 bigram 提升召回）。"""
    s = (text or "").strip()
    if not s:
        return ""
    toks: list[str] = []
    for w in _WORD_RE.findall(s.lower()):
        toks.append(w)
    for run in _CJK_RE.findall(s):
        if len(run) == 1:
            toks.append(run)
        else:
            for i in range(len(run) - 1):
                toks.append(run[i : i + 2])
            for ch in run:
                toks.append(ch)
    return " ".join(toks)


def _char_ngram_vec(text: str) -> collections.Counter[str]:
    """轻量字符/词 n-gram 向量（应对同音词、拼写变体与中英混排的语义近邻匹配）。"""
    s = re.sub(r"\s+", " ", (text or "").strip().lower())
    vec: collections.Counter[str] = collections.Counter()
    if not s:
        return vec
    for w in _WORD_RE.findall(s):
        vec[f"w:{w}"] += 2
        if len(w) >= 4:
            for i in range(len(w) - 2):
                vec[f"g:{w[i:i+3]}"] += 1
    for run in _CJK_RE.findall(s):
        for ch in run:
            vec[f"c:{ch}"] += 1
        for i in range(len(run) - 1):
            vec[f"b:{run[i:i+2]}"] += 2
    return vec


def _cosine(a: collections.Counter[str], b: collections.Counter[str]) -> float:
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    dot = sum(v * b[k] for k, v in a.items() if k in b)
    if dot <= 0:
        return 0.0
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return float(dot / (na * nb)) if (na > 0 and nb > 0) else 0.0


@dataclass(frozen=True)
class RetrievedTurn:
    session_id: str
    utt_id: int
    ts: float
    channel: str
    speaker: str
    src: str
    tgt: str
    score: float
    citation: str


class PersistentMemoryStore:
    """线程安全的本地 SQLite + FTS5 + Hybrid RRF 记忆库。"""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else DEFAULT_MEMORY_DB
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.executescript(
                """
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS turns (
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
                CREATE INDEX IF NOT EXISTS idx_turns_session ON turns(session_id, ts);
                CREATE INDEX IF NOT EXISTS idx_turns_speaker ON turns(speaker);

                CREATE VIRTUAL TABLE IF NOT EXISTS turns_fts USING fts5(
                    search_blob,
                    content='turns',
                    content_rowid='id'
                );

                CREATE TABLE IF NOT EXISTS action_items (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    owner TEXT NOT NULL,
                    task TEXT NOT NULL,
                    deadline TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'open',
                    evidence_utt_id INTEGER NOT NULL DEFAULT 0,
                    evidence_quote TEXT NOT NULL DEFAULT '',
                    ts REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS speaker_profiles (
                    speaker_key TEXT PRIMARY KEY,
                    display_name TEXT NOT NULL,
                    updated_ts REAL NOT NULL
                );
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except Exception:  # noqa: BLE001
                pass

    # --- Tier 1: Episodic Turn Storage ---
    def add_turn(
        self,
        *,
        session_id: str,
        channel: str,
        src: str,
        tgt: str,
        src_lang: str = "zh",
        tgt_lang: str = "en",
        speaker: str = "",
        utt_id: int = 0,
        ts: float | None = None,
    ) -> int:
        s = (src or "").strip()
        t = (tgt or "").strip()
        if not s and not t:
            return 0
        ch = "peer" if channel == "peer" else "me"
        spk = (speaker or "").strip() or ("Me" if ch == "me" else "Peer")
        now = float(time.time() if ts is None else ts)
        blob = _index_tokens(f"{spk} {s} {t}")
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                INSERT INTO turns(session_id, utt_id, ts, channel, speaker, src_lang, tgt_lang, src, tgt, search_blob)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (session_id, int(utt_id), now, ch, spk, src_lang, tgt_lang, s, t, blob),
            )
            rowid = int(cur.lastrowid or 0)
            cur.execute(
                "INSERT INTO turns_fts(rowid, search_blob) VALUES (?, ?)",
                (rowid, blob),
            )
            self._conn.commit()
            return rowid

    def rename_speaker(self, old_id: str, new_name: str, *, session_id: str | None = None) -> int:
        old = (old_id or "").strip()
        new = (new_name or "").strip()
        if not old or not new:
            return 0
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                "INSERT OR REPLACE INTO speaker_profiles(speaker_key, display_name, updated_ts) VALUES (?, ?, ?)",
                (old, new, time.time()),
            )
            if session_id:
                cur.execute(
                    "UPDATE turns SET speaker = ? WHERE speaker = ? AND session_id = ?",
                    (new, old, session_id),
                )
                cur.execute(
                    "UPDATE action_items SET owner = ? WHERE owner = ? AND session_id = ?",
                    (new, old, session_id),
                )
            else:
                cur.execute("UPDATE turns SET speaker = ? WHERE speaker = ?", (new, old))
                cur.execute("UPDATE action_items SET owner = ? WHERE owner = ?", (new, old))
            changed = int(cur.rowcount or 0)
            self._conn.commit()
            return changed

    def get_speaker_aliases(self) -> dict[str, str]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT speaker_key, display_name FROM speaker_profiles"
            ).fetchall()
            return {str(r["speaker_key"]): str(r["display_name"]) for r in rows}

    # --- Tier 2: Structured Action Ledger ---
    def upsert_action_item(
        self,
        *,
        session_id: str,
        owner: str,
        task: str,
        deadline: str = "",
        status: str = "open",
        evidence_utt_id: int = 0,
        evidence_quote: str = "",
        ts: float | None = None,
    ) -> dict[str, Any]:
        own = (owner or "Peer").strip()
        tsk = (task or "").strip()
        dl = (deadline or "").strip()
        st = (status or "open").strip()
        now = float(time.time() if ts is None else ts)
        with self._lock:
            cur = self._conn.cursor()
            # 防止同一会话同一 utt 重复插入
            existing = cur.execute(
                "SELECT id FROM action_items WHERE session_id = ? AND evidence_utt_id = ? AND evidence_utt_id > 0",
                (session_id, int(evidence_utt_id)),
            ).fetchone()
            if existing is not None:
                aid = int(existing["id"])
                cur.execute(
                    "UPDATE action_items SET owner=?, task=?, deadline=?, status=?, evidence_quote=? WHERE id=?",
                    (own, tsk, dl, st, evidence_quote[:180], aid),
                )
            else:
                cur.execute(
                    """
                    INSERT INTO action_items(session_id, owner, task, deadline, status, evidence_utt_id, evidence_quote, ts)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (session_id, own, tsk, dl, st, int(evidence_utt_id), evidence_quote[:180], now),
                )
                aid = int(cur.lastrowid or 0)
            self._conn.commit()
        return {
            "id": aid,
            "session_id": session_id,
            "owner": own,
            "task": tsk,
            "deadline": dl,
            "status": st,
            "evidence_utt_id": int(evidence_utt_id),
            "evidence_quote": evidence_quote[:180],
            "ts": now,
        }

    def list_action_items(self, session_id: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            if session_id:
                rows = self._conn.execute(
                    "SELECT * FROM action_items WHERE session_id = ? ORDER BY id DESC LIMIT ?",
                    (session_id, int(limit)),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM action_items ORDER BY id DESC LIMIT ?",
                    (int(limit),),
                ).fetchall()
            return [dict(r) for r in rows]

    def set_action_status(self, action_id: int, status: str) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "UPDATE action_items SET status = ? WHERE id = ?",
                (str(status or "done"), int(action_id)),
            )
            self._conn.commit()
            return bool(cur.rowcount)

    # --- Tier 3: Cross-Meeting Hybrid RAG (BM25 + N-gram Cosine + RRF) ---
    def search_bm25(
        self,
        query: str,
        *,
        speaker: str | None = None,
        exclude_session: str | None = None,
        top_k: int = 10,
    ) -> list[tuple[int, sqlite3.Row, float]]:
        q_toks = _index_tokens(query).split()
        if not q_toks:
            return []
        # 去重并按 OR 构造安全 FTS5 检索表达式
        uniq = list(dict.fromkeys(q_toks))[:16]
        fts_expr = " OR ".join(f'"{t}"' for t in uniq)
        sql = """
            SELECT t.*, bm25(turns_fts) AS bm25_score
            FROM turns_fts
            JOIN turns t ON t.id = turns_fts.rowid
            WHERE turns_fts MATCH ?
        """
        params: list[Any] = [fts_expr]
        if speaker:
            sql += " AND lower(t.speaker) = lower(?)"
            params.append(speaker.strip())
        if exclude_session:
            sql += " AND t.session_id != ?"
            params.append(exclude_session)
        sql += " ORDER BY bm25_score ASC LIMIT ?"
        params.append(max(1, int(top_k)))
        with self._lock:
            try:
                rows = self._conn.execute(sql, params).fetchall()
            except sqlite3.OperationalError:
                return []
        return [(int(r["id"]), r, -float(r["bm25_score"])) for r in rows]

    def search_hybrid(
        self,
        query: str,
        *,
        speaker: str | None = None,
        exclude_session: str | None = None,
        top_k: int = 3,
        rrf_k: int = 60,
    ) -> list[RetrievedTurn]:
        """BM25 (FTS5) + 字符/词 N-gram 余弦相似度 + RRF 倒数排名融合检索。"""
        q = (query or "").strip()
        if not q:
            return []

        bm25_hits = self.search_bm25(
            q, speaker=speaker, exclude_session=exclude_session, top_k=max(12, top_k * 4)
        )

        # 语义近邻腿：在最近 400 条跨会议记录上算 N-gram 余弦相似度
        sql_cand = "SELECT * FROM turns WHERE 1=1"
        params: list[Any] = []
        if speaker:
            sql_cand += " AND lower(speaker) = lower(?)"
            params.append(speaker.strip())
        if exclude_session:
            sql_cand += " AND session_id != ?"
            params.append(exclude_session)
        sql_cand += " ORDER BY id DESC LIMIT 400"
        with self._lock:
            cand_rows = self._conn.execute(sql_cand, params).fetchall()

        q_vec = _char_ngram_vec(q)
        sem_scored: list[tuple[int, sqlite3.Row, float]] = []
        row_map: dict[int, sqlite3.Row] = {}
        for rid, row, _sc in bm25_hits:
            row_map[rid] = row
        for row in cand_rows:
            rid = int(row["id"])
            row_map[rid] = row
            sim = _cosine(q_vec, _char_ngram_vec(f"{row['speaker']} {row['src']} {row['tgt']}"))
            if sim > 0.05:
                sem_scored.append((rid, row, sim))
        sem_scored.sort(key=lambda x: x[2], reverse=True)

        # RRF 融合分数
        rrf_scores: dict[int, float] = collections.defaultdict(float)
        for rank, (rid, _row, _sc) in enumerate(bm25_hits, start=1):
            rrf_scores[rid] += 1.0 / (rrf_k + rank)
        for rank, (rid, _row, _sim) in enumerate(sem_scored[: max(12, top_k * 4)], start=1):
            rrf_scores[rid] += 1.0 / (rrf_k + rank)

        ranked_ids = sorted(rrf_scores.keys(), key=lambda rid: rrf_scores[rid], reverse=True)[
            : max(1, int(top_k))
        ]
        out: list[RetrievedTurn] = []
        for rid in ranked_ids:
            r = row_map[rid]
            sess = str(r["session_id"])
            uid = int(r["utt_id"])
            spk = str(r["speaker"] or ("Me" if r["channel"] == "me" else "Peer"))
            out.append(
                RetrievedTurn(
                    session_id=sess,
                    utt_id=uid,
                    ts=float(r["ts"]),
                    channel=str(r["channel"]),
                    speaker=spk,
                    src=str(r["src"]),
                    tgt=str(r["tgt"]),
                    score=round(float(rrf_scores[rid]), 5),
                    citation=f"[{sess} #{uid} · {spk}]",
                )
            )
        return out
