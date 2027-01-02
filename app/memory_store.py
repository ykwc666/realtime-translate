"""三层持久化记忆与跨会议本地 Hybrid RAG（SQLite + FTS5 BM25 + INT8 ONNX 稠密向量标定融合检索）。

三层记忆架构：
1. Episodic Cross-Meeting Memory (`turns` + `turns_fts` + `turns.embedding BLOB`): 持久化每场会议的双语发言、说话人与 384 维 float16 归一化句向量；
2. Structured State Ledger (`action_items` + `decisions`): 持久化带归属人、截止时间与原文 utt_id 溯源的行动项与关键决议；
3. Persistent Entity / Speaker Book (`speaker_profiles`): 跨会议记住说话人别名与 192 维声纹（如 Peer-1 → Alex）。

检索策略：
- 单文件 SQLite WAL 零外部服务（ACID 事务一致，busy_timeout=5000, synchronous=NORMAL）：
  - 默认双腿标定融合（2-leg calibrated hybrid fusion）：
    1) 第 1 腿：FTS5 BM25（精准锚定专有名词、版本号、人名、数字，双语优先保留词元与中文双字 bigram）；
    2) 第 2 腿：本地多语种 INT8 ONNX Embedding 精确余弦检索（`multilingual-e5-small`，搞定零字面重合的同义改写与中英跨语言语义检索）+ 全库鲁棒背景中位数/MAD Z-Score 门禁；
    3) 经标定相对分凸组合融合（叠加温和时间衰减平局加权）；
  - 若本地未下载 Embedding 模型或显式 `use_dense=False`，自动平滑降级为 BM25 + 字符/词 N-gram RRF 两路融合。
"""
from __future__ import annotations

import collections
import math
import queue
import re
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import config
from .local_embedder import (
    blob_to_vec,
    get_default_embedder,
    has_default_embedder_files,
    vec_to_blob,
)

DEFAULT_MEMORY_DB = Path(config.ROOT) / "data" / "memory" / "babellive_memory.db"

_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")
_WORD_RE = re.compile(r"[A-Za-z0-9_]+")
_EN_STOPWORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "to", "of",
    "in", "on", "at", "for", "and", "or", "if", "it", "we", "our", "they",
    "do", "does", "did", "how", "what", "why", "when", "where", "who", "with",
    "by", "as", "from", "that", "this", "can", "will", "not",
})
_ZH_STOPCHARS = frozenset("的了是在我你他她它们这那什么怎么为啥如何多少呢吗吧啊呀哦嗯有和与及把被让给对从到")


def _tokenize_buckets(text: str) -> tuple[list[str], list[str], list[str]]:
    """将中英混合文本按优先级分桶：ASCII/数字词元 > 中文双字 bigram > 中文非停用单字。"""
    s = (text or "").strip()
    if not s:
        return [], [], []
    ascii_toks: list[str] = []
    for w in _WORD_RE.findall(s.lower()):
        if w not in _EN_STOPWORDS:
            ascii_toks.append(w)
    cjk_bigrams: list[str] = []
    cjk_unigrams: list[str] = []
    for run in _CJK_RE.findall(s):
        if len(run) == 1:
            if run not in _ZH_STOPCHARS:
                cjk_unigrams.append(run)
        else:
            for i in range(len(run) - 1):
                bg = run[i : i + 2]
                if not (bg[0] in _ZH_STOPCHARS and bg[1] in _ZH_STOPCHARS):
                    cjk_bigrams.append(bg)
            for ch in run:
                if ch not in _ZH_STOPCHARS:
                    cjk_unigrams.append(ch)
    return ascii_toks, cjk_bigrams, cjk_unigrams


def _index_tokens(text: str) -> str:
    """将中英混合文本转为 FTS5 友好的词元串（ASCII 与中文双字 bigram 排在单字之前）。"""
    ascii_toks, cjk_bigrams, cjk_unigrams = _tokenize_buckets(text)
    if not ascii_toks and not cjk_bigrams and not cjk_unigrams:
        return ""
    return " ".join(ascii_toks + cjk_bigrams + cjk_unigrams)


def _bm25_query_tokens(query: str, *, max_tokens: int = 32) -> list[str]:
    """为 FTS5 OR 查询构造去重词元列表（上限 32），保证双语查询不会截断中文或尾部关键词。"""
    ascii_toks, cjk_bigrams, cjk_unigrams = _tokenize_buckets(query)
    u_ascii = list(dict.fromkeys(ascii_toks))
    u_bi = list(dict.fromkeys(cjk_bigrams))
    u_uni = list(dict.fromkeys(cjk_unigrams))

    cap = max(1, int(max_tokens))
    out: list[str] = []
    seen: set[str] = set()

    def _add(items: list[str], limit: int) -> None:
        added = 0
        for tok in items:
            if len(out) >= cap or added >= limit:
                break
            if tok not in seen:
                seen.add(tok)
                out.append(tok)
                added += 1

    if u_ascii and u_bi:
        half = max(1, cap // 2)
        _add(u_ascii, half)
        _add(u_bi, half)
        _add(u_ascii, cap)
        _add(u_bi, cap)
    else:
        _add(u_ascii, cap)
        _add(u_bi, cap)
    _add(u_uni, cap)
    return out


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
    raw_dense: float = 0.0
    raw_bm25: float = 0.0
    dense_z: float = 0.0
    dense_margin: float = 0.0
    bg_count: int = 0


def filter_relevant_hits(
    hits: list[RetrievedTurn],
    *,
    has_dense: bool = True,
) -> list[RetrievedTurn]:
    """多信号自适应相关性门禁（全库鲁棒背景中位数/MAD Z-Score + 绝对底线 + 悬崖截断，+0 ms）：

    1. 绝对语义底线（防各向异性低分漂移）：raw_dense >= 0.815（或无向量高 BM25 >= 5.0）；
    2. 全库鲁棒背景显著性（抗同主题稀释与中英文余弦基线差异）：
       - 语料 >= 4 条时，要求满足以下之一：
         a) 强关键词命中：raw_bm25 >= 4.0；
         b) 词面 + 语义双确认：raw_bm25 >= 2.0 且 dense_z >= 2.4；
         c) 同主题纯库高绝对分 + 词面确认：raw_bm25 > 0.0 且 raw_dense >= 0.875；
         d) 零词面纯语义显著离群峰：dense_z >= 3.15 且 dense_margin >= 0.038；
       - 极小库（1~3 条无统计背景）退化为 raw_bm25 >= 2.5 或 raw_dense >= 0.84；
    3. 悬崖截断（Elbow / Margin Cut）：Top-2+ 必须贴近 Top-1（raw_dense 差 <= 0.035 且融合分 >= 0.78 * top1）。
    """
    if not hits:
        return []
    if not has_dense:
        kept_lex: list[RetrievedTurn] = []
        for h in hits:
            if float(h.score) < 0.015:
                continue
            if kept_lex and float(h.score) < float(kept_lex[0].score) * 0.75:
                continue
            kept_lex.append(h)
        return kept_lex

    kept: list[RetrievedTurn] = []
    for h in hits:
        d = float(h.raw_dense)
        bm = float(h.raw_bm25)
        if d <= 0.0:
            # 仅 BM25 命中但未进 Dense Top-K：要求极高专词分
            passed = bm >= 5.0
        elif d < 0.815:
            # 英文查询余弦基线偏低（~0.73），若同时具备强专词 BM25 + 极高全库 Z-Score 离群峰则放行
            passed = (d >= 0.79 and bm >= 2.5 and float(h.dense_z) >= 3.5)
        elif int(h.bg_count) >= 4:
            passed = (
                bm >= 4.0
                or (bm >= 2.0 and float(h.dense_z) >= 2.4)
                or (bm > 0.0 and d >= 0.875)
                or (float(h.dense_z) >= 3.15 and float(h.dense_margin) >= 0.038)
            )
        else:
            passed = (bm >= 2.5) or (d >= 0.84)

        if not passed:
            continue
        if kept:
            top1 = kept[0]
            if d > 0.0 and float(top1.raw_dense) > 0.0 and d < float(top1.raw_dense) - 0.035:
                continue
            if float(h.score) < float(top1.score) * 0.78:
                continue
        kept.append(h)
    return kept


class PersistentMemoryStore:
    """线程安全的本地 SQLite + FTS5 + INT8 ONNX 稠密向量 + Hybrid RRF 记忆库。"""

    def __init__(
        self,
        db_path: Path | str | None = None,
        *,
        embedder: Any | None = None,
        enable_dense: bool = True,
    ) -> None:
        self.db_path = Path(db_path) if db_path is not None else DEFAULT_MEMORY_DB
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._closed = False
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._enable_dense = bool(enable_dense)
        self._explicit_embedder = embedder
        self._embed_q: queue.Queue[tuple[int, str] | None] | None = None
        self._embed_worker: threading.Thread | None = None
        self._init_schema()

    def _get_embedder(self) -> Any | None:
        if not self._enable_dense:
            return None
        if self._explicit_embedder is not None:
            return self._explicit_embedder
        return get_default_embedder()

    @property
    def has_dense_embedder(self) -> bool:
        return self._get_embedder() is not None

    def _ensure_embed_worker(self) -> queue.Queue[tuple[int, str] | None] | None:
        with self._lock:
            if self._closed:
                return None
            if self._embed_q is None:
                self._embed_q = queue.Queue(maxsize=256)
                self._embed_worker = threading.Thread(
                    target=self._embed_worker_loop,
                    name="memory-embed-worker",
                    daemon=True,
                )
                self._embed_worker.start()
            return self._embed_q

    def _embed_worker_loop(self) -> None:
        assert self._embed_q is not None
        while True:
            item = self._embed_q.get()
            try:
                if item is None:
                    return
                rowid, text = item
                if self._closed:
                    continue
                emb = self._get_embedder()
                if emb is None:
                    continue
                vec = emb.encode_passage(text)
                blob = vec_to_blob(vec)
                with self._lock:
                    if not self._closed:
                        with self._conn:
                            self._conn.execute(
                                "UPDATE turns SET embedding = ? WHERE id = ?",
                                (blob, int(rowid)),
                            )
            except Exception:  # noqa: BLE001
                pass
            finally:
                self._embed_q.task_done()

    def flush_embeddings(self, timeout: float = 10.0) -> None:
        """等待异步向量化队列全部落库（供测试或评测调用）。"""
        with self._lock:
            q = self._embed_q
        if q is None:
            return
        deadline = time.perf_counter() + max(0.1, float(timeout))
        while q.unfinished_tasks > 0 and time.perf_counter() < deadline:
            time.sleep(0.01)

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA busy_timeout = 5000")
            self._conn.execute("PRAGMA journal_mode = WAL")
            self._conn.execute("PRAGMA synchronous = NORMAL")
            cur = self._conn.cursor()
            cur.executescript(
                """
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
                    search_blob TEXT NOT NULL DEFAULT '',
                    embedding BLOB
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

                CREATE TABLE IF NOT EXISTS decisions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    owner TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    evidence_utt_id INTEGER DEFAULT 0,
                    ts REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_decisions_session ON decisions(session_id, ts);

                CREATE TABLE IF NOT EXISTS speaker_profiles (
                    speaker_key TEXT PRIMARY KEY,
                    display_name TEXT NOT NULL,
                    updated_ts REAL NOT NULL,
                    voiceprint BLOB
                );
                """
            )
            # 兼容旧库自动迁移：补齐 turns.embedding BLOB 与 speaker_profiles.voiceprint BLOB
            cols = {str(r[1]) for r in cur.execute("PRAGMA table_info(turns)").fetchall()}
            if "embedding" not in cols:
                cur.execute("ALTER TABLE turns ADD COLUMN embedding BLOB")
            sp_cols = {str(r[1]) for r in cur.execute("PRAGMA table_info(speaker_profiles)").fetchall()}
            if "voiceprint" not in sp_cols:
                cur.execute("ALTER TABLE speaker_profiles ADD COLUMN voiceprint BLOB")
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            q = self._embed_q
            worker = self._embed_worker
        if q is not None:
            try:
                q.put_nowait(None)
            except queue.Full:
                try:
                    q.get_nowait()
                    q.task_done()
                except queue.Empty:
                    pass
                try:
                    q.put_nowait(None)
                except Exception:  # noqa: BLE001
                    pass
            except Exception:  # noqa: BLE001
                pass
        if worker is not None and worker.is_alive():
            worker.join(timeout=2.0)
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
        embed_async: bool = False,
    ) -> int:
        if self._closed:
            return 0
        s = (src or "").strip()
        t = (tgt or "").strip()
        if not s and not t:
            return 0
        ch = "peer" if channel == "peer" else "me"
        spk = (speaker or "").strip() or ("Me" if ch == "me" else "Peer")
        now = float(time.time() if ts is None else ts)
        blob = _index_tokens(f"{spk} {s} {t}")
        embed_text = f"{spk}: {s}" + (f" | {t}" if t and t != s else "")

        emb_blob: bytes | None = None
        if self._enable_dense and not embed_async:
            emb = self._get_embedder()
            if emb is not None:
                try:
                    emb_blob = vec_to_blob(emb.encode_passage(embed_text))
                except Exception:  # noqa: BLE001
                    emb_blob = None

        with self._lock:
            if self._closed:
                return 0
            with self._conn:
                cur = self._conn.cursor()
                cur.execute(
                    """
                    INSERT INTO turns(session_id, utt_id, ts, channel, speaker, src_lang, tgt_lang, src, tgt, search_blob, embedding)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (session_id, int(utt_id), now, ch, spk, src_lang, tgt_lang, s, t, blob, emb_blob),
                )
                rowid = int(cur.lastrowid or 0)
                cur.execute(
                    "INSERT INTO turns_fts(rowid, search_blob) VALUES (?, ?)",
                    (rowid, blob),
                )

        # 异步路径不阻塞调用线程：不在主线程冷加载 ONNX，仅做 O(1) 文件检测后推给后台单 Worker
        if (
            self._enable_dense
            and embed_async
            and rowid > 0
            and not self._closed
            and (self._explicit_embedder is not None or has_default_embedder_files())
        ):
            q = self._ensure_embed_worker()
            if q is not None:
                try:
                    q.put_nowait((rowid, embed_text))
                except queue.Full:
                    pass
        return rowid

    def backfill_embeddings(self, batch_size: int = 32) -> int:
        """为历史尚未计算向量的 turns 批量补算并写入 SQLite embedding BLOB。"""
        if self._closed:
            return 0
        emb = self._get_embedder()
        if emb is None:
            return 0
        with self._lock:
            if self._closed:
                return 0
            rows = self._conn.execute(
                "SELECT id, speaker, src, tgt FROM turns WHERE embedding IS NULL ORDER BY id ASC"
            ).fetchall()
        if not rows:
            return 0
        updated = 0
        bs = max(1, int(batch_size))
        for i in range(0, len(rows), bs):
            chunk = rows[i : i + bs]
            texts = [
                f"{r['speaker']}: {r['src']}" + (f" | {r['tgt']}" if r["tgt"] and r["tgt"] != r["src"] else "")
                for r in chunk
            ]
            vecs = emb.encode_passages(texts)
            pairs = [(vec_to_blob(vecs[j]), int(chunk[j]["id"])) for j in range(len(chunk))]
            with self._lock:
                if self._closed:
                    break
                with self._conn:
                    self._conn.executemany("UPDATE turns SET embedding = ? WHERE id = ?", pairs)
            updated += len(pairs)
        return updated

    def rename_speaker(
        self,
        old_id: str,
        new_name: str,
        *,
        session_id: str | None = None,
        voiceprint: np.ndarray | None = None,
    ) -> int:
        if self._closed:
            return 0
        old = (old_id or "").strip()
        new = (new_name or "").strip()
        if not old or not new:
            return 0
        vp_blob: bytes | None = None
        if voiceprint is not None:
            arr = np.asarray(voiceprint, dtype=np.float32).reshape(-1)
            norm = float(np.linalg.norm(arr))
            if arr.size > 0 and norm > 1e-8 and np.isfinite(norm):
                vp_blob = vec_to_blob(arr / norm)
        now = time.time()
        with self._lock:
            if self._closed:
                return 0
            with self._conn:
                cur = self._conn.cursor()
                if vp_blob is not None:
                    # 声纹以具名 display_name 为键持久化，避免跨会议时匿名标签 Peer-1 被他人误占
                    cur.execute(
                        "INSERT OR REPLACE INTO speaker_profiles(speaker_key, display_name, updated_ts, voiceprint) "
                        "VALUES (?, ?, ?, ?)",
                        (new, new, now, vp_blob),
                    )
                # 保留本次会话的别名映射（若原旧键无声纹则不覆盖已有具名声纹）
                cur.execute(
                    "INSERT INTO speaker_profiles(speaker_key, display_name, updated_ts, voiceprint) "
                    "VALUES (?, ?, ?, ?) "
                    "ON CONFLICT(speaker_key) DO UPDATE SET "
                    "display_name = excluded.display_name, updated_ts = excluded.updated_ts, "
                    "voiceprint = COALESCE(excluded.voiceprint, speaker_profiles.voiceprint)",
                    (old, new, now, vp_blob),
                )
                if session_id:
                    turn_rows = cur.execute(
                        "SELECT id, src, tgt, search_blob FROM turns WHERE speaker = ? AND session_id = ?",
                        (old, session_id),
                    ).fetchall()
                else:
                    turn_rows = cur.execute(
                        "SELECT id, src, tgt, search_blob FROM turns WHERE speaker = ?",
                        (old,),
                    ).fetchall()

                turns_changed = 0
                for tr in turn_rows:
                    rid = int(tr["id"])
                    old_blob = str(tr["search_blob"] or "")
                    new_blob = _index_tokens(f"{new} {tr['src'] or ''} {tr['tgt'] or ''}")
                    cur.execute(
                        "INSERT INTO turns_fts(turns_fts, rowid, search_blob) VALUES('delete', ?, ?)",
                        (rid, old_blob),
                    )
                    cur.execute(
                        "UPDATE turns SET speaker = ?, search_blob = ? WHERE id = ?",
                        (new, new_blob, rid),
                    )
                    cur.execute(
                        "INSERT INTO turns_fts(rowid, search_blob) VALUES (?, ?)",
                        (rid, new_blob),
                    )
                    turns_changed += 1

                if session_id:
                    cur.execute(
                        "UPDATE action_items SET owner = ? WHERE owner = ? AND session_id = ?",
                        (new, old, session_id),
                    )
                    actions_changed = int(cur.rowcount or 0)
                    cur.execute(
                        "UPDATE decisions SET owner = ? WHERE owner = ? AND session_id = ?",
                        (new, old, session_id),
                    )
                    decisions_changed = int(cur.rowcount or 0)
                else:
                    cur.execute("UPDATE action_items SET owner = ? WHERE owner = ?", (new, old))
                    actions_changed = int(cur.rowcount or 0)
                    cur.execute("UPDATE decisions SET owner = ? WHERE owner = ?", (new, old))
                    decisions_changed = int(cur.rowcount or 0)
            return turns_changed + actions_changed + decisions_changed

    def list_speaker_voiceprints(self) -> list[tuple[str, np.ndarray]]:
        """读取所有跨会议持久化的具名 192 维声纹（按 display_name 去重取最新）。"""
        with self._lock:
            if self._closed:
                return []
            rows = self._conn.execute(
                "SELECT display_name, voiceprint FROM speaker_profiles "
                "WHERE voiceprint IS NOT NULL ORDER BY updated_ts DESC"
            ).fetchall()
        seen: set[str] = set()
        out: list[tuple[str, np.ndarray]] = []
        for r in rows:
            name = str(r["display_name"] or "").strip()
            blob = r["voiceprint"]
            if not name or not blob or name in seen:
                continue
            seen.add(name)
            out.append((name, blob_to_vec(blob)))
        return out

    def get_speaker_aliases(self) -> dict[str, str]:
        with self._lock:
            if self._closed:
                return {}
            rows = self._conn.execute(
                "SELECT speaker_key, display_name FROM speaker_profiles"
            ).fetchall()
            return {str(r["speaker_key"]): str(r["display_name"]) for r in rows}

    def get_speaker_profile(self, name: str) -> dict[str, Any]:
        """聚合查询说话人的跨会议画像（别名、声纹、发言统计、最近发言、待办与决议）。"""
        target = (name or "").strip()
        if not target or self._closed:
            return {}
        with self._lock:
            if self._closed:
                return {}
            prof_rows = self._conn.execute(
                "SELECT speaker_key, display_name, voiceprint FROM speaker_profiles "
                "WHERE lower(speaker_key) = lower(?) OR lower(display_name) = lower(?)",
                (target, target),
            ).fetchall()
            resolved = target
            aliases: list[str] = []
            has_vp = False
            for pr in prof_rows:
                dn = str(pr["display_name"] or "").strip()
                sk = str(pr["speaker_key"] or "").strip()
                if dn and sk.lower() == target.lower():
                    resolved = dn
                if sk and sk not in aliases:
                    aliases.append(sk)
                if pr["voiceprint"] is not None:
                    has_vp = True

            turn_cnt_row = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM turns WHERE lower(speaker) = lower(?)",
                (resolved,),
            ).fetchone()
            turn_count = int(turn_cnt_row["cnt"]) if turn_cnt_row else 0

            sess_rows = self._conn.execute(
                "SELECT session_id, MAX(ts) AS last_ts FROM turns "
                "WHERE lower(speaker) = lower(?) GROUP BY session_id ORDER BY last_ts DESC LIMIT 20",
                (resolved,),
            ).fetchall()
            sessions = [str(r["session_id"]) for r in sess_rows]

            recent_rows = self._conn.execute(
                "SELECT session_id, utt_id, ts, speaker, src, tgt FROM turns "
                "WHERE lower(speaker) = lower(?) ORDER BY ts DESC, id DESC LIMIT 5",
                (resolved,),
            ).fetchall()
            recent_turns = [
                {
                    "session_id": str(r["session_id"]),
                    "utt_id": int(r["utt_id"]),
                    "ts": float(r["ts"]),
                    "speaker": str(r["speaker"]),
                    "src": str(r["src"]),
                    "tgt": str(r["tgt"]),
                    "citation": f"[{r['session_id']} #{int(r['utt_id'])} · {r['speaker']}]",
                }
                for r in recent_rows
            ]

            action_rows = self._conn.execute(
                "SELECT * FROM action_items WHERE lower(owner) = lower(?) ORDER BY id DESC LIMIT 20",
                (resolved,),
            ).fetchall()
            dec_rows = self._conn.execute(
                "SELECT * FROM decisions WHERE lower(owner) = lower(?) ORDER BY id DESC LIMIT 20",
                (resolved,),
            ).fetchall()

        return {
            "name": resolved,
            "aliases": aliases,
            "has_voiceprint": has_vp,
            "turn_count": turn_count,
            "sessions": sessions,
            "recent_turns": recent_turns,
            "action_items": [dict(r) for r in action_rows],
            "decisions": [dict(r) for r in dec_rows],
        }

    # --- Tier 2: Structured Action & Decision Ledger ---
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
        if self._closed:
            return {}
        own = (owner or "Peer").strip()
        tsk = (task or "").strip()
        dl = (deadline or "").strip()
        st = (status or "open").strip()
        now = float(time.time() if ts is None else ts)
        with self._lock:
            if self._closed:
                return {}
            with self._conn:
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
            if self._closed:
                return []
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
            if self._closed:
                return False
            with self._conn:
                cur = self._conn.execute(
                    "UPDATE action_items SET status = ? WHERE id = ?",
                    (str(status or "done"), int(action_id)),
                )
                return bool(cur.rowcount)

    def add_decision(
        self,
        *,
        session_id: str,
        owner: str,
        summary: str,
        evidence_utt_id: int = 0,
        ts: float | None = None,
    ) -> dict[str, Any]:
        """持久化关键会议决议（同一会话同一 utt_id 幂等覆盖）。"""
        if self._closed:
            return {}
        own = (owner or "Peer").strip()
        summ = (summary or "").strip()[:240]
        if not summ:
            return {}
        now = float(time.time() if ts is None else ts)
        with self._lock:
            if self._closed:
                return {}
            with self._conn:
                cur = self._conn.cursor()
                existing = cur.execute(
                    "SELECT id FROM decisions WHERE session_id = ? AND evidence_utt_id = ? AND evidence_utt_id > 0",
                    (session_id, int(evidence_utt_id)),
                ).fetchone()
                if existing is not None:
                    did = int(existing["id"])
                    cur.execute(
                        "UPDATE decisions SET owner = ?, summary = ?, ts = ? WHERE id = ?",
                        (own, summ, now, did),
                    )
                else:
                    cur.execute(
                        "INSERT INTO decisions(session_id, owner, summary, evidence_utt_id, ts) VALUES (?, ?, ?, ?, ?)",
                        (session_id, own, summ, int(evidence_utt_id), now),
                    )
                    did = int(cur.lastrowid or 0)
        return {
            "id": did,
            "session_id": session_id,
            "owner": own,
            "summary": summ,
            "evidence_utt_id": int(evidence_utt_id),
            "ts": now,
        }

    def list_decisions(self, session_id: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            if self._closed:
                return []
            if session_id:
                rows = self._conn.execute(
                    "SELECT * FROM decisions WHERE session_id = ? ORDER BY id DESC LIMIT ?",
                    (session_id, int(limit)),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM decisions ORDER BY id DESC LIMIT ?",
                    (int(limit),),
                ).fetchall()
            return [dict(r) for r in rows]

    # --- Tier 3: Cross-Meeting 2-Leg Calibrated Hybrid RAG ---
    def search_bm25(
        self,
        query: str,
        *,
        speaker: str | None = None,
        exclude_session: str | None = None,
        since_ts: float | None = None,
        until_ts: float | None = None,
        top_k: int = 10,
    ) -> list[tuple[int, sqlite3.Row, float]]:
        if self._closed:
            return []
        uniq = _bm25_query_tokens(query, max_tokens=32)
        if not uniq:
            return []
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
        if since_ts is not None:
            sql += " AND t.ts >= ?"
            params.append(float(since_ts))
        if until_ts is not None:
            sql += " AND t.ts <= ?"
            params.append(float(until_ts))
        sql += " ORDER BY bm25_score ASC LIMIT ?"
        params.append(max(1, int(top_k)))
        with self._lock:
            if self._closed:
                return []
            try:
                rows = self._conn.execute(sql, params).fetchall()
            except sqlite3.OperationalError:
                return []
        return [(int(r["id"]), r, -float(r["bm25_score"])) for r in rows]

    def _search_dense_with_stats(
        self,
        query: str,
        *,
        speaker: str | None = None,
        exclude_session: str | None = None,
        since_ts: float | None = None,
        until_ts: float | None = None,
        top_k: int = 10,
        min_score: float = 0.25,
        scan_limit: int = 4000,
    ) -> tuple[list[tuple[int, sqlite3.Row, float]], float, float, int]:
        """精确矩阵余弦检索 + 全库鲁棒背景统计（median/MAD，剔除前 min(5, max(1, N//5)) 防同主题稀释）。"""
        if self._closed:
            return [], 0.0, 0.012, 0
        q = (query or "").strip()
        if not q:
            return [], 0.0, 0.012, 0
        emb = self._get_embedder()
        if emb is None:
            return [], 0.0, 0.012, 0
        try:
            q_vec = emb.encode_query(q)
        except Exception:  # noqa: BLE001
            return [], 0.0, 0.012, 0

        sql = "SELECT id, embedding FROM turns WHERE embedding IS NOT NULL"
        params: list[Any] = []
        if speaker:
            sql += " AND lower(speaker) = lower(?)"
            params.append(speaker.strip())
        if exclude_session:
            sql += " AND session_id != ?"
            params.append(exclude_session)
        if since_ts is not None:
            sql += " AND ts >= ?"
            params.append(float(since_ts))
        if until_ts is not None:
            sql += " AND ts <= ?"
            params.append(float(until_ts))
        sql += " ORDER BY id DESC LIMIT ?"
        params.append(max(1, int(scan_limit)))

        with self._lock:
            if self._closed:
                return [], 0.0, 0.012, 0
            rows = self._conn.execute(sql, params).fetchall()
        if not rows:
            return [], 0.0, 0.012, 0

        q_dim = int(q_vec.shape[0])
        valid_ids: list[int] = []
        vecs: list[np.ndarray] = []
        for r in rows:
            raw_blob = r["embedding"]
            if not raw_blob:
                continue
            v = blob_to_vec(raw_blob)
            if v.shape[0] != q_dim:
                continue
            valid_ids.append(int(r["id"]))
            vecs.append(v)
        if not vecs:
            return [], 0.0, 0.012, 0

        mat = np.vstack(vecs)  # (N, D)
        sims = mat @ q_vec  # 已归一化单位向量，点积即精确余弦相似度
        corpus_n = int(len(sims))
        bg_med = 0.0
        bg_mad = 0.012
        if corpus_n >= 2:
            sorted_desc = np.sort(sims)[::-1]
            exclude_top = min(5, max(1, corpus_n // 5))
            bg = sorted_desc[exclude_top:] if exclude_top < corpus_n else sorted_desc[1:]
            bg_arr = np.asarray(bg, dtype=np.float64)
            bg_med = float(np.median(bg_arr))
            bg_mad = max(1.4826 * float(np.median(np.abs(bg_arr - bg_med))), 0.012)

        k = min(max(1, int(top_k)), corpus_n)
        if k < corpus_n:
            top_idx = np.argpartition(sims, -k)[-k:]
            top_idx = top_idx[np.argsort(sims[top_idx])[::-1]]
        else:
            top_idx = np.argsort(sims)[::-1]

        picked: list[tuple[int, float]] = []
        for idx in top_idx:
            sc = float(sims[int(idx)])
            if sc < min_score:
                continue
            picked.append((valid_ids[int(idx)], sc))
        if not picked:
            return [], bg_med, bg_mad, corpus_n

        placeholders = ",".join("?" for _ in picked)
        with self._lock:
            if self._closed:
                return [], bg_med, bg_mad, corpus_n
            full_rows = self._conn.execute(
                f"SELECT * FROM turns WHERE id IN ({placeholders})",
                [rid for rid, _sc in picked],
            ).fetchall()
        by_id = {int(r["id"]): r for r in full_rows}
        hits = [(rid, by_id[rid], sc) for rid, sc in picked if rid in by_id]
        return hits, bg_med, bg_mad, corpus_n

    def search_dense(
        self,
        query: str,
        *,
        speaker: str | None = None,
        exclude_session: str | None = None,
        since_ts: float | None = None,
        until_ts: float | None = None,
        top_k: int = 10,
        min_score: float = 0.25,
        scan_limit: int = 4000,
    ) -> list[tuple[int, sqlite3.Row, float]]:
        """基于 SQLite 持久化 float16 BLOB 向量的精确矩阵余弦检索（无 HNSW 近似误差）。"""
        hits, _bg_med, _bg_mad, _corpus_n = self._search_dense_with_stats(
            query,
            speaker=speaker,
            exclude_session=exclude_session,
            since_ts=since_ts,
            until_ts=until_ts,
            top_k=top_k,
            min_score=min_score,
            scan_limit=scan_limit,
        )
        return hits

    def search_hybrid(
        self,
        query: str,
        *,
        speaker: str | None = None,
        exclude_session: str | None = None,
        since_ts: float | None = None,
        until_ts: float | None = None,
        top_k: int = 3,
        rrf_k: int = 60,
        use_dense: bool | None = None,
        dense_weight: float = 1.85,
    ) -> list[RetrievedTurn]:
        """双轨正交 2-leg 标定混合检索：
        - 有本地 INT8 ONNX 稠密向量时：FTS5 BM25 + Dense ONNX Cosine 标定相对分凸组合融合
          （`dense_weight` 控制 Dense 与 BM25 相对权重，`w_dense = dense_weight / (dense_weight + 1)`），
          同时基于全库余弦分布计算鲁棒背景中位数/MAD Z-Score；
        - 无稠密模型或显式 `use_dense=False` 时：自动降级为 BM25 + 字符/词 N-gram RRF 融合。
        """
        if self._closed:
            return []
        q = (query or "").strip()
        if not q:
            return []

        cand_k = max(12, int(top_k) * 4)
        bm25_hits = self.search_bm25(
            q,
            speaker=speaker,
            exclude_session=exclude_session,
            since_ts=since_ts,
            until_ts=until_ts,
            top_k=cand_k,
        )

        want_dense = self._enable_dense if use_dense is None else bool(use_dense)
        if want_dense:
            dense_hits, bg_med, bg_mad, corpus_n = self._search_dense_with_stats(
                q,
                speaker=speaker,
                exclude_session=exclude_session,
                since_ts=since_ts,
                until_ts=until_ts,
                top_k=cand_k,
            )
        else:
            dense_hits, bg_med, bg_mad, corpus_n = [], 0.0, 0.012, 0

        row_map: dict[int, sqlite3.Row] = {}
        for rid, row, _sc in bm25_hits:
            row_map[rid] = row
        for rid, row, _sc in dense_hits:
            row_map[rid] = row

        rrf_scores: dict[int, float] = collections.defaultdict(float)
        for rank, (rid, _row, _sc) in enumerate(bm25_hits, start=1):
            rrf_scores[rid] += 1.0 / (rrf_k + rank)

        raw_dense_map: dict[int, float] = {rid: float(sc) for rid, _r, sc in dense_hits}
        raw_bm25_map: dict[int, float] = {rid: float(sc) for rid, _r, sc in bm25_hits}
        used_dense_fusion = bool(dense_hits)

        if dense_hits:
            # 2-leg 标定相对分凸组合融合（Relative-Score Convex Fusion）：
            # 1) Dense（multilingual-e5 余弦落在窄区间）：按候选集 Min-Max 归一化突出相对语义优势；
            # 2) BM25：按饱和置信度 min(1.0, score / max(bm25_max, 8.0)) 折算；
            # 3) 权重由 dense_weight 显式控制（默认 1.85 → w_dense≈0.65, w_bm25≈0.35）。
            d_scores = [sc for _rid, _r, sc in dense_hits]
            d_max = max(d_scores)
            d_min = min(d_scores)
            d_span = d_max - d_min
            dense_norm: dict[int, float] = {
                rid: (1.0 if d_span < 1e-4 else (sc - d_min) / d_span)
                for rid, _r, sc in dense_hits
            }
            bm25_max = max((sc for _rid, _r, sc in bm25_hits), default=0.0)
            bm25_scale = max(bm25_max, 8.0)
            bm25_norm: dict[int, float] = {
                rid: min(1.0, sc / bm25_scale) for rid, _r, sc in bm25_hits
            }
            dw = max(0.0, float(dense_weight))
            w_dense = dw / (dw + 1.0)
            w_bm25 = 1.0 - w_dense
            rrf_scores = {}
            for rid in set(dense_norm) | set(bm25_norm):
                rrf_scores[rid] = (
                    w_dense * dense_norm.get(rid, 0.0)
                    + w_bm25 * bm25_norm.get(rid, 0.0)
                )
        else:
            # 降级回退：无稠密向量时用字符/词 N-gram 稀疏余弦作为第二腿
            sql_cand = "SELECT * FROM turns WHERE 1=1"
            params: list[Any] = []
            if speaker:
                sql_cand += " AND lower(speaker) = lower(?)"
                params.append(speaker.strip())
            if exclude_session:
                sql_cand += " AND session_id != ?"
                params.append(exclude_session)
            if since_ts is not None:
                sql_cand += " AND ts >= ?"
                params.append(float(since_ts))
            if until_ts is not None:
                sql_cand += " AND ts <= ?"
                params.append(float(until_ts))
            sql_cand += " ORDER BY id DESC LIMIT 400"
            with self._lock:
                if self._closed:
                    return []
                cand_rows = self._conn.execute(sql_cand, params).fetchall()

            q_vec = _char_ngram_vec(q)
            sem_scored: list[tuple[int, sqlite3.Row, float]] = []
            for row in cand_rows:
                rid = int(row["id"])
                row_map[rid] = row
                sim = _cosine(q_vec, _char_ngram_vec(f"{row['speaker']} {row['src']} {row['tgt']}"))
                if sim > 0.05:
                    sem_scored.append((rid, row, sim))
            sem_scored.sort(key=lambda x: x[2], reverse=True)
            for rank, (rid, _row, _sim) in enumerate(sem_scored[:cand_k], start=1):
                rrf_scores[rid] += 1.0 / (rrf_k + rank)

        # 温和时间衰减平局加权：保留相关性排序，同时在同分/相近决议间偏好更新记录
        if rrf_scores:
            ref_now = max(
                time.time(),
                max((float(row_map[rid]["ts"]) for rid in rrf_scores), default=0.0),
            )
            tie_amp = 0.02 if used_dense_fusion else (0.012 / (rrf_k + 1.0))
            for rid in list(rrf_scores.keys()):
                row_ts = float(row_map[rid]["ts"])
                if row_ts > 0.0:
                    age_days = max(0.0, (ref_now - row_ts) / 86400.0)
                    rrf_scores[rid] += tie_amp * math.exp(-age_days / 30.0)

        ranked_ids = sorted(rrf_scores.keys(), key=lambda rid: rrf_scores[rid], reverse=True)[
            : max(1, int(top_k))
        ]
        out: list[RetrievedTurn] = []
        for rid in ranked_ids:
            r = row_map[rid]
            sess = str(r["session_id"])
            uid = int(r["utt_id"])
            spk = str(r["speaker"] or ("Me" if r["channel"] == "me" else "Peer"))
            rd = raw_dense_map.get(rid, 0.0)
            rbm = raw_bm25_map.get(rid, 0.0)
            dz = (rd - bg_med) / bg_mad if (rd > 0.0 and corpus_n >= 2) else 0.0
            dm = (rd - bg_med) if (rd > 0.0 and corpus_n >= 2) else 0.0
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
                    raw_dense=round(rd, 5),
                    raw_bm25=round(rbm, 4),
                    dense_z=round(dz, 3),
                    dense_margin=round(dm, 5),
                    bg_count=corpus_n,
                )
            )
        return out
