"""事件驱动双轨主动式会议 Agent（Fast 0ms Reactive Lane + Deliberative Multi-Step Tool-Calling Lane）。

核心架构：
1. Fast 0ms Reactive Lane（异步解耦 EventBus Worker）：
   - 订阅 EventBus（FinalEvent / FinalRefineEvent）后仅做 O(1) 有界入队（<0.05ms），绝不阻塞实时音频线程；
   - 后台单 daemon 线程（`agent-worker`）执行 0ms 触发路由（带否定守卫、纯疑问拦截、委派责任人识别）、
     有状态行动项生命周期管理（去重合并 / 完成与取消闭环 / 2 轮指代补全）、跨会议多信号门禁 RAG 与 HITL 术语审核；
2. Deliberative Multi-Step Tool-Calling Lane（`ask_agent`）：
   - 面向用户主动提问的有界 ReAct / Tool-Calling 循环（最多 `max_steps=3` 步），
     调度 4 个结构化工具（`search_meetings` / `query_action_items` / `list_decisions` / `get_speaker_profile`）；
   - 有可用非翻译 LLM 时执行严格 JSON 多步工具推理，无 LLM 或超时时自动降级为确定性多工具离线规划器，
     始终返回带 `[session #utt · speaker]` 引用溯源与完整 `trace` 的结果。
"""
from __future__ import annotations

import collections
import json
import queue
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from .event_bus import EventBus, FinalEvent, FinalRefineEvent
from .glossary import GlossaryStore
from .meeting_copilot import _extract_json_block, extract_candidate_terms
from .memory_store import (
    PersistentMemoryStore,
    RetrievedTurn,
    _char_ngram_vec,
    _cosine,
    filter_relevant_hits,
)
from .mt_llm import is_hy_mt_model

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")

_QUESTION_RE = re.compile(
    r"(\?|？|\b(?:can you|could you|would you|what do you think|do you agree|how about|are we|should we|when can)\b|"
    r"(?:你觉得|怎么看|可以吗|行不行|什么时候|能不能|同意吗|是不是))",
    re.I,
)
_AFFIRM_CONFIRM_RE = re.compile(
    r"(\b(?:yes|yeah|agreed|confirmed|approved|deal|let's go with|let us go with|decided|sounds good)\b|"
    r"(?:好的|同意|就这么定|敲定|拍板|达成一致|确认采用|决定用|冻结))",
    re.I,
)
# 仅匹配显式承诺 / 情态动词 / 祈使委派句式（去除裸 fix/prepare/roll out 与纯时间词，严控误报）
_ACTION_RE = re.compile(
    r"(\b(?:i will|i'll|we will|we'll|i can handle|i will own|i'll own|will own|will follow up|will handle|will send|will prepare|will fix|will roll out|"
    r"follow up on|take care of|send over|assign(?:ed)?\s+to|"
    r"could\s+you\s+(?:fix|check|handle|review|send|update|prepare|own|follow\s+up|roll\s+out)|"
    r"can\s+you\s+(?:fix|check|handle|review|send|update|prepare|own|follow\s+up|roll\s+out)|"
    r"please\s+(?:fix|check|handle|review|send|update|prepare|own|follow\s+up|roll\s+out)|"
    r"(?:let|have|ask)\s+[A-Z][a-zA-Z0-9_-]{1,18}\s+(?:to\s+)?(?:fix|check|handle|review|send|update|prepare|own|follow\s+up|take))\b|"
    r"(?:我来|我负责|我整理|我发|我会|我跟进|我处理|我确认|"
    r"(?:请|让|麻烦|交由|安排)\s*[\u4e00-\u9fffA-Za-z0-9_-]{1,12}\s*(?:明天之前|明天|周五前?|下周|今天|今晚|本周|在)?\s*(?:来|去|负责|跟进|处理|确认|核对|修复|整理|发|看)))",
    re.I,
)
_NEG_ACTION_RE = re.compile(
    r"(\b(?:don't|do not|won't|will not|not going to|cannot|can't|never|no longer|hold off)\b|"
    r"(?:暂不|先不|不要|别再|别做|别发|别改|不用|不必|不会|不打算|不负责|不跟进|不处理|还未|还没))",
    re.I,
)
_NEG_DECISION_RE = re.compile(
    r"(\b(?:not decided|didn't decide|did not decide|haven't decided|hasn't decided|"
    r"not agreed|didn't agree|did not agree|not approved|not confirmed|won't freeze|don't freeze|never agreed|hold off)\b|"
    r"(?:暂不|先不定|不要定|别定|还没定|还未决定|未决定|没有决定|没定|不同意|没同意|不采用|不冻结))",
    re.I,
)
_COMPLETE_RE = re.compile(
    r"(\b(?:already\s+(?:done|fixed|finished|resolved|sent|merged)|is\s+(?:done|fixed|finished|resolved|shipped|merged)|"
    r"all\s+done|wrapped\s+up|fixed\s+it|finished\s+it|resolved\s+it|completed\s+it|"
    r"done\s+with|finished\s+the|fixed\s+the|resolved\s+the|merged\s+the|shipped\s+the)\b|"
    r"(?:搞定了?|完成了|做好了|修好了|解决了|已经发了|发完了|已上线|合并了|处理完了))",
    re.I,
)
_CANCEL_RE = re.compile(
    r"(\b(?:cancel(?:led|ed)?|scrap(?:ped)?|drop(?:ped)?\s+(?:the|that|this)|no\s+longer\s+need|never\s+mind|skip\s+that)\b|"
    r"(?:取消了?|不用做了|不必做了|作废|砍掉|先不做了))",
    re.I,
)
_ANAPHORA_RE = re.compile(r"(\b(?:that|it|this)\b|那个|这个|这事|这件事|那件事)", re.I)

_EN_SELF_COMMIT_RE = re.compile(r"\b(?:i will|i'll|i can handle|i will own|i'll own)\b", re.I)
_ZH_SELF_COMMIT_RE = re.compile(r"(?:我来|我负责|我整理|我发|我会|我跟进|我处理|我确认)")
# 注意：绝不对首字母大写人名捕获组应用 re.I，防止小写 "sorry, could you..." / "hello, please..." 被误捕为责任人
_EN_ADDRESSEE_RE = re.compile(
    r"(?:^|(?i:\b(?:hey|hi|and|so)\s+)|@)([A-Z][a-zA-Z0-9_-]{1,18})\s*[,，:]\s*"
    r"(?i:(?:could you|can you|please|will you|take|handle|fix|check|review|own|prepare))"
)
_EN_ASSIGN_RE = re.compile(
    r"(?i:\b(?:let|have|ask|assign(?:ed)?\s+to)\s+)([A-Z][a-zA-Z0-9_-]{1,18})\b"
)
_ZH_DELEGATE_RE = re.compile(
    r"(?:请|让|麻烦|交由|安排|@)\s*([A-Z][a-zA-Z0-9_-]{1,18}|[\u4e00-\u9fff]{2,4}?)\s*(?:明天之前|明天|周五前?|下周|今天|今晚|本周|在|来|去|负责|跟进|处理|确认|核对|修复|整理|发|看)"
)
_ZH_ADDRESSEE_YOU_RE = re.compile(
    r"(?:^|[，,。\s])([A-Z][a-zA-Z0-9_-]{1,18}|[\u4e00-\u9fff]{2,4})\s*[,，]?\s*你(?:来|负责|跟进|处理|确认|核对|修|帮)"
)
_NON_OWNER_WORDS = frozenset(
    {
        "we", "you", "they", "me", "us", "it", "this", "that", "here", "there", "please",
        "sure", "okay", "yes", "no", "well", "actually", "today", "tomorrow", "monday",
        "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday", "everyone",
        "sorry", "hello", "hey", "hi", "guys", "folks", "team", "all", "thanks", "thank",
        "btw", "anyway", "first", "second", "next", "finally", "however", "therefore",
        "我们", "你们", "大家", "今天", "明天", "后天", "下周", "本周", "这边", "那边", "一下",
    }
)


def extract_delegated_owner(src: str, tgt: str, speaker: str) -> tuple[str, bool]:
    """0ms 委派责任人识别：优先检测显式指派他人（如 "I'll have Bob..." / "请 Alex..."），再回退自领说话人。

    返回 `(owner, was_delegated)`。
    """
    spk = (speaker or "Peer").strip() or "Peer"
    combined = f"{src or ''} {tgt or ''}".strip()
    if not combined:
        return spk, False

    # 1) 优先检查显式指派/委派他人（处理 "I'll have Bob check..." / "我会让小李跟进..."）
    for text in (src or "", tgt or ""):
        if not text:
            continue
        for pat in (_EN_ASSIGN_RE, _EN_ADDRESSEE_RE, _ZH_DELEGATE_RE, _ZH_ADDRESSEE_YOU_RE):
            m = pat.search(text)
            if m:
                cand = (m.group(1) or "").strip()
                if cand and cand.lower() not in _NON_OWNER_WORDS:
                    return cand, True

    # 2) 显式自领或默认归属说话人
    if _EN_SELF_COMMIT_RE.search(src or "") or _ZH_SELF_COMMIT_RE.search(src or ""):
        return spk, False
    return spk, False


_DEADLINE_RE = re.compile(
    r"(\b(?:(?:by|before)\s+(?:monday|tuesday|wednesday|thursday|friday|tomorrow|eod|end of day|next week|q[1-4])(?:\s+(?:morning|afternoon|evening))?|tomorrow|next\s+(?:monday|tuesday|wednesday|thursday|friday|week))\b|"
    r"(?:今天下午|今晚|明天早上|明天下午|明天之前|明天|后天|下周[一二三四五六日天]?(?:上午|下午|晚上)?前?|本周[一二三四五六日天]?(?:上午|下午|晚上)?前?|周[一二三四五六日天](?:上午|下午|晚上)?前|月底前))",
    re.I,
)
_DECISION_RE = re.compile(
    r"(\b(?:agreed|let's go with|let us go with|decided|freeze the|approved|confirmed|deal|sounds good let's)\b|"
    r"(?:就这么定|敲定|拍板|达成一致|确认采用|决定用|冻结))",
    re.I,
)
_PAST_REF_RE = re.compile(
    r"(\b(?:last week|last time|last meeting|previously|earlier we|remember when|as we discussed)\b|"
    r"(?:上周|上次|之前说过|之前讨论|上次会议|前面提到|还记得))",
    re.I,
)
_PAST_BOILERPLATE_RE = re.compile(
    r"(\b(?:as we discussed last week|as we discussed earlier|as we discussed|last meeting|last week|last time|"
    r"previously|earlier we discussed|earlier we|remember when)\b|"
    r"(?:正如上周讨论的|上次会议提到|上次会议|之前说过|之前讨论|前面提到|上周讨论的|上周|上次|还记得))[，,：:\s]*",
    re.I,
)


def _strip_past_boilerplate(query: str) -> str:
    """去除触发套话（如 'As we discussed last week,' / '上次会议提到'），提高跨会议检索信噪比。"""
    raw = (query or "").strip()
    cleaned = _PAST_BOILERPLATE_RE.sub(" ", raw)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,，。:：;；")
    return cleaned if len(cleaned) >= 4 else raw


def _extract_temporal_days(text: str) -> float | None:
    """0ms 时间窗口解析：yesterday/昨天 -> 2d (48h)，last week/上周 -> 14d，last month/上个月 -> 45d。"""
    s = (text or "").lower()
    if not s:
        return None
    if re.search(r"\b(?:yesterday)\b|昨天|昨日", s):
        return 2.0
    if re.search(r"\b(?:last\s+week|last\s+meeting|last\s+time)\b|上周|上次会议|上礼拜", s):
        return 14.0
    if re.search(r"\b(?:last\s+month)\b|上个月|上月", s):
        return 45.0
    return None


def _task_similarity(a: str, b: str) -> float:
    return _cosine(_char_ngram_vec(a), _char_ngram_vec(b))


@dataclass(frozen=True)
class TriggerMatch:
    kind: str  # direct_question | action_commitment | decision | past_reference | new_term
    confidence: float
    detail: str = ""


def classify_triggers(
    src: str,
    tgt: str,
    *,
    channel: str = "peer",
    known_terms: set[str] | None = None,
) -> list[TriggerMatch]:
    """Fast 0ms Reactive Lane 本地路由：识别高信号事件，带否定守卫与纯疑问决策拦截。"""
    combined = f"{src or ''} {tgt or ''}".strip()
    if not combined:
        return []
    hits: list[TriggerMatch] = []

    is_question = bool(_QUESTION_RE.search(combined))
    if channel == "peer" and is_question:
        hits.append(TriggerMatch("direct_question", 0.88, "peer asked a question"))

    if _ACTION_RE.search(combined) and not _NEG_ACTION_RE.search(combined):
        dl_m = _DEADLINE_RE.search(combined)
        hits.append(
            TriggerMatch("action_commitment", 0.90 if dl_m else 0.78, dl_m.group(0) if dl_m else "")
        )

    if _DECISION_RE.search(combined) and not _NEG_DECISION_RE.search(combined):
        # 纯疑问句（如 "Should we freeze the schema?" / "决定用 Redis 吗？"）无肯定确认时不记为决策
        pure_question = is_question and not bool(
            re.search(
                r"(\b(?:yes|yeah|agreed|confirmed|approved|deal|decided|sounds good)\b|(?:好的|同意|就这么定|敲定|拍板|达成一致|确认采用))",
                combined,
                re.I,
            )
            and not re.search(r"[?？]\s*$", (src or "").strip())
        )
        if not pure_question:
            hits.append(TriggerMatch("decision", 0.85, "explicit decision"))

    if _PAST_REF_RE.search(combined):
        hits.append(TriggerMatch("past_reference", 0.86, "historical reference"))

    cands = extract_candidate_terms([combined], known_keys=known_terms or set(), max_items=3)
    if cands:
        hits.append(TriggerMatch("new_term", 0.72, cands[0]["src"]))
    return hits


@dataclass
class AgentState:
    session_id: str
    decisions: list[dict[str, Any]] = field(default_factory=list)
    action_items: list[dict[str, Any]] = field(default_factory=list)
    open_questions: list[dict[str, Any]] = field(default_factory=list)
    pending_terms: list[dict[str, Any]] = field(default_factory=list)
    rag_citations: list[dict[str, Any]] = field(default_factory=list)
    trigger_log: list[dict[str, Any]] = field(default_factory=list)


class ProactiveMeetingAgent:
    """订阅 EventBus 的双轨主动式会议 Agent：异步解耦 Reactive Lane + 多步工具调用 Deliberative Lane。"""

    def __init__(
        self,
        *,
        session_id: str = "live",
        event_bus: EventBus | None = None,
        memory_store: PersistentMemoryStore | None = None,
        glossary_store: GlossaryStore | None = None,
        on_state_change: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.session_id = str(session_id or "live")
        self.memory_store = memory_store
        self.glossary_store = glossary_store
        self.on_state_change = on_state_change
        self._lock = threading.Lock()
        self._state = AgentState(session_id=self.session_id)
        self._seen_utt_keys: set[tuple[str, int]] = set()
        self._dismissed_terms: set[str] = set()
        self._recent_turns: collections.deque[dict[str, str]] = collections.deque(maxlen=2)
        self._unsub: Callable[[], None] | None = None

        # Fast Reactive Lane 异步事件队列（单 daemon 线程，绝不阻塞 EventBus/音频线程）
        self._event_q: queue.Queue[dict[str, Any] | None] = queue.Queue(maxsize=256)
        self._q_cond = threading.Condition()
        self._pending_events = 0
        self._worker: threading.Thread | None = None
        self._closed = False

        # 显式工具注册表（Reactive Lane 与 Deliberative Lane 共享）
        self.tools: dict[str, Callable[..., Any]] = {
            "upsert_action_item": self.tool_upsert_action_item,
            "record_decision": self.tool_record_decision,
            "flag_open_question": self.tool_flag_open_question,
            "propose_glossary_term": self.tool_propose_glossary_term,
            "search_past_meetings": self.tool_search_past_meetings,
        }
        if event_bus is not None:
            self.attach_bus(event_bus)

    def _ensure_worker(self) -> None:
        with self._q_cond:
            if self._closed:
                return
            if self._worker is None or not self._worker.is_alive():
                self._worker = threading.Thread(
                    target=self._worker_loop,
                    name="agent-worker",
                    daemon=True,
                )
                self._worker.start()

    def _worker_loop(self) -> None:
        while True:
            item = self._event_q.get()
            try:
                if item is None:
                    return
                if not self._closed:
                    self.observe_turn(**item)
            except Exception:  # noqa: BLE001
                pass
            finally:
                self._event_q.task_done()
                if item is not None:
                    with self._q_cond:
                        self._pending_events = max(0, self._pending_events - 1)
                        if self._pending_events == 0:
                            self._q_cond.notify_all()

    def flush(self, timeout: float = 1.5) -> None:
        """等待异步事件队列处理完毕（从 worker 自身回调调用时直接返回防死锁）。"""
        worker = self._worker
        if worker is None or not worker.is_alive() or threading.current_thread() is worker:
            return
        deadline = time.perf_counter() + max(0.01, float(timeout))
        with self._q_cond:
            while self._pending_events > 0:
                rem = deadline - time.perf_counter()
                if rem <= 0:
                    break
                self._q_cond.wait(timeout=rem)

    def attach_bus(self, bus: EventBus) -> None:
        if self._unsub is not None:
            self._unsub()
        self._ensure_worker()

        def _on_ev(ev: Any) -> None:
            if self._closed:
                return
            payload: dict[str, Any] | None = None
            if isinstance(ev, FinalEvent):
                # 若为 provisional（等待 Hy-MT3 异步精修），暂缓到 FinalRefineEvent(done=True) 触发，防重复记账
                if not ev.provisional:
                    payload = {
                        "channel": ev.channel,
                        "src": ev.src,
                        "tgt": ev.tgt,
                        "src_lang": ev.src_lang,
                        "tgt_lang": ev.tgt_lang,
                        "speaker": ev.speaker,
                        "utt_id": ev.utt_id,
                    }
            elif isinstance(ev, FinalRefineEvent) and ev.done:
                payload = {
                    "channel": ev.channel,
                    "src": ev.src,
                    "tgt": ev.tgt,
                    "src_lang": ev.src_lang,
                    "tgt_lang": ev.tgt_lang,
                    "speaker": ev.speaker,
                    "utt_id": ev.utt_id,
                }
            if payload is None:
                return
            with self._q_cond:
                try:
                    self._event_q.put_nowait(payload)
                    self._pending_events += 1
                except queue.Full:
                    pass

        self._unsub = bus.subscribe(_on_ev, event_types=(FinalEvent, FinalRefineEvent))

    def close(self) -> None:
        if self._unsub is not None:
            try:
                self._unsub()
            except Exception:  # noqa: BLE001
                pass
            self._unsub = None
        with self._q_cond:
            self._closed = True
            worker = self._worker
            self._q_cond.notify_all()
        if worker is not None and worker.is_alive():
            try:
                self._event_q.put_nowait(None)
            except queue.Full:
                try:
                    self._event_q.get_nowait()
                    self._event_q.task_done()
                except queue.Empty:
                    pass
                try:
                    self._event_q.put_nowait(None)
                except Exception:  # noqa: BLE001
                    pass
            if threading.current_thread() is not worker:
                worker.join(timeout=2.0)

    # --- Tool Implementations ---
    def tool_upsert_action_item(
        self,
        *,
        owner: str,
        task: str,
        deadline: str = "",
        evidence_utt_id: int = 0,
        evidence_quote: str = "",
    ) -> dict[str, Any]:
        clean_task = (task or "").strip()
        clean_dl = (deadline or "").strip()
        clean_quote = (evidence_quote or "")[:180]
        clean_owner = (owner or "Peer").strip()

        # 行动项去重合并：与现有 open 条目相似度 >= 0.50 时原地更新截止时间/证据，避免重复记账
        with self._lock:
            dup_match: dict[str, Any] | None = None
            best_sim = 0.0
            for existing in self._state.action_items:
                if existing.get("status", "open") != "open":
                    continue
                ex_task = str(existing.get("task") or "")
                ex_quote = str(existing.get("evidence_quote") or "")
                sim = max(
                    _task_similarity(clean_task, ex_task),
                    _task_similarity(f"{clean_task} {clean_quote}", f"{ex_task} {ex_quote}"),
                    _task_similarity(clean_quote, ex_quote) if (clean_quote and ex_quote) else 0.0,
                )
                if sim >= 0.50 and sim > best_sim:
                    best_sim = sim
                    dup_match = existing

        if dup_match is not None:
            merged_dl = clean_dl or str(dup_match.get("deadline") or "")
            merged_owner = (
                clean_owner
                if clean_owner not in ("Peer", "Me") or str(dup_match.get("owner") or "") in ("Peer", "Me")
                else str(dup_match.get("owner") or clean_owner)
            )
            merged_utt = int(dup_match.get("evidence_utt_id") or evidence_utt_id)
            if self.memory_store is not None and merged_utt > 0:
                item = self.memory_store.upsert_action_item(
                    session_id=self.session_id,
                    owner=merged_owner,
                    task=str(dup_match.get("task") or clean_task),
                    deadline=merged_dl,
                    status=str(dup_match.get("status") or "open"),
                    evidence_utt_id=merged_utt,
                    evidence_quote=clean_quote or str(dup_match.get("evidence_quote") or ""),
                )
            else:
                item = dict(dup_match)
                item["owner"] = merged_owner
                item["deadline"] = merged_dl
                if clean_quote:
                    item["evidence_quote"] = clean_quote
                item["ts"] = time.time()
            with self._lock:
                self._state.action_items = [
                    a for a in self._state.action_items if a.get("id") != item.get("id")
                ]
                self._state.action_items.insert(0, item)
                self._state.action_items = self._state.action_items[:30]
            return item

        if self.memory_store is not None:
            item = self.memory_store.upsert_action_item(
                session_id=self.session_id,
                owner=clean_owner,
                task=clean_task,
                deadline=clean_dl,
                evidence_utt_id=evidence_utt_id,
                evidence_quote=clean_quote,
            )
        else:
            item = {
                "id": len(self._state.action_items) + 1,
                "session_id": self.session_id,
                "owner": clean_owner,
                "task": clean_task,
                "deadline": clean_dl,
                "status": "open",
                "evidence_utt_id": int(evidence_utt_id),
                "evidence_quote": clean_quote,
                "ts": time.time(),
            }
        with self._lock:
            self._state.action_items = [
                a for a in self._state.action_items if a.get("id") != item["id"]
            ]
            self._state.action_items.insert(0, item)
            self._state.action_items = self._state.action_items[:30]
        return item

    def tool_record_decision(
        self,
        *,
        summary: str,
        owner: str = "",
        evidence_utt_id: int = 0,
    ) -> dict[str, Any]:
        clean_sum = (summary or "").strip()[:200]
        clean_own = (owner or "").strip()
        if self.memory_store is not None and hasattr(self.memory_store, "add_decision"):
            persisted = self.memory_store.add_decision(
                session_id=self.session_id,
                owner=clean_own or "Peer",
                summary=clean_sum,
                evidence_utt_id=int(evidence_utt_id),
            )
            entry = persisted if persisted else {
                "summary": clean_sum,
                "owner": clean_own,
                "evidence_utt_id": int(evidence_utt_id),
                "ts": time.time(),
            }
        else:
            entry = {
                "summary": clean_sum,
                "owner": clean_own,
                "evidence_utt_id": int(evidence_utt_id),
                "ts": time.time(),
            }
        with self._lock:
            self._state.decisions.insert(0, entry)
            self._state.decisions = self._state.decisions[:20]
        return entry

    def tool_flag_open_question(
        self,
        *,
        question: str,
        asked_by: str = "Peer",
        evidence_utt_id: int = 0,
    ) -> dict[str, Any]:
        entry = {
            "question": (question or "").strip()[:200],
            "asked_by": (asked_by or "Peer").strip(),
            "evidence_utt_id": int(evidence_utt_id),
            "ts": time.time(),
        }
        with self._lock:
            self._state.open_questions.insert(0, entry)
            self._state.open_questions = self._state.open_questions[:15]
        return entry

    def tool_propose_glossary_term(
        self,
        *,
        src: str,
        tgt: str,
        confidence: float = 0.75,
        evidence_utt_id: int = 0,
    ) -> dict[str, Any] | None:
        s = (src or "").strip()
        if not s:
            return None
        low = s.lower()
        with self._lock:
            if low in self._dismissed_terms:
                return None
            if any(p["src"].lower() == low for p in self._state.pending_terms):
                return None
            entry = {
                "src": s,
                "tgt": (tgt or s).strip(),
                "confidence": round(float(confidence), 2),
                "evidence_utt_id": int(evidence_utt_id),
                "status": "pending_hitl",
            }
            self._state.pending_terms.insert(0, entry)
            self._state.pending_terms = self._state.pending_terms[:15]
            return entry

    def tool_search_past_meetings(
        self,
        *,
        query: str,
        speaker: str | None = None,
        top_k: int = 3,
        days: float | None = None,
        exclude_current: bool = True,
        record_to_state: bool = True,
    ) -> list[dict[str, Any]]:
        if self.memory_store is None:
            return []
        raw_q = (query or "").strip()
        if not raw_q:
            return []

        clean_q = _strip_past_boilerplate(raw_q)
        window_days = days if days is not None else _extract_temporal_days(raw_q)
        since_ts = (time.time() - float(window_days) * 86400.0) if window_days is not None else None
        excl = self.session_id if exclude_current else None
        has_dense = bool(getattr(self.memory_store, "has_dense_embedder", False))

        hits: list[RetrievedTurn] = self.memory_store.search_hybrid(
            clean_q,
            speaker=speaker,
            exclude_session=excl,
            since_ts=since_ts,
            top_k=top_k,
        )
        filtered = filter_relevant_hits(hits, has_dense=has_dense)
        # 时间窗口无命中时自动回退到全历史检索，避免过严时间过滤漏掉真实决议
        if not filtered and since_ts is not None:
            hits = self.memory_store.search_hybrid(
                clean_q,
                speaker=speaker,
                exclude_session=excl,
                since_ts=None,
                top_k=top_k,
            )
            filtered = filter_relevant_hits(hits, has_dense=has_dense)

        cards = [
            {
                "query": clean_q[:100],
                "session_id": h.session_id,
                "utt_id": h.utt_id,
                "speaker": h.speaker,
                "src": h.src,
                "tgt": h.tgt,
                "score": h.score,
                "citation": h.citation,
                "ts": time.time(),
            }
            for h in filtered
        ]
        if cards and record_to_state:
            with self._lock:
                self._state.rag_citations = (cards + self._state.rag_citations)[:12]
        return cards

    # --- Speaker Rename & HITL Controls ---
    def rename_speaker(self, old_id: str, new_name: str) -> int:
        """原地同步更新 Agent 内存态中的说话人名称（action_items/decisions/open_questions/rag_citations）。"""
        old = (old_id or "").strip()
        new = (new_name or "").strip()
        if not old or not new or old == new:
            return 0
        self.flush(timeout=0.5)
        changed = 0
        with self._lock:
            for a in self._state.action_items:
                if a.get("owner") == old:
                    a["owner"] = new
                    changed += 1
            for d in self._state.decisions:
                if d.get("owner") == old:
                    d["owner"] = new
                    changed += 1
            for q in self._state.open_questions:
                if q.get("asked_by") == old:
                    q["asked_by"] = new
                    changed += 1
            for c in self._state.rag_citations:
                if c.get("speaker") == old:
                    c["speaker"] = new
                    c["citation"] = f"[{c.get('session_id', '')} #{c.get('utt_id', 0)} · {new}]"
                    changed += 1
        if changed > 0:
            self._notify()
        return changed

    def approve_term(self, src: str, tgt: str | None = None) -> bool:
        s = (src or "").strip()
        if not s:
            return False
        chosen_tgt = (tgt or "").strip()
        with self._lock:
            rem = []
            for p in self._state.pending_terms:
                if p["src"].lower() == s.lower():
                    if not chosen_tgt:
                        chosen_tgt = p["tgt"]
                else:
                    rem.append(p)
            self._state.pending_terms = rem
        if self.glossary_store is not None:
            self.glossary_store.add(s, chosen_tgt or s, note="agent-hitl")
        self._notify()
        return True

    def dismiss_term(self, src: str) -> bool:
        s = (src or "").strip()
        if not s:
            return False
        with self._lock:
            self._dismissed_terms.add(s.lower())
            self._state.pending_terms = [
                p for p in self._state.pending_terms if p["src"].lower() != s.lower()
            ]
        self._notify()
        return True

    def toggle_action(self, action_id: int, status: str = "done") -> bool:
        ok = False
        if self.memory_store is not None:
            ok = self.memory_store.set_action_status(action_id, status)
        with self._lock:
            for a in self._state.action_items:
                if int(a.get("id", -1)) == int(action_id):
                    a["status"] = status
                    ok = True
        self._notify()
        return ok

    def _try_update_action_lifecycle(self, combined: str) -> bool:
        """检测行动项完成/取消信号并原地闭环，避免误增新 open 行动项。"""
        is_cancel = bool(_CANCEL_RE.search(combined))
        is_complete = bool(_COMPLETE_RE.search(combined))
        if not is_cancel and not is_complete:
            return False
        new_status = "cancelled" if is_cancel else "done"
        with self._lock:
            open_items = [
                dict(a) for a in self._state.action_items if a.get("status", "open") == "open"
            ]
        if not open_items:
            return False

        best_item: dict[str, Any] | None = None
        best_sim = 0.0
        for item in open_items:
            sim = _task_similarity(
                combined,
                f"{item.get('task', '')} {item.get('evidence_quote', '')}",
            )
            if sim > best_sim:
                best_sim = sim
                best_item = item

        if best_item is not None and best_sim >= 0.25:
            self.toggle_action(int(best_item["id"]), new_status)
            return True
        if len(open_items) >= 1 and _ANAPHORA_RE.search(combined):
            self.toggle_action(int(open_items[0]["id"]), new_status)
            return True
        return False

    def _expand_anaphora_task(self, task: str) -> str:
        """2 轮指代消解：短行动项（<45 字符）含 that/it/this/那个/这个/这事 时自动补全前文主题。"""
        t = (task or "").strip()
        if len(t) >= 45 or not _ANAPHORA_RE.search(t):
            return t
        with self._lock:
            if not self._recent_turns:
                return t
            ant = self._recent_turns[-1].get("text", "").strip()
        if not ant:
            return t
        return f"[{ant[:72]}] {t}"[:160]

    # --- Main Proactive Observation Loop (Fast 0ms Reactive Lane) ---
    def observe_turn(
        self,
        *,
        channel: str,
        src: str,
        tgt: str,
        src_lang: str = "zh",
        tgt_lang: str = "en",
        speaker: str = "",
        utt_id: int = 0,
    ) -> list[TriggerMatch]:
        ch = "peer" if channel == "peer" else "me"
        spk = (speaker or "").strip() or ("Me" if ch == "me" else "Peer")
        if utt_id > 0:
            key = (ch, int(utt_id))
            with self._lock:
                if key in self._seen_utt_keys:
                    return []
                self._seen_utt_keys.add(key)

        # 1) 持久化到三层 Episodic 记忆库（向量化异步后台落库，零阻塞音频/事件主路径）
        if self.memory_store is not None:
            self.memory_store.add_turn(
                session_id=self.session_id,
                channel=ch,
                src=src,
                tgt=tgt,
                src_lang=src_lang,
                tgt_lang=tgt_lang,
                speaker=spk,
                utt_id=utt_id,
                embed_async=True,
            )

        combined = f"{src or ''} {tgt or ''}".strip()
        display_text = (tgt or src) if src_lang == "en" else (src or tgt)

        # 2) 优先检测现有行动项完成 / 取消闭环
        lifecycle_closed = self._try_update_action_lifecycle(combined)

        # 3) Fast 0ms Reactive Lane 触发分类
        known = {
            e.get("src", "")
            for e in (self.glossary_store.list_entries() if self.glossary_store is not None else [])
        }
        triggers = classify_triggers(src, tgt, channel=ch, known_terms=known)
        if lifecycle_closed:
            triggers = [t for t in triggers if t.kind != "action_commitment"]

        if not triggers:
            with self._lock:
                if display_text:
                    self._recent_turns.append({"speaker": spk, "text": display_text[:120]})
            return []

        # 4) 按触发信号派发显式工具调用（0ms 委派归属纠偏 + 2 轮指代消解 + 零后台 LLM 抢核）
        for tr in triggers:
            if tr.kind == "action_commitment":
                owner, _delegated = extract_delegated_owner(src, tgt, spk)
                expanded_task = self._expand_anaphora_task(display_text[:160])
                self.tools["upsert_action_item"](
                    owner=owner,
                    task=expanded_task[:160],
                    deadline=tr.detail,
                    evidence_utt_id=utt_id,
                    evidence_quote=src[:160],
                )
            elif tr.kind == "decision":
                self.tools["record_decision"](
                    summary=display_text[:160],
                    owner=spk,
                    evidence_utt_id=utt_id,
                )
            elif tr.kind == "direct_question":
                self.tools["flag_open_question"](
                    question=display_text[:160],
                    asked_by=spk,
                    evidence_utt_id=utt_id,
                )
            elif tr.kind == "past_reference":
                self.tools["search_past_meetings"](query=f"{src} {tgt}".strip(), top_k=3)
            elif tr.kind == "new_term" and tr.detail:
                self.tools["propose_glossary_term"](
                    src=tr.detail,
                    tgt=tr.detail,
                    confidence=tr.confidence,
                    evidence_utt_id=utt_id,
                )

        with self._lock:
            if display_text:
                self._recent_turns.append({"speaker": spk, "text": display_text[:120]})
            self._state.trigger_log.insert(
                0,
                {
                    "utt_id": int(utt_id),
                    "speaker": spk,
                    "triggers": [t.kind for t in triggers],
                    "ts": time.time(),
                },
            )
            self._state.trigger_log = self._state.trigger_log[:30]
        self._notify()
        return triggers

    # --- Deliberative Multi-Step Tool-Calling Lane (`ask_agent`) ---
    def _delib_search_meetings(
        self,
        *,
        query: str,
        speaker: str | None = None,
        days: float | None = None,
        top_k: int = 3,
    ) -> list[dict[str, Any]]:
        return self.tool_search_past_meetings(
            query=query,
            speaker=speaker,
            top_k=max(1, min(6, int(top_k))),
            days=days,
            exclude_current=False,
            record_to_state=False,
        )

    def _delib_query_action_items(
        self,
        *,
        owner: str | None = None,
        status: str | None = None,
    ) -> list[dict[str, Any]]:
        self.flush(timeout=0.5)
        items: list[dict[str, Any]] = []
        seen: set[tuple[str, int, str]] = set()
        with self._lock:
            live_items = [dict(a) for a in self._state.action_items]
        for a in live_items:
            key = (str(a.get("session_id", self.session_id)), int(a.get("id", 0)), str(a.get("task", "")))
            if key not in seen:
                seen.add(key)
                items.append(a)
        if self.memory_store is not None:
            for a in self.memory_store.list_action_items(limit=50):
                key = (str(a.get("session_id", "")), int(a.get("id", 0)), str(a.get("task", "")))
                if key not in seen:
                    seen.add(key)
                    items.append(a)

        own_q = (owner or "").strip().lower()
        st_q = (status or "").strip().lower()
        filtered: list[dict[str, Any]] = []
        for a in items:
            if own_q and own_q not in str(a.get("owner") or "").lower():
                continue
            if st_q and str(a.get("status") or "open").lower() != st_q:
                continue
            filtered.append(a)
        return filtered[:15]

    def _delib_list_decisions(self, *, session_id: str | None = None) -> list[dict[str, Any]]:
        self.flush(timeout=0.5)
        decs: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        with self._lock:
            live_decs = [dict(d) for d in self._state.decisions]
        for d in live_decs:
            sid = str(d.get("session_id") or self.session_id)
            if session_id and sid != session_id:
                continue
            key = (sid, str(d.get("summary") or ""))
            if key not in seen:
                seen.add(key)
                d.setdefault("session_id", sid)
                decs.append(d)
        if self.memory_store is not None and hasattr(self.memory_store, "list_decisions"):
            for d in self.memory_store.list_decisions(session_id=session_id, limit=30):
                key = (str(d.get("session_id") or ""), str(d.get("summary") or ""))
                if key not in seen:
                    seen.add(key)
                    decs.append(d)
        return decs[:15]

    def _delib_get_speaker_profile(self, *, name: str) -> dict[str, Any]:
        self.flush(timeout=0.5)
        prof: dict[str, Any] = {}
        if self.memory_store is not None and hasattr(self.memory_store, "get_speaker_profile"):
            prof = self.memory_store.get_speaker_profile(name)
        if not prof:
            prof = {
                "name": (name or "").strip(),
                "aliases": [],
                "has_voiceprint": False,
                "turn_count": 0,
                "sessions": [],
                "recent_turns": [],
                "action_items": self._delib_query_action_items(owner=name),
                "decisions": [
                    d for d in self._delib_list_decisions()
                    if (name or "").strip().lower() in str(d.get("owner") or "").lower()
                ],
            }
        return prof

    def _can_use_llm_for_agent(self, llm_client: Any) -> bool:
        if llm_client is None or not hasattr(llm_client, "chat_text"):
            return False
        name = str(
            getattr(llm_client, "model_path", None)
            or getattr(getattr(llm_client, "cfg", None), "model", "")
            or ""
        )
        return not is_hy_mt_model(name)

    def _detect_speaker_in_question(self, question: str) -> str | None:
        q = (question or "").strip()
        if not q:
            return None
        known_names: set[str] = set()
        with self._lock:
            for a in self._state.action_items:
                if a.get("owner"):
                    known_names.add(str(a["owner"]))
            for d in self._state.decisions:
                if d.get("owner"):
                    known_names.add(str(d["owner"]))
        if self.memory_store is not None:
            for k, v in self.memory_store.get_speaker_aliases().items():
                if k:
                    known_names.add(k)
                if v:
                    known_names.add(v)
        q_low = q.lower()
        for nm in sorted(known_names, key=len, reverse=True):
            if nm.lower() in ("me", "peer"):
                continue
            if nm.isascii():
                if re.search(rf"(?<![A-Za-z0-9_]){re.escape(nm)}(?![A-Za-z0-9_])", q, re.I):
                    return nm
            elif nm in q:
                return nm
        # 备选：问句中显式出现的 "Bob's" / "about Alex" / "who is Alice"
        m = re.search(r"\b(?:about|by|for|did|does|is)\s+([A-Z][a-zA-Z0-9_-]{1,18})\b", q)
        if m and m.group(1).lower() not in _NON_OWNER_WORDS:
            return m.group(1)
        m2 = re.search(r"\b([A-Z][a-zA-Z0-9_-]{1,18})'s\b", q)
        if m2 and m2.group(1).lower() not in _NON_OWNER_WORDS:
            return m2.group(1)
        return None

    def _exec_delib_tool(
        self,
        action: str,
        args: dict[str, Any],
        citations: list[dict[str, Any]],
    ) -> Any:
        if action == "search_meetings":
            res = self._delib_search_meetings(
                query=str(args.get("query") or ""),
                speaker=args.get("speaker") or None,
                days=args.get("days"),
                top_k=int(args.get("top_k") or 3),
            )
            for c in res:
                if not any(x.get("citation") == c.get("citation") for x in citations):
                    citations.append(c)
            return res
        if action == "query_action_items":
            res = self._delib_query_action_items(
                owner=args.get("owner") or None,
                status=args.get("status") or None,
            )
            for a in res:
                cit = f"[{a.get('session_id', self.session_id)} #{a.get('evidence_utt_id', 0)} · {a.get('owner', '')}]"
                if not any(x.get("citation") == cit for x in citations):
                    citations.append(
                        {
                            "citation": cit,
                            "session_id": a.get("session_id", self.session_id),
                            "utt_id": int(a.get("evidence_utt_id") or 0),
                            "speaker": str(a.get("owner") or ""),
                            "src": str(a.get("task") or ""),
                            "tgt": str(a.get("deadline") or ""),
                        }
                    )
            return res
        if action == "list_decisions":
            res = self._delib_list_decisions(session_id=args.get("session_id") or None)
            for d in res:
                cit = f"[{d.get('session_id', self.session_id)} #{d.get('evidence_utt_id', 0)} · {d.get('owner', '')}]"
                if not any(x.get("citation") == cit for x in citations):
                    citations.append(
                        {
                            "citation": cit,
                            "session_id": d.get("session_id", self.session_id),
                            "utt_id": int(d.get("evidence_utt_id") or 0),
                            "speaker": str(d.get("owner") or ""),
                            "src": str(d.get("summary") or ""),
                            "tgt": "",
                        }
                    )
            return res
        if action == "get_speaker_profile":
            res = self._delib_get_speaker_profile(name=str(args.get("name") or ""))
            for rt in (res.get("recent_turns") or [])[:3]:
                cit = str(rt.get("citation") or "")
                if cit and not any(x.get("citation") == cit for x in citations):
                    citations.append(rt)
            return res
        return {"error": f"unknown tool: {action}"}

    def ask_agent(
        self,
        question: str,
        *,
        llm_client: Any = None,
        max_steps: int = 3,
    ) -> dict[str, Any]:
        """Deliberative Multi-Step Tool-Calling Lane：支持 LLM ReAct 循环与 100% 离线确定性多工具规划。"""
        t0 = time.perf_counter()
        self.flush(timeout=0.5)
        q = (question or "").strip()
        steps_cap = max(1, min(6, int(max_steps)))
        citations: list[dict[str, Any]] = []
        trace: list[dict[str, Any]] = []

        if not q:
            return {
                "answer": "请提供一个具体的会议问题。",
                "citations": [],
                "trace": [],
                "used_llm": False,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        # --- Path A: LLM Bounded ReAct / Tool-Calling Loop ---
        if self._can_use_llm_for_agent(llm_client):
            sys_prompt = (
                "You are BabelLive's deliberative meeting agent. You have 4 tools:\n"
                "1. search_meetings(query, speaker=null, days=null, top_k=3)\n"
                "2. query_action_items(owner=null, status=null)\n"
                "3. list_decisions(session_id=null)\n"
                "4. get_speaker_profile(name)\n"
                'Respond ONLY with strict JSON: {"thought": "...", "action": "tool_name|final", "args": {...}, "answer": "..."}.\n'
                "When you have enough grounded evidence, set action='final' and include inline [session #utt · speaker] citations in answer."
            )
            messages: list[dict[str, str]] = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": f"Question: {q}"},
            ]
            observations: list[tuple[str, Any]] = []
            for step in range(1, steps_cap + 1):
                try:
                    try:
                        raw = llm_client.chat_text(
                            messages,
                            stream=False,
                            max_tokens=260,
                            temperature=0.0,
                            timeout_sec=15.0,
                        )
                    except TypeError:
                        raw = llm_client.chat_text(messages)
                except Exception as exc:  # noqa: BLE001
                    trace.append({"step": step, "thought": "llm error fallback", "action": "error", "error": str(exc)})
                    break
                parsed = _extract_json_block(raw)
                if not parsed:
                    break
                thought = str(parsed.get("thought") or "")
                action = str(parsed.get("action") or "").strip()
                args = parsed.get("args") if isinstance(parsed.get("args"), dict) else {}
                answer = str(parsed.get("answer") or "").strip()

                if action == "final" and answer:
                    trace.append({"step": step, "thought": thought, "action": "final", "args": {}})
                    return {
                        "answer": answer,
                        "citations": citations,
                        "trace": trace,
                        "used_llm": True,
                        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    }

                if action in ("search_meetings", "query_action_items", "list_decisions", "get_speaker_profile"):
                    obs = self._exec_delib_tool(action, args, citations)
                    observations.append((action, obs))
                    obs_count = len(obs) if isinstance(obs, list) else (1 if obs else 0)
                    trace.append(
                        {
                            "step": step,
                            "thought": thought,
                            "action": action,
                            "args": args,
                            "observation_count": obs_count,
                        }
                    )
                    compact_obs = json.dumps(obs, ensure_ascii=False)[:1400]
                    messages.append({"role": "assistant", "content": raw[:400]})
                    messages.append({"role": "user", "content": f"Observation ({action}): {compact_obs}"})
                else:
                    break

            # 若 LLM 执行了工具但达到 max_steps 未发 final，则基于已采集的 observations 合成回答
            if observations:
                synth = self._synthesize_offline_answer(q, observations, citations)
                return {
                    "answer": synth,
                    "citations": citations,
                    "trace": trace,
                    "used_llm": True,
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }

        # --- Path B: Deterministic Multi-Tool Offline Planner (100% local, zero LLM needed) ---
        is_zh = bool(_CJK_RE.search(q))
        speaker = self._detect_speaker_in_question(q)
        days = _extract_temporal_days(q)
        q_low = q.lower()

        wants_actions = bool(
            re.search(
                r"\b(?:action|actions|todo|todos|task|tasks|owner|deadline|follow\s*up|responsible|open\s+items?)\b|"
                r"(?:待办|行动项|任务|负责|谁来|截止|分工)",
                q_low,
            )
        )
        wants_decisions = bool(
            re.search(
                r"\b(?:decision|decisions|decided|agreed|approved|freeze|conclusion)\b|"
                r"(?:决定|决策|决议|拍板|敲定|定了什么|达成一致|结论)",
                q_low,
            )
        )
        wants_profile = bool(
            speaker
            and re.search(
                r"\b(?:profile|who\s+is|what\s+did|history|summary\s+of|said)\b|(?:画像|资料|说过什么|发言|做了什么)",
                q_low,
            )
        )
        wants_status: str | None = None
        if re.search(r"\b(?:open|pending|unfinished)\b|(?:未完成|待办|进行中)", q_low):
            wants_status = "open"
        elif re.search(r"\b(?:done|completed|finished)\b|(?:已完成|搞定)", q_low):
            wants_status = "done"

        plan: list[tuple[str, str, dict[str, Any]]] = []
        if wants_actions:
            plan.append(
                (
                    "Query structured action ledger",
                    "query_action_items",
                    {"owner": speaker, "status": wants_status},
                )
            )
        if wants_decisions:
            plan.append(("List persisted decisions", "list_decisions", {}))
        if wants_profile and speaker:
            plan.append((f"Fetch speaker profile for {speaker}", "get_speaker_profile", {"name": speaker}))
        if len(plan) < steps_cap:
            plan.append(
                (
                    "Search cross-meeting transcripts via hybrid RAG",
                    "search_meetings",
                    {"query": q, "speaker": speaker, "days": days, "top_k": 3},
                )
            )
        if speaker and not wants_profile and len(plan) < steps_cap:
            plan.append((f"Augment with speaker profile for {speaker}", "get_speaker_profile", {"name": speaker}))

        observations = []
        for idx, (thought, action, args) in enumerate(plan[:steps_cap], start=1):
            obs = self._exec_delib_tool(action, args, citations)
            observations.append((action, obs))
            obs_count = len(obs) if isinstance(obs, list) else (1 if obs else 0)
            trace.append(
                {
                    "step": idx,
                    "thought": thought,
                    "action": action,
                    "args": args,
                    "observation_count": obs_count,
                }
            )

        answer = self._synthesize_offline_answer(q, observations, citations, prefer_zh=is_zh)
        return {
            "answer": answer,
            "citations": citations,
            "trace": trace,
            "used_llm": False,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def _synthesize_offline_answer(
        self,
        question: str,
        observations: list[tuple[str, Any]],
        citations: list[dict[str, Any]],
        *,
        prefer_zh: bool | None = None,
    ) -> str:
        is_zh = bool(_CJK_RE.search(question)) if prefer_zh is None else prefer_zh
        parts: list[str] = []

        for action, obs in observations:
            if action == "query_action_items" and isinstance(obs, list) and obs:
                lines = []
                for a in obs[:5]:
                    dl = f" (deadline: {a['deadline']})" if a.get("deadline") else ""
                    cit = f"[{a.get('session_id', self.session_id)} #{a.get('evidence_utt_id', 0)} · {a.get('owner', '')}]"
                    lines.append(f"- [{a.get('status', 'open')}] {a.get('owner', '')}: {a.get('task', '')}{dl} {cit}")
                header = "行动项：" if is_zh else "Action items:"
                parts.append(header + "\n" + "\n".join(lines))
            elif action == "list_decisions" and isinstance(obs, list) and obs:
                lines = []
                for d in obs[:5]:
                    cit = f"[{d.get('session_id', self.session_id)} #{d.get('evidence_utt_id', 0)} · {d.get('owner', '')}]"
                    lines.append(f"- {d.get('summary', '')} {cit}")
                header = "关键决议：" if is_zh else "Decisions:"
                parts.append(header + "\n" + "\n".join(lines))
            elif action == "search_meetings" and isinstance(obs, list) and obs:
                lines = []
                for c in obs[:3]:
                    txt = (c.get("src") if (is_zh and _CJK_RE.search(str(c.get("src", "")))) else (c.get("tgt") if is_zh and c.get("tgt") else (c.get("src") or c.get("tgt")))) or ""
                    lines.append(f"- {c.get('citation', '')} {txt[:140]}")
                header = "相关会议记录：" if is_zh else "Relevant meeting records:"
                parts.append(header + "\n" + "\n".join(lines))
            elif action == "get_speaker_profile" and isinstance(obs, dict) and obs.get("name"):
                tc = int(obs.get("turn_count") or 0)
                ac = len(obs.get("action_items") or [])
                dc = len(obs.get("decisions") or [])
                if tc > 0 or ac > 0 or dc > 0:
                    if is_zh:
                        parts.append(
                            f"说话人画像（{obs['name']}）：共 {tc} 条发言记录、{ac} 项行动项、{dc} 项决议。"
                        )
                    else:
                        parts.append(
                            f"Speaker profile ({obs['name']}): {tc} recorded turns, {ac} action items, {dc} decisions."
                        )

        if parts:
            return "\n\n".join(parts)
        return (
            "未在当前及历史会议记忆中找到高相关证据。"
            if is_zh
            else "No high-confidence evidence found in current or past meeting memory."
        )

    def _notify(self) -> None:
        cb = self.on_state_change
        if callable(cb):
            try:
                cb(self.snapshot())
            except Exception:  # noqa: BLE001
                pass

    def snapshot(self) -> dict[str, Any]:
        self.flush(timeout=0.5)
        with self._lock:
            return {
                "session_id": self._state.session_id,
                "decisions": list(self._state.decisions),
                "action_items": list(self._state.action_items),
                "open_questions": list(self._state.open_questions),
                "pending_terms": list(self._state.pending_terms),
                "rag_citations": list(self._state.rag_citations),
                "trigger_log": list(self._state.trigger_log),
            }
