"""事件驱动主动式会议 Agent（EventBus 实时观测 + 两级触发路由 + 工具注册表 + HITL 人工确认）。

与旧版被动按钮式 MeetingCopilot 的本质区别：
1. 主动订阅 EventBus（FinalEvent / FinalRefineEvent），实时感知每轮发言，不等人点按钮；
2. 两级成本感知路由（0ms 本地快筛 → 仅高信号事件触发工具调用，纯 CPU 零常驻抢核）；
3. 显式工具注册表（upsert_action_item / record_decision / propose_glossary_term /
   search_past_meetings / flag_open_question）维护实时结构化会议状态；
4. 跨会议 Hybrid RAG 主动召回带引用溯源卡片（[Session #utt · Speaker]）；
5. 会中实时术语挖掘 + HITL（人工一键确认后立即注入 GlossaryStore 生效）。
"""
from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from .event_bus import EventBus, FinalEvent, FinalRefineEvent
from .glossary import GlossaryStore
from .meeting_copilot import extract_candidate_terms
from .memory_store import PersistentMemoryStore, RetrievedTurn

_QUESTION_RE = re.compile(
    r"(\?|？|\b(?:can you|could you|would you|what do you think|do you agree|how about|are we|should we|when can)\b|"
    r"(?:你觉得|怎么看|可以吗|行不行|什么时候|能不能|同意吗|是不是))",
    re.I,
)
_ACTION_RE = re.compile(
    r"(\b(?:i will|i'll|we will|we'll|i can handle|i will own|follow up|take care of|send over|roll out|fix|prepare|"
    r"assign\s+to|could\s+you\s+(?:fix|check|handle|review|send|update|prepare|own)|please\s+(?:fix|check|handle|review|send|update|prepare))\b|"
    r"(?:我来|我负责|我整理|我发|我会|我跟进|我处理|我确认|明天之前|下周|周五前|今晚|"
    r"(?:请|让|麻烦|交由|安排)[\u4e00-\u9fffA-Za-z0-9_-]{1,12}(?:来|去|负责|跟进|处理|确认|核对|修复|整理|发)))",
    re.I,
)
_EN_SELF_COMMIT_RE = re.compile(r"\b(?:i will|i'll|i can handle|i will own)\b", re.I)
_ZH_SELF_COMMIT_RE = re.compile(r"(?:我来|我负责|我整理|我发|我会|我跟进|我处理|我确认)")
_EN_ADDRESSEE_RE = re.compile(
    r"(?:^|\b(?:hey|hi|and|so)\s+|@)([A-Z][a-zA-Z0-9_-]{1,18})\s*[,，:]\s*(?:could you|can you|please|will you|take|handle|fix|check|review|own|prepare)",
    re.I,
)
_EN_ASSIGN_RE = re.compile(
    r"\b(?:let|have|ask|assign(?:ed)?\s+to)\s+([A-Z][a-zA-Z0-9_-]{1,18})\b",
)
_ZH_DELEGATE_RE = re.compile(
    r"(?:请|让|麻烦|交由|安排|@)\s*([A-Z][a-zA-Z0-9_-]{1,18}|[\u4e00-\u9fff]{2,4}?)\s*(?:明天|周五|下周|今天|今晚|本周|在|来|去|负责|跟进|处理|确认|核对|修复|整理|发|看)"
)
_ZH_ADDRESSEE_YOU_RE = re.compile(
    r"(?:^|[，,。\s])([A-Z][a-zA-Z0-9_-]{1,18}|[\u4e00-\u9fff]{2,4})\s*[,，]?\s*你(?:来|负责|跟进|处理|确认|核对|修|帮)"
)
_NON_OWNER_WORDS = frozenset(
    {
        "we", "you", "they", "me", "us", "it", "this", "that", "here", "there", "please",
        "sure", "okay", "yes", "no", "well", "actually", "today", "tomorrow", "monday",
        "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday", "everyone",
        "我们", "你们", "大家", "今天", "明天", "后天", "下周", "本周", "这边", "那边", "一下",
    }
)


def extract_delegated_owner(src: str, tgt: str, speaker: str) -> tuple[str, bool]:
    """0ms Stage-1 委派责任人识别：区分自领任务（归说话人）与指派他人（归被指派人）。

    返回 `(owner, was_delegated)`。
    """
    spk = (speaker or "Peer").strip() or "Peer"
    combined = f"{src or ''} {tgt or ''}".strip()
    if not combined:
        return spk, False

    # 显式自领优先归说话人（如 "I'll own...", "我来负责..."）
    if _EN_SELF_COMMIT_RE.search(src or "") or _ZH_SELF_COMMIT_RE.search(src or ""):
        return spk, False

    for text in (src or "", tgt or ""):
        if not text:
            continue
        for pat in (_EN_ADDRESSEE_RE, _EN_ASSIGN_RE, _ZH_DELEGATE_RE, _ZH_ADDRESSEE_YOU_RE):
            m = pat.search(text)
            if m:
                cand = (m.group(1) or "").strip()
                if cand and cand.lower() not in _NON_OWNER_WORDS:
                    return cand, True
    return spk, False


_DEADLINE_RE = re.compile(
    r"(\b(?:(?:by|before)\s+(?:monday|tuesday|wednesday|thursday|friday|tomorrow|eod|end of day|next week|q[1-4])(?:\s+(?:morning|afternoon|evening))?|tomorrow|next\s+(?:monday|tuesday|wednesday|thursday|friday|week))\b|"
    r"(?:今天下午|今晚|明天早上|明天下午|明天之前|明天|后天|下周[一二三四五六日天](?:上午|下午|晚上)?前?|本周[一二三四五六日天](?:上午|下午|晚上)?前?|周[一二三四五六日天](?:上午|下午|晚上)?前|月底前))",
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
    """第 1 级 0ms 本地成本感知路由：识别值得触发 Agent 工具的高信号事件。"""
    combined = f"{src or ''} {tgt or ''}".strip()
    if not combined:
        return []
    hits: list[TriggerMatch] = []

    if channel == "peer" and _QUESTION_RE.search(combined):
        hits.append(TriggerMatch("direct_question", 0.88, "peer asked a question"))
    if _ACTION_RE.search(combined):
        dl_m = _DEADLINE_RE.search(combined)
        hits.append(
            TriggerMatch("action_commitment", 0.90 if dl_m else 0.78, dl_m.group(0) if dl_m else "")
        )
    if _DECISION_RE.search(combined):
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
    """订阅 EventBus 的主动式会议 Agent：工具调度 + 实时结构化状态 + 跨会议 RAG + HITL。"""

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
        self._unsub: Callable[[], None] | None = None

        # 显式工具注册表（0ms 本地成本感知路由统一调度，零后台大模型抢核）
        self.tools: dict[str, Callable[..., Any]] = {
            "upsert_action_item": self.tool_upsert_action_item,
            "record_decision": self.tool_record_decision,
            "flag_open_question": self.tool_flag_open_question,
            "propose_glossary_term": self.tool_propose_glossary_term,
            "search_past_meetings": self.tool_search_past_meetings,
        }
        if event_bus is not None:
            self.attach_bus(event_bus)

    def attach_bus(self, bus: EventBus) -> None:
        if self._unsub is not None:
            self._unsub()

        def _on_ev(ev: Any) -> None:
            if isinstance(ev, FinalEvent):
                # 若为 provisional（等待 Hy-MT3 异步精修），暂缓到 FinalRefineEvent(done=True) 触发，防重复记账
                if not ev.provisional:
                    self.observe_turn(
                        channel=ev.channel,
                        src=ev.src,
                        tgt=ev.tgt,
                        src_lang=ev.src_lang,
                        tgt_lang=ev.tgt_lang,
                        speaker=ev.speaker,
                        utt_id=ev.utt_id,
                    )
            elif isinstance(ev, FinalRefineEvent) and ev.done:
                self.observe_turn(
                    channel=ev.channel,
                    src=ev.src,
                    tgt=ev.tgt,
                    src_lang=ev.src_lang,
                    tgt_lang=ev.tgt_lang,
                    speaker=ev.speaker,
                    utt_id=ev.utt_id,
                )

        self._unsub = bus.subscribe(_on_ev, event_types=(FinalEvent, FinalRefineEvent))

    def close(self) -> None:
        if self._unsub is not None:
            try:
                self._unsub()
            except Exception:  # noqa: BLE001
                pass
            self._unsub = None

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
        if self.memory_store is not None:
            item = self.memory_store.upsert_action_item(
                session_id=self.session_id,
                owner=owner,
                task=task,
                deadline=deadline,
                evidence_utt_id=evidence_utt_id,
                evidence_quote=evidence_quote,
            )
        else:
            item = {
                "id": len(self._state.action_items) + 1,
                "session_id": self.session_id,
                "owner": owner,
                "task": task,
                "deadline": deadline,
                "status": "open",
                "evidence_utt_id": int(evidence_utt_id),
                "evidence_quote": evidence_quote[:180],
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
        entry = {
            "summary": (summary or "").strip()[:200],
            "owner": (owner or "").strip(),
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
    ) -> list[dict[str, Any]]:
        if self.memory_store is None:
            return []
        hits: list[RetrievedTurn] = self.memory_store.search_hybrid(
            query, speaker=speaker, exclude_session=self.session_id, top_k=top_k
        )
        cards = [
            {
                "query": query[:100],
                "session_id": h.session_id,
                "utt_id": h.utt_id,
                "speaker": h.speaker,
                "src": h.src,
                "tgt": h.tgt,
                "score": h.score,
                "citation": h.citation,
                "ts": time.time(),
            }
            for h in hits
        ]
        if cards:
            with self._lock:
                self._state.rag_citations = (cards + self._state.rag_citations)[:12]
        return cards

    # --- HITL Controls ---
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

    # --- Main Proactive Observation Loop ---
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

        # 2) Stage 1: 0ms 触发分类
        known = {
            e.get("src", "")
            for e in (self.glossary_store.list_entries() if self.glossary_store is not None else [])
        }
        triggers = classify_triggers(src, tgt, channel=ch, known_terms=known)
        if not triggers:
            return []

        # 3) 按触发信号派发显式工具调用（0ms 委派归属纠偏，零后台 LLM 抢核）
        display_text = (tgt or src) if src_lang == "en" else (src or tgt)
        for tr in triggers:
            if tr.kind == "action_commitment":
                owner, _delegated = extract_delegated_owner(src, tgt, spk)
                self.tools["upsert_action_item"](
                    owner=owner,
                    task=display_text[:160],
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

    def _notify(self) -> None:
        cb = self.on_state_change
        if callable(cb):
            try:
                cb(self.snapshot())
            except Exception:  # noqa: BLE001
                pass

    def snapshot(self) -> dict[str, Any]:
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
