"""会中实时 Copilot 与会后知识/术语飞轮。

功能：
1. summarize_recent(window_sec=120): 总结最近 2 分钟双人对话（支持离线抽取回退）
2. suggest_replies(n=3): 针对对方最新发言生成 3 条英文回复建议（concise/polite/technical）
3. generate_post_meeting_summary(segments, session_dir): 导出 summary.md + glossary_suggestions.json
4. apply_glossary_suggestions(session_dir, glossary_store, terms=None): 将建议术语回填术语表形成数据飞轮
"""
from __future__ import annotations

import collections
import json
import re
from pathlib import Path
from typing import Any

from .context_memory import DialogueMemory, Turn
from .glossary import GlossaryStore
from .mt_llm import LlmError, LlmTranslator, is_hy_mt_model

_STOP_WORDS = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "have", "will", "would",
        "could", "should", "about", "there", "their", "what", "when", "where", "which",
        "your", "you", "they", "them", "been", "were", "are", "was", "not", "but",
        "can", "all", "one", "two", "just", "like", "also", "very", "much", "more",
        "how", "yes", "yeah", "okay", "sure", "well", "good", "great", "right",
        "hello", "thanks", "thank", "please", "today", "tomorrow", "yesterday",
        # Weekdays & months
        "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
        "january", "february", "march", "april", "may", "june", "july", "august",
        "september", "october", "november", "december",
        "mon", "tue", "wed", "thu", "fri", "sat", "sun",
        "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
        # Common sentence-initial words / discourse markers
        "sounds", "remember", "actually", "basically", "honestly", "anyway", "however",
        "meanwhile", "moreover", "furthermore", "regarding", "maybe", "perhaps",
        "probably", "definitely", "certainly", "exactly", "already", "still", "since",
        "while", "after", "before", "during", "because", "although", "though", "unless",
        "until", "these", "those", "here", "first", "second", "third", "next", "last",
        "final", "finally", "sorry", "excuse", "awesome", "perfect", "cool", "nice",
        "fine", "true", "false", "agree", "agreed", "got", "hey", "guys", "folks",
        "everyone", "team", "morning", "afternoon", "evening", "night", "let", "lets",
        "check", "look", "see", "need", "want", "think", "know", "make", "take", "give",
    }
)
_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
_ANAPHORA_RE = re.compile(r"(\b(?:that|it|this|those|these|them)\b|那个|这个|这事|这件事|那件事)", re.I)
_HYPHEN_TECH_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)+\b")
_ACRONYM_RE = re.compile(r"\b[A-Z][A-Z0-9]{1,7}\b")
_CAMEL_RE = re.compile(r"\b[A-Z][a-z]+[A-Z][A-Za-z0-9]*\b")
_TITLE_WORD_RE = re.compile(r"\b[A-Z][a-z]{2,}\b")
_SENT_START_PREFIX_RE = re.compile(r"(?:^|[.!?。！？\n\r;；:：]\s*|[\"'(（【\[]\s*)$")


def _prefer_english(src: str, tgt: str) -> str:
    """优先选择英文文本（当 src 含中文且 tgt 为英文时取 tgt）。"""
    s = (src or "").strip()
    t = (tgt or "").strip()
    if not s:
        return t
    if not t:
        return s
    s_cjk = len(_CJK_CHAR_RE.findall(s))
    t_cjk = len(_CJK_CHAR_RE.findall(t))
    if s_cjk > 0 and t_cjk < s_cjk:
        return t
    return s


def _budget_transcript(text: str, max_chars: int = 2800) -> str:
    """严控 n_ctx=2048 字符预算：超长时保留头 40% + 尾 60%，避免长会触发 HTTP 400 或超时。"""
    s = (text or "").strip()
    cap = max(400, int(max_chars))
    if len(s) <= cap:
        return s
    marker = "\n... [earlier middle omitted for context budget] ...\n"
    avail = max(200, cap - len(marker))
    head_budget = int(avail * 0.40)
    tail_budget = avail - head_budget

    head = s[:head_budget]
    nl_h = head.rfind("\n")
    if nl_h >= head_budget // 2:
        head = head[:nl_h]

    tail = s[-tail_budget:]
    nl_t = tail.find("\n")
    if 0 <= nl_t <= tail_budget // 2:
        tail = tail[nl_t + 1 :]

    return f"{head.rstrip()}{marker}{tail.lstrip()}"


def _extract_json_block(text: str) -> dict[str, Any] | None:
    s = (text or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    start = s.find("{")
    end = s.rfind("}")
    if start >= 0 and end > start:
        try:
            obj = json.loads(s[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except ValueError:
            return None
    return None


def _turns_to_transcript(turns: list[Turn]) -> str:
    return "\n".join(f"[{t.role_label()}] {t.src} ({t.tgt})" for t in turns)


def _turns_to_monolingual(turns: list[Turn], target_lang: str = "zh") -> str:
    """单语压缩转录：中文总结只喂中文、英文回复只喂英文，削减 ~50% prefill tokens。"""
    lines: list[str] = []
    want = (target_lang or "zh").lower()
    for t in turns:
        if t.src_lang == want and t.src:
            txt = t.src
        elif t.tgt_lang == want and t.tgt:
            txt = t.tgt
        else:
            txt = t.src or t.tgt
        if txt:
            lines.append(f"[{t.role_label()}] {txt}")
    return "\n".join(lines)


_SUMMARY_JSON_SCHEMA: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "meeting_summary",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "summary": {"type": "string"},
                "key_points": {"type": "array", "items": {"type": "string"}, "maxItems": 4},
                "open_questions": {"type": "array", "items": {"type": "string"}, "maxItems": 4},
            },
            "required": ["summary", "key_points", "open_questions"],
            "additionalProperties": False,
        },
    },
}

_REPLIES_JSON_SCHEMA: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "reply_suggestions",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "replies": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "style": {"type": "string"},
                            "text": {"type": "string"},
                        },
                        "required": ["style", "text"],
                        "additionalProperties": False,
                    },
                    "maxItems": 4,
                }
            },
            "required": ["replies"],
            "additionalProperties": False,
        },
    },
}

_POST_SUMMARY_JSON_SCHEMA: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "post_meeting_summary",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "summary": {"type": "string"},
                "decisions": {"type": "array", "items": {"type": "string"}, "maxItems": 6},
                "actions": {"type": "array", "items": {"type": "string"}, "maxItems": 6},
            },
            "required": ["summary", "decisions", "actions"],
            "additionalProperties": False,
        },
    },
}


def extract_candidate_terms(
    texts: list[str],
    *,
    known_keys: set[str] | None = None,
    max_items: int = 20,
) -> list[dict[str, Any]]:
    """从双语文本中抽取高频未收录专词/缩写/技术复合词，过滤句首普通词与星期/月份。"""
    known = {k.lower() for k in (known_keys or set())}
    counts: collections.Counter[str] = collections.Counter()
    title_counts: collections.Counter[str] = collections.Counter()
    title_mid_sentence: set[str] = set()

    for t in texts:
        if not t:
            continue
        covered_spans: list[tuple[int, int]] = []

        # 1) 连字符/版本技术词（如 KV-Cache, Parakeet-TDT, e5-small, Llama-3；要求含大写或数字）
        for m in _HYPHEN_TECH_RE.finditer(t):
            tok = m.group(0)
            if tok.lower() in known or tok.lower() in _STOP_WORDS:
                continue
            if not any(ch.isupper() or ch.isdigit() for ch in tok):
                continue
            counts[tok] += 2
            covered_spans.append(m.span())

        def _is_covered(span: tuple[int, int]) -> bool:
            s0, e0 = span
            return any(cs <= s0 and e0 <= ce for cs, ce in covered_spans)

        # 2) 全大写缩写（如 QPS, SLA, AVX2, API）
        for m in _ACRONYM_RE.finditer(t):
            if _is_covered(m.span()):
                continue
            tok = m.group(0)
            if tok.lower() in known or tok.lower() in _STOP_WORDS:
                continue
            counts[tok] += 2
            covered_spans.append(m.span())

        # 3) 驼峰专词（如 OpenAI, PyTorch, SenseVoice, FastAPI）
        for m in _CAMEL_RE.finditer(t):
            if _is_covered(m.span()):
                continue
            tok = m.group(0)
            if tok.lower() in known or tok.lower() in _STOP_WORDS:
                continue
            counts[tok] += 2
            covered_spans.append(m.span())

        # 4) 首字母大写专有名词（忽略仅在句首位置 0 出现一次的普通词；保留句中专词或出现 >=2 次）
        for m in _TITLE_WORD_RE.finditer(t):
            if _is_covered(m.span()):
                continue
            tok = m.group(0)
            if tok.lower() in known or tok.lower() in _STOP_WORDS:
                continue
            prefix = t[: m.start()]
            at_sentence_start = (m.start() == 0) or bool(_SENT_START_PREFIX_RE.search(prefix))
            title_counts[tok] += 1
            if not at_sentence_start:
                title_mid_sentence.add(tok)

    for tok, cnt in title_counts.items():
        if tok in title_mid_sentence or cnt >= 2:
            counts[tok] += cnt

    out: list[dict[str, Any]] = []
    for term, score in counts.most_common(max_items):
        if score < 1:
            continue
        out.append({"src": term, "tgt": term, "score": int(score), "note": "auto-extracted"})
    return out


class MeetingCopilot:
    def __init__(
        self,
        memory: DialogueMemory,
        glossary: GlossaryStore,
        llm_client: LlmTranslator | None = None,
        pause_refine_cb: Any = None,
        memory_store: Any = None,
        session_id: str | None = None,
    ) -> None:
        self.memory = memory
        self.glossary = glossary
        self.llm_client = llm_client
        self.pause_refine_cb = pause_refine_cb
        # 可选跨会议 SQLite+ONNX Hybrid RAG 记忆库，用于回复建议自动引用历史决议/数据
        self.memory_store = memory_store
        self.session_id = session_id
        # 按作用域隔离滚动摘要缓存（"short" vs "full"），防止短窗口摘要污染全会纪要
        self._rolling_cache: dict[str, tuple[str, float]] = {}

    def _call_chat_structured(
        self,
        messages: list[dict[str, str]],
        *,
        response_format: dict[str, Any],
        max_tokens: int,
        timeout_sec: float,
    ) -> str:
        pause = self.pause_refine_cb
        if callable(pause):
            pause(True)
        try:
            try:
                return self.llm_client.chat_text(
                    messages,
                    stream=False,
                    max_tokens=max_tokens,
                    temperature=0.0,
                    timeout_sec=timeout_sec,
                    response_format=response_format,
                    cache_prompt=True,
                )
            except TypeError:
                return self.llm_client.chat_text(
                    messages,
                    stream=False,
                    max_tokens=max_tokens,
                    timeout_sec=timeout_sec,
                )
        finally:
            if callable(pause):
                pause(False)

    def _can_use_llm_for_copilot(self) -> bool:
        """HY-MT1.5 为纯翻译专精模型，跳过 JSON 摘要/回复生成，避免白等超时。"""
        if self.llm_client is None:
            return False
        name = str(
            getattr(self.llm_client, "model_path", None)
            or getattr(getattr(self.llm_client, "cfg", None), "model", "")
            or ""
        )
        return not is_hy_mt_model(name)

    @staticmethod
    def _coerce_extra_turns(extra_turns: list[dict[str, Any]]) -> list[Turn]:
        out: list[Turn] = []
        for idx, item in enumerate(extra_turns):
            if isinstance(item, Turn):
                out.append(item)
                continue
            if not isinstance(item, dict):
                continue
            src = str(item.get("src") or item.get("text") or "").strip()
            tgt = str(item.get("tgt") or "").strip()
            if not src and not tgt:
                continue
            ch = "peer" if str(item.get("channel") or "").lower() == "peer" else "me"
            out.append(
                Turn(
                    channel=ch,
                    src_lang=str(item.get("src_lang") or "zh"),
                    tgt_lang=str(item.get("tgt_lang") or "en"),
                    src=src,
                    tgt=tgt,
                    ts=float(item.get("ts") or (idx + 1)),
                    speaker=str(item.get("speaker") or "").strip(),
                )
            )
        return out

    def summarize_recent(
        self,
        window_sec: float = 120.0,
        *,
        extra_turns: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        scope = "full" if (extra_turns is not None or float(window_sec) > 600.0) else "short"
        if extra_turns:
            turns = self._coerce_extra_turns(extra_turns)
        else:
            turns = self.memory.since(window_sec=window_sec)
            if not turns:
                turns = self.memory.recent(10)
        if not turns:
            return {
                "summary": "最近暂无可总结的对话内容。",
                "key_points": [],
                "open_questions": [],
                "used_llm": False,
            }
        if self._can_use_llm_for_copilot():
            prev_summary, prev_ts = self._rolling_cache.get(scope, ("", 0.0))
            delta_turns = (
                [t for t in turns if t.ts > prev_ts]
                if prev_summary and prev_ts > 0.0
                else turns
            )
            if prev_summary and delta_turns:
                raw_body = (
                    f"已有摘要：{prev_summary}\n\n新增对话：\n"
                    f"{_turns_to_monolingual(delta_turns, 'zh')}"
                )
            else:
                raw_body = _turns_to_monolingual(turns, "zh")
            user_body = _budget_transcript(raw_body, max_chars=2800)
            messages = [
                {
                    "role": "system",
                    "content": "Summarize the meeting transcript concisely in Chinese. Return strict JSON.",
                },
                {"role": "user", "content": user_body},
            ]
            try:
                raw = self._call_chat_structured(
                    messages,
                    response_format=_SUMMARY_JSON_SCHEMA,
                    max_tokens=260,
                    timeout_sec=30.0,
                )
                parsed = _extract_json_block(raw)
                if parsed and parsed.get("summary"):
                    summ_txt = str(parsed.get("summary") or "")
                    self._rolling_cache[scope] = (summ_txt, max(t.ts for t in turns))
                    return {
                        "summary": summ_txt,
                        "key_points": [str(x) for x in (parsed.get("key_points") or [])][:6],
                        "open_questions": [str(x) for x in (parsed.get("open_questions") or [])][:6],
                        "used_llm": True,
                    }
            except LlmError as exc:
                print(f"[copilot] summary LLM fallback: {exc}")

        # 离线抽取式回退
        key_points = [f"[{t.role_label()}] {t.src}" for t in turns[-5:]]
        questions = [
            f"[{t.role_label()}] {t.src}"
            for t in turns
            if "?" in t.src or "？" in t.src or "?" in t.tgt
        ][-4:]
        peer_cnt = sum(1 for t in turns if t.channel == "peer")
        me_cnt = len(turns) - peer_cnt
        return {
            "summary": f"最近 {len(turns)} 轮对话（我 {me_cnt} 句 / 对方 {peer_cnt} 句），核心关注见下方要点。",
            "key_points": key_points,
            "open_questions": questions,
            "used_llm": False,
        }

    def _retrieve_cross_meeting_context(self, query: str, top_k: int = 2) -> list[dict[str, Any]]:
        """在生成回复前用 ~7ms 跨会议 Hybrid RAG 检索相关历史事实（多信号自适应门禁，+0ms 控噪）。"""
        from .memory_store import filter_relevant_hits

        ms = self.memory_store
        q = (query or "").strip()
        if ms is None or not q or not hasattr(ms, "search_hybrid"):
            return []
        try:
            hits = ms.search_hybrid(q, exclude_session=self.session_id, top_k=top_k)
        except Exception:  # noqa: BLE001
            return []
        has_dense = bool(getattr(ms, "has_dense_embedder", False))
        filtered = filter_relevant_hits(hits, has_dense=has_dense)
        out: list[dict[str, Any]] = []
        for h in filtered:
            out.append(
                {
                    "citation": h.citation,
                    "session_id": h.session_id,
                    "utt_id": h.utt_id,
                    "speaker": h.speaker,
                    "src": h.src,
                    "tgt": h.tgt,
                    "score": h.score,
                    "raw_dense": float(getattr(h, "raw_dense", 0.0)),
                    "raw_bm25": float(getattr(h, "raw_bm25", 0.0)),
                    "dense_z": float(getattr(h, "dense_z", 0.0)),
                }
            )
        return out

    def suggest_replies(self, n: int = 3, *, agent: Any = None) -> dict[str, Any]:
        turns = self.memory.recent(8)
        peer_turns = [t for t in turns if t.channel == "peer"]
        last_turn = peer_turns[-1] if peer_turns else (turns[-1] if turns else None)
        last_peer = last_turn.src if last_turn is not None else ""

        # 当最后一句较短或含指代词时，拼接上一轮上下文共同构造 RAG 检索词
        rag_query = ""
        if last_turn is not None:
            last_text = f"{last_turn.src} {last_turn.tgt}".strip()
            need_prev = len(last_turn.src) < 45 or bool(_ANAPHORA_RE.search(last_text))
            prev_turn: Turn | None = None
            if need_prev and len(turns) >= 2:
                for idx in range(len(turns) - 1, -1, -1):
                    if turns[idx] is last_turn and idx > 0:
                        prev_turn = turns[idx - 1]
                        break
            if prev_turn is not None:
                rag_query = f"{prev_turn.src} {prev_turn.tgt} {last_text}".strip()
            else:
                rag_query = last_text

        rag_citations = self._retrieve_cross_meeting_context(rag_query, top_k=2)

        if self._can_use_llm_for_copilot() and turns:
            sections: list[str] = []
            if rag_citations:
                facts = "\n".join(
                    f"{c['citation']} {_prefer_english(c.get('src', ''), c.get('tgt', ''))}"
                    for c in rag_citations
                )
                sections.append(
                    "Past meeting facts (ground replies in exact numbers/decisions if relevant):\n"
                    f"{facts}"
                )

            # 注入命中的术语表，保持专词翻译与英文回复口径一致
            if self.glossary is not None:
                recent_blob = " ".join(f"{t.src} {t.tgt}" for t in turns[-4:])
                gloss_hits = self.glossary.match_relevant(recent_blob, max_items=6)
                if gloss_hits:
                    g_lines = "\n".join(f"- {h['src']} => {h['tgt']}" for h in gloss_hits)
                    sections.append(f"Glossary terms:\n{g_lines}")

            # 若传入主动式 Agent，注入当前活跃决策与待办事项
            if agent is not None and hasattr(agent, "snapshot"):
                try:
                    snap = agent.snapshot()
                    decs = (snap.get("decisions") or [])[:3]
                    acts = [a for a in (snap.get("action_items") or []) if a.get("status", "open") == "open"][:3]
                    state_lines: list[str] = []
                    for d in decs:
                        state_lines.append(f"- Decision ({d.get('owner', '')}): {d.get('summary', '')}")
                    for a in acts:
                        dl = f" [by {a['deadline']}]" if a.get("deadline") else ""
                        state_lines.append(f"- Action ({a.get('owner', '')}): {a.get('task', '')}{dl}")
                    if state_lines:
                        sections.append("Active meeting decisions & actions:\n" + "\n".join(state_lines))
                except Exception:  # noqa: BLE001
                    pass

            conv_en = _turns_to_monolingual(turns, "en")
            sections.append(f"Recent conversation:\n{conv_en}")
            user_body = _budget_transcript("\n\n".join(sections), max_chars=2400)
            messages = [
                {
                    "role": "system",
                    "content": (
                        f"Generate {int(n)} natural spoken English reply suggestions for Me "
                        "(styles: concise, polite, technical). Ground replies in past meeting facts if provided. Return strict JSON."
                    ),
                },
                {"role": "user", "content": user_body},
            ]
            try:
                raw = self._call_chat_structured(
                    messages,
                    response_format=_REPLIES_JSON_SCHEMA,
                    max_tokens=180,
                    timeout_sec=20.0,
                )
                parsed = _extract_json_block(raw)
                items = (parsed or {}).get("replies") or []
                replies = [
                    {"style": str(r.get("style") or "reply"), "text": str(r.get("text") or "").strip()}
                    for r in items
                    if isinstance(r, dict) and str(r.get("text") or "").strip()
                ][:n]
                if replies:
                    return {"replies": replies, "used_llm": True, "rag_citations": rag_citations}
            except LlmError as exc:
                print(f"[copilot] replies LLM fallback: {exc}")

        # 离线实用回退模板（命中跨会议记忆时直接带出真实历史依据，优先英文）
        ctx_snip = f' regarding "{last_peer[:48]}"' if last_peer else ""
        if rag_citations:
            top_fact = rag_citations[0]
            fact_text = _prefer_english(top_fact.get("src", ""), top_fact.get("tgt", ""))[:90]
            tech_reply = f"Per our previous note {top_fact['citation']}: {fact_text}"
        else:
            tech_reply = "Let's check the metrics and edge cases first, then confirm the rollout timeline."
        fallback = [
            {"style": "concise", "text": "Got it—that makes sense. Let's move forward with that."},
            {
                "style": "polite",
                "text": f"Thanks for bringing that up{ctx_snip}. Could you share a bit more detail?",
            },
            {"style": "technical", "text": tech_reply},
        ]
        return {
            "replies": fallback[: max(1, int(n))],
            "used_llm": False,
            "rag_citations": rag_citations,
        }

    def generate_post_meeting_summary(
        self,
        segments: list[Any],
        session_dir: Path | str,
    ) -> dict[str, Any]:
        out_dir = Path(session_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        texts: list[str] = []
        lines: list[str] = []
        decisions: list[str] = []
        actions: list[str] = []

        zh_lines: list[str] = []
        for seg in segments:
            who = getattr(seg, "speaker", "") or "发言"
            src = str(getattr(seg, "src", "") or "")
            tgt = str(getattr(seg, "tgt", "") or "")
            texts.extend([src, tgt])
            lines.append(f"- **[{who}]** {src} / {tgt}")
            zh_txt = src if re.search(r"[\u4e00-\u9fff]", src) else (tgt or src)
            zh_lines.append(f"[{who}] {zh_txt}")
            low = f"{src} {tgt}".lower()
            if any(k in low for k in ("agree", "decided", "confirm", "确认", "决定", "同意", "定下来")):
                decisions.append(f"[{who}] {src}")
            if any(k in low for k in ("will ", "todo", "action", "follow up", "send", "发你", "我来", "跟进")):
                actions.append(f"[{who}] {src}")

        exec_summary = f"共记录 {len(segments)} 条双语片段。"
        used_llm = False
        if self._can_use_llm_for_copilot() and zh_lines:
            budgeted = _budget_transcript("\n".join(zh_lines), max_chars=2800)
            messages = [
                {
                    "role": "system",
                    "content": "请根据中文会议记录生成结构化纪要（摘要/决策/待办），严格返回 JSON。",
                },
                {"role": "user", "content": budgeted},
            ]
            try:
                raw = self._call_chat_structured(
                    messages,
                    response_format=_POST_SUMMARY_JSON_SCHEMA,
                    max_tokens=420,
                    timeout_sec=35.0,
                )
                parsed = _extract_json_block(raw)
                if parsed and parsed.get("summary"):
                    exec_summary = str(parsed["summary"])
                    decisions = [str(x) for x in (parsed.get("decisions") or decisions)]
                    actions = [str(x) for x in (parsed.get("actions") or actions)]
                    used_llm = True
            except LlmError as exc:
                print(f"[copilot] post-meeting LLM fallback: {exc}")

        md_parts = [
            "# 会议双语纪要",
            "",
            "## 执行摘要",
            exec_summary,
            "",
            "## 关键决策",
            *(f"- {d}" for d in (decisions or ["（暂未识别到显式决策句）"])),
            "",
            "## 待办事项 (Action Items)",
            *(f"- [ ] {a}" for a in (actions or ["（暂未识别到显式待办句）"])),
            "",
            "## 双语摘录（前 20 条）",
            *(lines[:20] or ["（无记录）"]),
            "",
        ]
        summary_path = out_dir / "summary.md"
        summary_path.write_text("\n".join(md_parts), encoding="utf-8")

        suggestions = extract_candidate_terms(
            texts, known_keys=self.glossary.known_src_keys(), max_items=20
        )
        sug_path = out_dir / "glossary_suggestions.json"
        sug_path.write_text(
            json.dumps({"suggestions": suggestions}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return {
            "summary_path": str(summary_path),
            "suggestions_path": str(sug_path),
            "suggestions_count": len(suggestions),
            "used_llm": used_llm,
        }


def apply_glossary_suggestions(
    session_dir: Path | str,
    glossary_store: GlossaryStore,
    *,
    terms: list[str] | None = None,
) -> list[dict[str, str]]:
    """将 glossary_suggestions.json 中的术语合入 GlossaryStore（数据飞轮闭环）。"""
    path = Path(session_dir) / "glossary_suggestions.json"
    if not path.is_file():
        raise FileNotFoundError(f"缺少术语建议文件: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    items = data.get("suggestions") or []
    allow = {t.strip().lower() for t in terms} if terms else None
    added: list[dict[str, str]] = []
    for it in items:
        if not isinstance(it, dict):
            continue
        src = str(it.get("src") or "").strip()
        tgt = str(it.get("tgt") or src).strip()
        if not src:
            continue
        if allow is not None and src.lower() not in allow:
            continue
        added.append(glossary_store.add(src, tgt, note=str(it.get("note") or "flywheel")))
    return added
