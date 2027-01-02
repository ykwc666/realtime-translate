"""双层流式草稿译文调度器 + LocalAgreement-N 同传防闪烁策略（视觉层与 TTS 语音层彻底解耦）。

在说话中途，仅当 partial 稳定且达到防抖间隔时，用单工作线程后台跑一次
轻量 CT2 草稿翻译，经 LocalAgreement-2（连续两次解码最长公共前缀单调锁定）
稳定化后，发布 DraftMtEvent 推向字幕页（锁定前缀稳态展示 + 尾部浅色草稿）。
绝不写入 DialogueMemory，也绝不入队 TTS。
"""
from __future__ import annotations

import collections
import re
import threading
import time
from dataclasses import dataclass
from typing import Any

from . import config
from .event_bus import DraftMtEvent, EventBus

# 中英混排 token 切分：英文词/数字作为整体，中文单字/标点单独切分，空白附着于前词以无损还原
_TOKEN_EN_RE = re.compile(r"\S+\s*")
_TOKEN_ZH_RE = re.compile(r"[A-Za-z0-9_]+(?:['.-][A-Za-z0-9_]+)*\s*|[^\s]\s*")


def _tokenize_for_agreement(text: str, tgt_lang: str = "en") -> list[str]:
    s = (text or "").strip()
    if not s:
        return []
    if (tgt_lang or "en").lower().startswith("zh"):
        return _TOKEN_ZH_RE.findall(s)
    return _TOKEN_EN_RE.findall(s)


_TERM_PUNCT_STRIP = ".?!。？！"


def _norm_tok(tok: str, *, is_last: bool = False) -> str:
    s = tok.strip().lower()
    if is_last:
        stripped = s.rstrip(_TERM_PUNCT_STRIP)
        if stripped:
            return stripped
    return s


def _lcp_len(seqs: list[list[str]]) -> int:
    if not seqs:
        return 0
    min_len = min(len(s) for s in seqs)
    k = 0
    while k < min_len:
        ref = _norm_tok(seqs[0][k], is_last=(k == len(seqs[0]) - 1))
        if all(
            _norm_tok(s[k], is_last=(k == len(s) - 1)) == ref for s in seqs[1:]
        ):
            k += 1
        else:
            break
    return k


@dataclass(frozen=True)
class AgreementResult:
    display_tgt: str
    committed_tgt: str
    provisional_tgt: str
    raw_erased: int
    effective_erased: int


class LocalAgreementPolicy:
    """IWSLT 同声传译标准 LocalAgreement-N 前缀锁定策略（默认 N=2）。

    特点：
    - 连续 N 次译文假设的最长公共前缀（LCP）单调锁定，永不回退闪烁；
    - 即使最新假设在已锁定前缀内部发生抖动，也保留已锁定前缀并在尾部对齐拼接；
    - 同步统计原始擦除量（raw_erased）与稳定后实际擦除量（effective_erased），
      直接量化同传核心指标 Normalized Erasure (NE / 闪烁率)。
    """

    def __init__(self, n: int = 2) -> None:
        self.n = max(0, int(n))
        self._history: collections.deque[list[str]] = collections.deque(
            maxlen=max(1, self.n)
        )
        self._committed_tokens: list[str] = []
        self._last_raw_tokens: list[str] = []
        self._last_display_tokens: list[str] = []
        self.updates: int = 0
        self.raw_erased_tokens: int = 0
        self.effective_erased_tokens: int = 0
        self.committed_updates: int = 0

    def reset(self) -> None:
        self._history.clear()
        self._committed_tokens = []
        self._last_raw_tokens = []
        self._last_display_tokens = []

    @property
    def committed_text(self) -> str:
        return "".join(self._committed_tokens).strip()

    def stats(self) -> dict[str, float | int]:
        raw = self.raw_erased_tokens
        eff = self.effective_erased_tokens
        reduction = ((raw - eff) / raw) if raw > 0 else 0.0
        return {
            "updates": self.updates,
            "committed_updates": self.committed_updates,
            "raw_erased_tokens": raw,
            "effective_erased_tokens": eff,
            "flicker_reduction_ratio": round(max(0.0, reduction), 4),
        }

    def update(self, hypothesis: str, *, tgt_lang: str = "en") -> AgreementResult:
        hyp = (hypothesis or "").strip()
        toks = _tokenize_for_agreement(hyp, tgt_lang=tgt_lang)
        self.updates += 1

        # 统计不加 LA-N 时原始译文的回退擦除 token 数
        if self._last_raw_tokens:
            raw_lcp = _lcp_len([self._last_raw_tokens, toks])
            raw_erased = max(0, len(self._last_raw_tokens) - raw_lcp)
        else:
            raw_erased = 0
        self.raw_erased_tokens += raw_erased
        self._last_raw_tokens = list(toks)

        if self.n <= 1 or not toks:
            self._last_display_tokens = list(toks)
            self.effective_erased_tokens += raw_erased
            return AgreementResult(
                display_tgt=hyp,
                committed_tgt="",
                provisional_tgt=hyp,
                raw_erased=raw_erased,
                effective_erased=raw_erased,
            )

        self._history.append(toks)

        # 当收集满 N 次假设时，计算 N 路最长公共前缀并单调推进已锁定前缀
        if len(self._history) >= self.n:
            hist_list = list(self._history)
            lcp = _lcp_len(hist_list)
            if lcp > len(self._committed_tokens):
                # 若最新假设在 lcp 处恰为带句末标点的末 token，而历史中存在不带句末标点的继续假设，
                # 优先取无尾标点形式作为锁定前缀，防止 Opus-MT 临时句号被锁进句中
                cand = list(toks[:lcp])
                if lcp == len(toks) and any(len(h) > lcp for h in hist_list):
                    for h in reversed(hist_list):
                        if len(h) > lcp:
                            cand = list(h[:lcp])
                            break
                # 确保新锁定前缀与旧已锁定前缀兼容（单调不回退）
                if not self._committed_tokens or _lcp_len(
                    [self._committed_tokens, cand]
                ) == len(self._committed_tokens):
                    self._committed_tokens = cand
                    self.committed_updates += 1

        # 构造防闪烁展示：锁定前缀不动 + 提取最新假设中位于锁定前缀之后的未定尾部
        c_len = len(self._committed_tokens)
        if c_len == 0:
            display_tokens = list(toks)
            provisional_tokens = list(toks)
        else:
            prefix_match = _lcp_len([self._committed_tokens, toks])
            if prefix_match == c_len:
                provisional_tokens = list(toks[c_len:])
            else:
                # 发生了已锁前缀内抖动：尝试按最后 1–2 个锁定 token 在新假设中重对齐
                tail_start = min(len(toks), c_len)
                anchor_found = False
                last_anchor = _norm_tok(self._committed_tokens[-1], is_last=True)
                for idx in range(max(0, c_len - 2), min(len(toks), c_len + 3)):
                    if _norm_tok(toks[idx], is_last=(idx == len(toks) - 1)) == last_anchor:
                        tail_start = idx + 1
                        anchor_found = True
                        break
                if not anchor_found and c_len >= 2:
                    prev_anchor = _norm_tok(self._committed_tokens[-2])
                    for idx in range(max(0, c_len - 3), min(len(toks), c_len + 2)):
                        if _norm_tok(toks[idx]) == prev_anchor:
                            tail_start = min(len(toks), idx + 2)
                            anchor_found = True
                            break
                if anchor_found:
                    provisional_tokens = list(toks[tail_start:])
                else:
                    # 守卫大幅改写：若新假设与已锁前缀重合度过低，不硬拼不兼容尾部以免出现拼接乱句
                    committed_set = {_norm_tok(t, is_last=True) for t in self._committed_tokens}
                    prefix_set = {
                        _norm_tok(t, is_last=(i == len(toks) - 1))
                        for i, t in enumerate(toks[: min(len(toks), c_len + 2)])
                    }
                    overlap = len(committed_set & prefix_set) / float(max(1, len(committed_set)))
                    if overlap >= 0.4:
                        provisional_tokens = list(toks[tail_start:])
                    else:
                        provisional_tokens = []
            display_tokens = list(self._committed_tokens) + provisional_tokens

        if self._last_display_tokens:
            eff_lcp = _lcp_len([self._last_display_tokens, display_tokens])
            eff_erased = max(0, len(self._last_display_tokens) - eff_lcp)
        else:
            eff_erased = 0
        self.effective_erased_tokens += eff_erased
        self._last_display_tokens = list(display_tokens)

        committed_str = "".join(self._committed_tokens).strip()
        provisional_str = "".join(provisional_tokens).strip()
        if committed_str and provisional_str:
            sep = (
                ""
                if (tgt_lang or "en").lower().startswith("zh")
                and not (committed_str[-1].isascii() and provisional_str[0].isascii())
                else " "
            )
            display_str = f"{committed_str}{sep}{provisional_str}"
        else:
            display_str = committed_str or provisional_str

        return AgreementResult(
            display_tgt=display_str,
            committed_tgt=committed_str,
            provisional_tgt=provisional_str,
            raw_erased=raw_erased,
            effective_erased=eff_erased,
        )


class StreamingDraftTranslator:
    """单工作线程 + 合并丢弃过期请求（coalescing）+ LocalAgreement-2 防闪烁视觉草稿译者。"""

    def __init__(
        self,
        translator: Any,
        event_bus: EventBus | None = None,
        *,
        channel: str = "me",
        min_interval_sec: float | None = None,
        min_chars: int | None = None,
        min_delta_chars: int | None = None,
        agreement_n: int | None = None,
    ) -> None:
        self.translator = translator
        self.event_bus = event_bus
        self.channel = "peer" if channel == "peer" else "me"
        self.min_interval_sec = float(
            min_interval_sec
            if min_interval_sec is not None
            else getattr(config, "STREAM_MT_MIN_INTERVAL_SEC", 0.9)
        )
        self.min_chars = int(
            min_chars
            if min_chars is not None
            else getattr(config, "STREAM_MT_MIN_CHARS", 4)
        )
        self.min_delta_chars = int(
            min_delta_chars
            if min_delta_chars is not None
            else getattr(config, "STREAM_MT_MIN_DELTA_CHARS", 2)
        )
        la_n = (
            int(agreement_n)
            if agreement_n is not None
            else int(getattr(config, "STREAM_MT_LOCAL_AGREEMENT_N", 2) or 0)
        )
        self.agreement = LocalAgreementPolicy(n=la_n)
        self._lock = threading.Lock()
        self._utt_id = 0
        self._last_src = ""
        self._last_submit_t = 0.0
        self._pending: tuple[int, str, str] | None = None
        self._worker_busy = False
        self._last_ct2_cache: tuple[int, str, str, str, str, bool] | None = None
        self.emitted_count = 0

    def reset(self, utt_id: int = 0) -> None:
        with self._lock:
            self._utt_id = int(utt_id)
            self._last_src = ""
            self._last_submit_t = 0.0
            self._pending = None
            if int(utt_id) >= 0:
                self._last_ct2_cache = None
            self.agreement.reset()

    def lookup_cached_draft(
        self, utt_id: int, src: str, src_lang: str
    ) -> tuple[str, str, bool] | None:
        """零开销 Draft-to-Final 精确缓存：若终句文本与已译草稿完全一致，直接 0ms 复用 CT2 结果。"""
        s = (src or "").strip()
        if not s:
            return None
        with self._lock:
            c = self._last_ct2_cache
            if c is not None and c[0] == int(utt_id) and c[1] == s and c[2] == src_lang:
                return c[3], c[4], c[5]
        return None

    def offer(
        self,
        text: str,
        *,
        src_lang: str = "zh",
        utt_id: int = 0,
        trailing_silence_sec: float | None = None,
    ) -> bool:
        """非阻塞提交 partial；符合防抖与增量门槛时返回 True 并异步翻译。"""
        if not bool(getattr(config, "STREAM_DRAFT_MT_ENABLED", True)):
            return False
        # 已有明显停顿（即将触发投机/收句）时不再提交临时草稿，避免与 Final CT2 抢锁/队头阻塞
        if trailing_silence_sec is not None and float(trailing_silence_sec) >= 0.08:
            return False
        s = (text or "").strip()
        if len(s) < self.min_chars:
            return False
        now = time.perf_counter()
        with self._lock:
            if int(utt_id) != self._utt_id:
                self._utt_id = int(utt_id)
                self._last_src = ""
                self._last_submit_t = 0.0
                self._pending = None
                self.agreement.reset()
            if s == self._last_src:
                return False
            if self._last_src and abs(len(s) - len(self._last_src)) < self.min_delta_chars:
                # 若内容前缀完全不同仍允许更新，避免等长纠错被抑制
                if s.startswith(self._last_src[: max(1, len(self._last_src) - 1)]):
                    return False
            if self._last_submit_t > 0 and (now - self._last_submit_t) < self.min_interval_sec:
                return False
            self._last_src = s
            self._last_submit_t = now
            # 覆盖未执行的旧请求（coalesce）
            self._pending = (int(utt_id), s, src_lang)
            if self._worker_busy:
                return True
            self._worker_busy = True

        threading.Thread(target=self._drain, name="draft-mt", daemon=True).start()
        return True

    def _drain(self) -> None:
        while True:
            with self._lock:
                job = self._pending
                self._pending = None
                if job is None:
                    self._worker_busy = False
                    return
                utt_id, src, src_lang = job
                cur_utt = self._utt_id
            if utt_id != cur_utt:
                continue
            try:
                tgt_lang = "en" if src_lang == "zh" else "zh"
                # 只做极速 greedy (beam=1) 草稿，不污染对话记忆、不队头阻塞 Final CT2
                draft_fn = getattr(self.translator, "_translate_ct2_or_tf", None)
                if callable(draft_fn):
                    try:
                        draft_text, draft_raw, draft_tm = draft_fn(
                            src, src_lang, tgt_lang, beam_override=1
                        )
                    except TypeError:
                        draft_text, draft_raw, draft_tm = draft_fn(src, src_lang, tgt_lang)
                else:
                    res = self.translator.translate(src, src_lang=src_lang)
                    draft_text = getattr(res, "text", "") or ""
                    draft_raw, draft_tm = draft_text, False
                draft_text = (draft_text or "").strip()
                if not draft_text:
                    continue
                with self._lock:
                    if utt_id != self._utt_id:
                        continue
                    self._last_ct2_cache = (
                        int(utt_id),
                        src,
                        src_lang,
                        draft_text,
                        str(draft_raw or draft_text),
                        bool(draft_tm),
                    )
                    ag = self.agreement.update(draft_text, tgt_lang=tgt_lang)
                    self.emitted_count += 1
                bus = self.event_bus
                if bus is not None:
                    bus.publish(
                        DraftMtEvent(
                            channel=self.channel,
                            src=src,
                            draft_tgt=ag.display_tgt,
                            src_lang=src_lang,
                            tgt_lang=tgt_lang,
                            utt_id=utt_id,
                            committed_tgt=ag.committed_tgt,
                            provisional_tgt=ag.provisional_tgt,
                        )
                    )
            except Exception as exc:  # noqa: BLE001
                print(f"[draft-mt] error: {exc}")
