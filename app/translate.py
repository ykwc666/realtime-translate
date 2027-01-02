from __future__ import annotations

import os
import re
import threading
import time
from dataclasses import dataclass
from typing import Callable

from . import config
from .context_memory import DialogueMemory
from .glossary import GlossaryStore
from .mt_llm import LlmError, LlmTranslator, create_llm_translator
from .mt_postedit import postedit_en_zh, postedit_zh_en
from .mt_tm import lookup_tm


@dataclass
class TranslateResult:
    src_lang: str
    tgt_lang: str
    text: str
    ms: float
    from_tm: bool = False
    # 仅观测（harvest）：postedit 前的模型/TM 文本；生产路径不变。
    mt_raw: str | None = None
    engine: str = "ct2"
    draft_text: str | None = None
    fallback_used: bool = False


def detect_lang(text: str) -> str:
    """双语通话场景的粗略中/英检测。"""
    t = text.strip()
    if not t:
        return "zh"
    latin = len(re.findall(r"[A-Za-z]", t))
    cjk = len(re.findall(r"[\u4e00-\u9fff]", t))
    if latin >= cjk * 2 and latin >= 2:
        return "en"
    return "zh"


_ZH_PRONOUN_RE = re.compile(r"[它他她这那其]")
_EN_PRONOUN_RE = re.compile(r"\b(?:it|this|that|they|them|he|she)\b", re.I)


def _is_simple_short_utterance(text: str, src_lang: str) -> bool:
    t = (text or "").strip()
    if not t:
        return True
    core = re.sub(r"[。？！?!.，,、；;：:\s]+", "", t)
    if src_lang == "zh":
        return len(core) <= 6 and not _ZH_PRONOUN_RE.search(t)
    words = [w for w in re.split(r"\s+", re.sub(r"[.?!,;:'\"]+", "", t).strip()) if w]
    return len(words) <= 3 and not _EN_PRONOUN_RE.search(t)


class Translator:
    def __init__(
        self,
        *,
        lazy_init: bool = False,
        engine: str | None = None,
        memory: DialogueMemory | None = None,
        glossary: GlossaryStore | None = None,
        llm_client: LlmTranslator | None = None,
    ) -> None:
        os.environ.setdefault("OMP_NUM_THREADS", str(config.MT_THREADS))
        self.backend = config.MT_BACKEND
        self.engine = (engine or getattr(config, "MT_ENGINE", "ct2") or "ct2").strip().lower()
        self.memory = memory
        self.glossary = glossary
        self.llm_client = llm_client
        self._init_lock = threading.Lock()
        self._ready = threading.Event()
        self._init_error: Exception | None = None
        self._init_thread: threading.Thread | None = None
        if lazy_init:
            self._ready.clear()
        else:
            self._do_init()

    def _do_init(self) -> None:
        if self.backend == "ct2":
            self._init_ct2()
        else:
            self._init_transformers()
        self._init_error = None
        self._ready.set()

    def start_async_init(
        self,
        on_status: Callable[[str, float | None, str], None] | None = None,
    ) -> None:
        """后台异步加载 MT 模型；已就绪则立即回调 ready。"""
        with self._init_lock:
            if self._ready.is_set() and self._init_error is None:
                if on_status:
                    on_status("ready", 0.0, "already loaded")
                return
            if self._init_thread is not None and self._init_thread.is_alive():
                return

            def _load() -> None:
                t0 = time.perf_counter()
                if on_status:
                    on_status("loading", None, f"loading MT ({self.backend})")
                try:
                    self._do_init()
                    ms = (time.perf_counter() - t0) * 1000.0
                    if on_status:
                        on_status("ready", ms, "")
                except Exception as exc:  # noqa: BLE001
                    self._init_error = exc
                    self._ready.set()
                    print(f"[load] MT 后台加载失败: {exc}", flush=True)
                    if on_status:
                        on_status("error", (time.perf_counter() - t0) * 1000.0, str(exc))

            self._init_thread = threading.Thread(
                target=_load, name="mt-loader", daemon=True
            )
            self._init_thread.start()

    def wait_ready(self, timeout: float = 60.0) -> bool:
        if self._ready.is_set():
            if self._init_error is not None:
                raise self._init_error
            return True
        ok = self._ready.wait(timeout=timeout)
        if not ok:
            raise TimeoutError(f"MT 模型在 {timeout:.1f}s 内未就绪")
        if self._init_error is not None:
            raise self._init_error
        return True

    def _init_transformers(self) -> None:
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self._tok_zh_en = AutoTokenizer.from_pretrained(str(config.OPUS_ZH_EN))
        self._mt_zh_en = AutoModelForSeq2SeqLM.from_pretrained(str(config.OPUS_ZH_EN))
        self._tok_en_zh = AutoTokenizer.from_pretrained(str(config.OPUS_EN_ZH))
        self._mt_en_zh = AutoModelForSeq2SeqLM.from_pretrained(str(config.OPUS_EN_ZH))
        self._mt_zh_en.eval()
        self._mt_en_zh.eval()

    def _init_ct2(self) -> None:
        import ctranslate2

        from .mt_spm import SpmTokenizer

        if not config.OPUS_ZH_EN_CT2.exists() or not config.OPUS_EN_ZH_CT2.exists():
            raise FileNotFoundError(
                "缺少 CT2 模型，请先运行: python scripts/convert_opus_ct2.py"
            )
        t0 = time.perf_counter()
        self._tok_zh_en = SpmTokenizer(
            config.OPUS_ZH_EN / "source.spm",
            config.OPUS_ZH_EN / "target.spm",
        )
        self._tok_en_zh = SpmTokenizer(
            config.OPUS_EN_ZH / "source.spm",
            config.OPUS_EN_ZH / "target.spm",
        )
        print("[load] 加载 MT 模型（2×78MB，首次约 5s）…", flush=True)
        threads = max(1, int(config.MT_THREADS))
        self._mt_zh_en = ctranslate2.Translator(
            str(config.OPUS_ZH_EN_CT2),
            device="cpu",
            compute_type="int8",
            inter_threads=1,
            intra_threads=threads,
        )
        self._mt_en_zh = ctranslate2.Translator(
            str(config.OPUS_EN_ZH_CT2),
            device="cpu",
            compute_type="int8",
            inter_threads=1,
            intra_threads=threads,
        )
        print(
            f"[load] MT 中<->英 就绪 {(time.perf_counter() - t0):.1f}s",
            flush=True,
        )

    def _get_llm(self):
        if self.llm_client is None:
            self.llm_client = create_llm_translator()
        return self.llm_client

    def warmup_llm(
        self,
        on_status: Callable[[str, float | None, str], None] | None = None,
    ) -> None:
        llm = self._get_llm()
        starter = getattr(llm, "start_async_load", None)
        if callable(starter):
            starter(on_status=on_status)
            waiter = getattr(llm, "wait_ready", None)
            if callable(waiter):
                waiter(timeout=60.0)
        elif on_status:
            on_status("skipped", None, "http backend")

    def _translate_ct2_or_tf(
        self,
        text: str,
        src: str,
        tgt: str,
        *,
        beam_override: int | None = None,
    ) -> tuple[str, str, bool]:
        hit = lookup_tm(text, src)
        if hit is not None:
            return hit, hit, True
        if not self._ready.is_set():
            self.wait_ready(timeout=60.0)
        elif self._init_error is not None:
            raise self._init_error
        if self.backend == "ct2":
            try:
                raw = self._translate_ct2(text, src, beam_override=beam_override)
            except TypeError:
                raw = self._translate_ct2(text, src)
        else:
            raw = self._translate_transformers(text, src)
        translated = raw
        if src == "zh" and tgt == "en":
            translated = postedit_zh_en(text, raw)
        elif src == "en" and tgt == "zh":
            translated = postedit_en_zh(text, raw)
        if self.glossary is not None:
            direction = f"{src}-{tgt}"
            translated = self.glossary.apply_exact_hints(text, translated, direction=direction)
        return translated, raw, False

    def should_refine_with_llm(self, text: str, src_lang: str, tgt_lang: str) -> bool:
        """判断 hybrid 异步精修是否应调用 LLM（遵守 MT_SMART_ROUTE_SIMPLE）。"""
        t = (text or "").strip()
        if not t:
            return False
        if not bool(getattr(config, "MT_SMART_ROUTE_SIMPLE", False)):
            return True
        direction = f"{src_lang}-{tgt_lang}"
        gloss_hits = (
            self.glossary.match_relevant(t, direction=direction)
            if self.glossary is not None
            else []
        )
        if gloss_hits:
            return True
        return not _is_simple_short_utterance(t, src_lang)

    def _context_turns(self) -> list:
        if self.memory is None:
            return []
        stable_fn = getattr(self.memory, "recent_prefix_stable", None)
        if callable(stable_fn):
            block_size = getattr(self.memory, "max_turns", None)
            if block_size is not None:
                try:
                    return stable_fn(block_size=int(block_size))
                except TypeError:
                    return stable_fn()
            return stable_fn()
        return self.memory.recent()

    def refine_with_llm(
        self,
        text: str,
        src_lang: str,
        tgt_lang: str,
        *,
        channel: str = "me",
        speaker: str = "",
        on_token: Callable[[str], None] | None = None,
    ) -> str | None:
        """后台异步 LLM 精修（不阻塞音频线程）；失败返回 None。"""
        text = (text or "").strip()
        if not text:
            return None
        ctx_turns = self._context_turns()
        direction = f"{src_lang}-{tgt_lang}"
        gloss_hits = (
            self.glossary.match_relevant(text, direction=direction)
            if self.glossary is not None
            else []
        )
        try:
            res = self._get_llm().translate(
                text,
                src_lang,
                tgt_lang,
                context_turns=ctx_turns,
                glossary_entries=gloss_hits,
                on_token=on_token,
            )
            refined = (res.text or "").strip()
            if refined:
                self._record_memory(
                    channel=channel,
                    src_lang=src_lang,
                    tgt_lang=tgt_lang,
                    src=text,
                    tgt=refined,
                    speaker=speaker,
                )
                return refined
        except LlmError as exc:
            print(f"[MT async refine skipped] {exc}")
        return None

    def _record_memory(
        self,
        *,
        channel: str,
        src_lang: str,
        tgt_lang: str,
        src: str,
        tgt: str,
        speaker: str = "",
    ) -> None:
        if self.memory is not None and tgt:
            try:
                self.memory.add_turn(
                    channel=channel,
                    src_lang=src_lang,
                    tgt_lang=tgt_lang,
                    src=src,
                    tgt=tgt,
                    speaker=speaker,
                )
            except TypeError:
                self.memory.add_turn(
                    channel=channel,
                    src_lang=src_lang,
                    tgt_lang=tgt_lang,
                    src=src,
                    tgt=tgt,
                )

    def translate(
        self,
        text: str,
        src_lang: str | None = None,
        *,
        channel: str = "me",
        speaker: str = "",
        on_draft: Callable[[str], None] | None = None,
        on_token: Callable[[str], None] | None = None,
        record_memory: bool = True,
    ) -> TranslateResult:
        text = (text or "").strip()
        if not text:
            return TranslateResult("zh", "en", "", 0.0)

        src = src_lang or detect_lang(text)
        tgt = "en" if src == "zh" else "zh"
        t0 = time.perf_counter()
        active_engine = (self.engine or "ct2").strip().lower()

        if active_engine not in ("llm", "hybrid"):
            if not self._ready.is_set() and lookup_tm(text, src) is None:
                self.wait_ready(timeout=60.0)
            translated, raw, from_tm = self._translate_ct2_or_tf(text, src, tgt)
            ms = (time.perf_counter() - t0) * 1000
            if record_memory:
                self._record_memory(
                    channel=channel, src_lang=src, tgt_lang=tgt, src=text, tgt=translated, speaker=speaker
                )
            return TranslateResult(
                src, tgt, translated, ms, from_tm=from_tm, mt_raw=raw, engine="ct2"
            )

        ctx_turns = self._context_turns()
        direction = f"{src}-{tgt}"
        gloss_hits = (
            self.glossary.match_relevant(text, direction=direction)
            if self.glossary is not None
            else []
        )
        # 智能短句路由：无术语且无指代的极短口语直走极速 CT2/TM
        if (
            bool(getattr(config, "MT_SMART_ROUTE_SIMPLE", False))
            and not gloss_hits
            and _is_simple_short_utterance(text, src)
        ):
            translated, raw, from_tm = self._translate_ct2_or_tf(text, src, tgt)
            ms = (time.perf_counter() - t0) * 1000
            if record_memory:
                self._record_memory(
                    channel=channel, src_lang=src, tgt_lang=tgt, src=text, tgt=translated, speaker=speaker
                )
            return TranslateResult(
                src, tgt, translated, ms, from_tm=from_tm, mt_raw=raw, engine="ct2"
            )

        draft_text: str | None = None
        draft_raw: str | None = None
        draft_tm = False
        if active_engine == "hybrid":
            try:
                draft_text, draft_raw, draft_tm = self._translate_ct2_or_tf(text, src, tgt)
                if callable(on_draft) and draft_text:
                    on_draft(draft_text)
            except Exception as exc:  # noqa: BLE001
                print(f"[MT hybrid draft error] {exc}")

        try:
            llm_res = self._get_llm().translate(
                text,
                src,
                tgt,
                context_turns=ctx_turns,
                glossary_entries=gloss_hits,
                on_token=on_token,
            )
            final_text = llm_res.text or draft_text or ""
            ms = (time.perf_counter() - t0) * 1000
            if record_memory:
                self._record_memory(
                    channel=channel, src_lang=src, tgt_lang=tgt, src=text, tgt=final_text, speaker=speaker
                )
            return TranslateResult(
                src,
                tgt,
                final_text,
                ms,
                from_tm=False,
                mt_raw=final_text,
                engine="llm" if active_engine == "llm" else "hybrid",
                draft_text=draft_text,
                fallback_used=False,
            )
        except LlmError as exc:
            print(f"[MT LLM fallback->ct2] {exc}")
            if draft_text is not None:
                final_text, raw, from_tm = draft_text, draft_raw or draft_text, draft_tm
            else:
                final_text, raw, from_tm = self._translate_ct2_or_tf(text, src, tgt)
            ms = (time.perf_counter() - t0) * 1000
            if record_memory:
                self._record_memory(
                    channel=channel, src_lang=src, tgt_lang=tgt, src=text, tgt=final_text, speaker=speaker
                )
            return TranslateResult(
                src,
                tgt,
                final_text,
                ms,
                from_tm=from_tm,
                mt_raw=raw,
                engine="ct2",
                draft_text=draft_text,
                fallback_used=True,
            )

    def _translate_transformers(self, text: str, src: str) -> str:
        tok = self._tok_zh_en if src == "zh" else self._tok_en_zh
        mt = self._mt_zh_en if src == "zh" else self._mt_en_zh
        batch = tok(text, return_tensors="pt", truncation=True, max_length=256)
        gen_cfg = getattr(mt, "generation_config", None)
        if gen_cfg is not None and getattr(gen_cfg, "max_length", None) is not None:
            gen_cfg.max_length = None
        out = mt.generate(**batch, max_new_tokens=128)
        return tok.decode(out[0], skip_special_tokens=True).strip()

    def _ct2_decode_kwargs(
        self, text: str, *, beam_override: int | None = None
    ) -> dict:
        """按 config 选择 CT2 beam / 防重复参数（支持草稿强制 greedy）。"""
        if beam_override is not None:
            return {
                "beam_size": max(1, int(beam_override)),
                "no_repeat_ngram_size": int(getattr(config, "MT_NO_REPEAT_NGRAM", 0)),
                "repetition_penalty": float(
                    getattr(config, "MT_REPETITION_PENALTY", 1.0)
                ),
            }
        min_chars = int(getattr(config, "MT_BEAM_MIN_SRC_CHARS", 0) or 0)
        use_long = min_chars > 0 and len((text or "").strip()) >= min_chars
        if use_long:
            return {
                "beam_size": int(getattr(config, "MT_DECODE_BEAM_LONG", 3)),
                "no_repeat_ngram_size": int(
                    getattr(config, "MT_NO_REPEAT_NGRAM_LONG", 3)
                ),
                "repetition_penalty": float(
                    getattr(config, "MT_REPETITION_PENALTY_LONG", 1.1)
                ),
            }
        return {
            "beam_size": int(getattr(config, "MT_DECODE_BEAM", 1)),
            "no_repeat_ngram_size": int(getattr(config, "MT_NO_REPEAT_NGRAM", 0)),
            "repetition_penalty": float(
                getattr(config, "MT_REPETITION_PENALTY", 1.0)
            ),
        }

    def _translate_ct2(
        self, text: str, src: str, *, beam_override: int | None = None
    ) -> str:
        tok = self._tok_zh_en if src == "zh" else self._tok_en_zh
        mt = self._mt_zh_en if src == "zh" else self._mt_en_zh
        ids = tok.encode(text, truncation=True, max_length=256)
        tokens = tok.convert_ids_to_tokens(ids)
        kw = self._ct2_decode_kwargs(text, beam_override=beam_override)
        max_dec = max(128, min(256, int(len(tokens) * 1.8) + 16))
        try:
            results = mt.translate_batch(
                [tokens],
                beam_size=kw["beam_size"],
                no_repeat_ngram_size=kw["no_repeat_ngram_size"],
                repetition_penalty=kw["repetition_penalty"],
                max_decoding_length=max_dec,
            )
        except TypeError as exc:
            print(f"[MT decode fallback] {exc}")
            results = mt.translate_batch(
                [tokens],
                beam_size=1,
                max_decoding_length=max_dec,
            )
        out_tokens = results[0].hypotheses[0]
        return tok.decode(
            tok.convert_tokens_to_ids(out_tokens), skip_special_tokens=True
        ).strip()
