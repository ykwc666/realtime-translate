from __future__ import annotations

import os
import re
import threading
import time
from dataclasses import dataclass
from typing import Callable

from . import config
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


class Translator:
    def __init__(self, *, lazy_init: bool = False) -> None:
        os.environ.setdefault("OMP_NUM_THREADS", str(config.MT_THREADS))
        self.backend = config.MT_BACKEND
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

    def translate(self, text: str, src_lang: str | None = None) -> TranslateResult:
        text = (text or "").strip()
        if not text:
            return TranslateResult("zh", "en", "", 0.0)
        if not self._ready.is_set():
            self.wait_ready(timeout=60.0)
        elif self._init_error is not None:
            raise self._init_error

        src = src_lang or detect_lang(text)
        tgt = "en" if src == "zh" else "zh"
        t0 = time.perf_counter()
        hit = lookup_tm(text, src)
        if hit is not None:
            ms = (time.perf_counter() - t0) * 1000
            return TranslateResult(src, tgt, hit, ms, from_tm=True, mt_raw=hit)
        if self.backend == "ct2":
            raw = self._translate_ct2(text, src)
        else:
            raw = self._translate_transformers(text, src)
        translated = raw
        if src == "zh" and tgt == "en":
            translated = postedit_zh_en(text, raw)
        elif src == "en" and tgt == "zh":
            translated = postedit_en_zh(text, raw)
        ms = (time.perf_counter() - t0) * 1000
        return TranslateResult(
            src, tgt, translated, ms, from_tm=False, mt_raw=raw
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

    def _ct2_decode_kwargs(self, text: str) -> dict:
        """按 config 选择 CT2 beam / 防重复参数。"""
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

    def _translate_ct2(self, text: str, src: str) -> str:
        tok = self._tok_zh_en if src == "zh" else self._tok_en_zh
        mt = self._mt_zh_en if src == "zh" else self._mt_en_zh
        ids = tok.encode(text, truncation=True, max_length=256)
        tokens = tok.convert_ids_to_tokens(ids)
        kw = self._ct2_decode_kwargs(text)
        try:
            results = mt.translate_batch(
                [tokens],
                beam_size=kw["beam_size"],
                no_repeat_ngram_size=kw["no_repeat_ngram_size"],
                repetition_penalty=kw["repetition_penalty"],
                max_decoding_length=128,
            )
        except TypeError as exc:
            print(f"[MT decode fallback] {exc}")
            results = mt.translate_batch(
                [tokens],
                beam_size=1,
                max_decoding_length=128,
            )
        out_tokens = results[0].hypotheses[0]
        return tok.decode(
            tok.convert_tokens_to_ids(out_tokens), skip_special_tokens=True
        ).strip()
