from __future__ import annotations

import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from . import config

# 热路径后端仅此两种；FunASR 路径已从运行时移除。
_SUPPORTED = frozenset({"sherpa_paraformer_online", "sherpa_sensevoice"})


@dataclass
class AsrResult:
    text: str
    ms: float
    audio_samples: int = 0


@dataclass
class AsrIncState:
    """单句的增量/流式 ASR 状态。"""

    decoded_samples: int = 0
    text: str = ""
    calls: int = 0
    total_model_ms: float = 0.0
    stream: Any = None
    finished: bool = False
    online_recognizer: Any = None
    is_zipformer_en: bool = False


def _norm_online_text(text: str, is_zipformer_en: bool) -> str:
    s = (text or "").strip()
    if not is_zipformer_en or not s:
        return s
    # Zipformer-EN 默认输出全大写 BPE 文本，规范为小写以便语义端点与字幕阅读
    return re.sub(r"\s+", " ", s).strip().lower()


def prefer_final_asr(partial: str, final: str) -> str:
    """一方为另一方前缀时取较长文本（防末字丢失）。"""
    p = (partial or "").strip()
    f = (final or "").strip()
    if not p:
        return f
    if not f:
        return p
    if f.startswith(p) or p.startswith(f):
        return f if len(f) >= len(p) else p
    return f


def _strip_asr_tail_punct(text: str) -> str:
    return (text or "").strip().rstrip("。！？.!?,，、；; ")


_WEEKDAY_COMPLETE_RE = re.compile(r"(?:星期|礼拜|周)[一二三四五六日天]$")


def _weekday_complete(text: str) -> bool:
    """流式已落到完整「星期X」时，勿被 SenseVoice 口语幻觉（星期啊）盖掉。"""
    return bool(_WEEKDAY_COMPLETE_RE.search(_strip_asr_tail_punct(text)))


def prefer_2pass_asr(
    stream_text: str,
    offline_text: str,
    *,
    mode: str | None = None,
) -> str:
    """合并流式 Paraformer 定稿与 SenseVoice 离线重打分。

    mode: legacy | offline | offline_conflict（见 config.ASR_2PASS_MERGE_MODE）。
    """
    s = _strip_asr_tail_punct(stream_text)
    o = _strip_asr_tail_punct(offline_text)
    if not o:
        return s
    if not s:
        return o

    # 星期保护：online 完整「星期X」且 offline 不完整 → 信 online（防「星期三」→「星期啊」）。
    if _weekday_complete(s) and not _weekday_complete(o):
        return s

    merge_mode = (mode or getattr(config, "ASR_2PASS_MERGE_MODE", "legacy") or "legacy")
    merge_mode = str(merge_mode).strip().lower()
    if merge_mode == "offline":
        return o
    if merge_mode == "online":
        return s

    # 公共前缀/包含关系 — 与 legacy 相同。
    if o.startswith(s) or s.startswith(o):
        return o if len(o) >= len(s) else s
    if s in o:
        return o
    if o in s and len(s) - len(o) <= 2:
        return s
    common = 0
    for a, b in zip(s, o):
        if a != b:
            break
        common += 1
    if common >= max(2, (len(s) + 1) // 2):
        # 公共词干后分叉：legacy 取较长；offline_conflict
        # 始终信 SenseVoice（ledger oneshot：offline WER < merged）。
        if merge_mode == "offline_conflict":
            return o
        return o if len(o) >= len(s) else s
    # 流式短 + 离线明显更长 → 信 offline（麦侧截断）
    if len(o) >= len(s) + 2:
        return o
    if merge_mode == "offline_conflict":
        return o
    return s


def merge_overlap_text(prev: str, tail: str) -> str:
    """将上一假设与 SenseVoice 重叠窗 ASR 文本合并。"""
    prev = (prev or "").strip()
    tail = (tail or "").strip()
    if not prev:
        return tail
    if not tail:
        return prev
    stripped = re.sub(r"^(?:[A-Za-z]{1,12}[。.!?\,]?\s*)+", "", prev).strip()
    if stripped != prev and re.search(r"[\u4e00-\u9fff]", tail):
        if not stripped:
            return tail
        prev = stripped
    elif re.match(r"^[A-Za-z]{2,8}[。.!?]*$", prev) and re.search(
        r"[\u4e00-\u9fff]", tail
    ):
        return tail
    if tail.startswith(prev):
        return tail
    if prev.startswith(tail) and len(tail) < len(prev):
        return prev

    max_k = min(len(prev), len(tail), 24)
    best = 0
    for k in range(max_k, 0, -1):
        if prev.endswith(tail[:k]):
            best = k
            break
        a = prev.rstrip("。！？.!?,， ")
        b = tail[:k].rstrip("。！？.!?,， ")
        if a.endswith(b) or prev[-k:] == tail[:k]:
            best = k
            break
    if best > 0:
        return prev + tail[best:]

    needle_max = min(len(prev), len(tail), 12)
    for k in range(needle_max, 2, -1):
        piece = prev[-k:]
        idx = tail.find(piece)
        if idx >= 0:
            return prev[:-k] + tail[idx:]
        piece2 = prev[-k:].rstrip("。！？.!?,， ")
        if piece2 and piece2 in tail:
            idx = tail.find(piece2)
            return prev[: len(prev) - k] + tail[idx:]

    return prev + tail


class StreamingAsr:
    """ASR：sherpa Online Paraformer（默认）或 sherpa SenseVoice（回退）。"""

    def __init__(self, *, lazy_2pass: bool = False) -> None:
        os.environ.setdefault("OMP_NUM_THREADS", str(min(int(config.ASR_THREADS), 4)))
        self.backend = config.ASR_BACKEND
        if self.backend not in _SUPPORTED:
            raise ValueError(
                f"不支持 ASR_BACKEND={self.backend!r}；"
                f"可选: {', '.join(sorted(_SUPPORTED))}"
            )
        self.is_true_streaming = self.backend == "sherpa_paraformer_online"
        self.online = None
        self.online_en = None
        self.recognizer = None  # SenseVoice 离线（主路径或 2pass，auto 回退）
        self._recognizers_by_lang: dict[str, Any] = {}
        self._lang_rec_lock = threading.Lock()
        self._real_sensevoice_loaded = False
        self._2pass = False
        self._2pass_lock = threading.Lock()
        self._2pass_ready = threading.Event()
        self._2pass_error: Exception | None = None
        self._2pass_loader: threading.Thread | None = None
        # 2pass 并行路径复用；双工两路共享池，4 workers 防止互饿
        self._2pass_pool: ThreadPoolExecutor | None = None
        if bool(getattr(config, "ASR_2PASS_PARALLEL", True)):
            self._2pass_pool = ThreadPoolExecutor(
                max_workers=4, thread_name_prefix="asr2pass"
            )
        if self.is_true_streaming:
            self._init_sherpa_paraformer_online()
            if bool(getattr(config, "ASR_EN_DEDICATED_ONLINE", True)):
                self._init_sherpa_zipformer_en_online()
            if bool(getattr(config, "ASR_FINAL_2PASS", False)):
                if lazy_2pass:
                    self._2pass_ready.clear()
                else:
                    self._init_sherpa_sensevoice()
                    self._2pass = self.recognizer is not None
                    self._2pass_ready.set()
            else:
                self._2pass_ready.set()
        else:
            self._init_sherpa_sensevoice()
            self._2pass_ready.set()

    def start_2pass_load(
        self,
        on_status: Callable[[str, float | None, str], None] | None = None,
        *,
        preload_langs: tuple[str, ...] = (),
    ) -> None:
        """后台异步加载 2pass 离线模型（含专语种 SenseVoice(zh) / Parakeet-TDT-0.6B-v2 预热，消除首句 2-5s 冷卡顿）。"""
        if not self.is_true_streaming or not bool(getattr(config, "ASR_FINAL_2PASS", False)):
            if on_status:
                on_status("skipped", None, "2pass disabled")
            return
        with self._2pass_lock:
            if self.recognizer is not None:
                self._2pass = True
                self._2pass_ready.set()
                if on_status:
                    on_status("ready", 0.0, "already loaded")
                return
            if self._2pass_loader is not None and self._2pass_loader.is_alive():
                return

            langs_to_warm = tuple(l for l in preload_langs if l in ("zh", "en"))

            def _load() -> None:
                t0 = time.perf_counter()
                if on_status:
                    on_status("loading", None, "loading 2pass asr")
                try:
                    self._init_sherpa_sensevoice()
                    self._2pass = self.recognizer is not None
                    if self._2pass and langs_to_warm:
                        for lg in langs_to_warm:
                            try:
                                self._get_offline_recognizer(lg)
                            except Exception as sub_exc:  # noqa: BLE001
                                print(f"[load] 2pass ({lg}) 后台预热跳过: {sub_exc}", flush=True)
                    self._2pass_error = None
                    ms = (time.perf_counter() - t0) * 1000.0
                    if on_status:
                        on_status("ready" if self._2pass else "skipped", ms, "")
                except Exception as exc:  # noqa: BLE001
                    self._2pass_error = exc
                    self._2pass = False
                    print(f"[load] sensevoice 2pass 后台加载失败: {exc}", flush=True)
                    if on_status:
                        on_status("error", (time.perf_counter() - t0) * 1000.0, str(exc))
                finally:
                    self._2pass_ready.set()

            self._2pass_loader = threading.Thread(
                target=_load, name="asr-2pass-loader", daemon=True
            )
            self._2pass_loader.start()

    def wait_2pass_ready(self, timeout: float = 30.0) -> bool:
        """等待后台 SenseVoice 2pass 就绪；未启用或已就绪立即返回 True。"""
        return self._2pass_ready.wait(timeout=timeout)

    def close(self) -> None:
        """释放 2pass 线程池且不阻塞（wait=False）。

        wait=False 避免 close/atexit 卡在僵死解码；进行中的任务
        仍可能短暂拖住进程（池线程非 daemon）。
        """
        pool = self._2pass_pool
        self._2pass_pool = None
        if pool is not None:
            pool.shutdown(wait=False)

    def _init_sherpa_sensevoice(self) -> None:
        import sherpa_onnx

        if not config.SHERPA_SENSEVOICE_MODEL.exists():
            raise FileNotFoundError(
                f"缺少 {config.SHERPA_SENSEVOICE_MODEL}，请运行 scripts/download_sherpa_sensevoice.py"
            )
        t0 = time.perf_counter()
        self.recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(config.SHERPA_SENSEVOICE_MODEL),
            tokens=str(config.SHERPA_SENSEVOICE_TOKENS),
            num_threads=int(
                getattr(config, "ASR_THREADS_OFFLINE", config.ASR_THREADS)
            ),
            use_itn=True,
            debug=False,
            language="auto",
        )
        self._real_sensevoice_loaded = True
        print(
            f"[load] sensevoice 2pass 就绪 {(time.perf_counter() - t0):.1f}s",
            flush=True,
        )

    def _try_load_parakeet_en_offline(self) -> Any | None:
        if not bool(getattr(config, "ASR_EN_PARAKEET_2PASS", True)):
            return None
        enc = getattr(config, "SHERPA_PARAKEET_EN_ENCODER", None)
        dec = getattr(config, "SHERPA_PARAKEET_EN_DECODER", None)
        joi = getattr(config, "SHERPA_PARAKEET_EN_JOINER", None)
        tok = getattr(config, "SHERPA_PARAKEET_EN_TOKENS", None)
        if not (
            enc is not None
            and dec is not None
            and joi is not None
            and tok is not None
            and enc.exists()
            and dec.exists()
            and joi.exists()
            and tok.exists()
        ):
            return None
        try:
            import sherpa_onnx

            t0 = time.perf_counter()
            rec = sherpa_onnx.OfflineRecognizer.from_transducer(
                encoder=str(enc),
                decoder=str(dec),
                joiner=str(joi),
                tokens=str(tok),
                model_type="nemo_transducer",
                decoding_method="greedy_search",
                num_threads=int(
                    getattr(config, "ASR_THREADS_OFFLINE", config.ASR_THREADS)
                ),
                provider="cpu",
                debug=False,
            )
            print(
                f"[load] parakeet-tdt-0.6b-v2 英文 2pass 就绪 {(time.perf_counter() - t0):.1f}s",
                flush=True,
            )
            return rec
        except Exception as exc:  # noqa: BLE001
            print(f"[load] parakeet-tdt-en 加载失败，回退 SenseVoice(en): {exc}", flush=True)
            return None

    def _try_load_firered2_zh_offline(self) -> Any | None:
        if str(getattr(config, "ASR_ZH_2PASS_BACKEND", "sensevoice") or "sensevoice").lower() != "firered2":
            return None
        mdl = getattr(config, "SHERPA_FIRERED2_MODEL", None)
        tok = getattr(config, "SHERPA_FIRERED2_TOKENS", None)
        if not (mdl is not None and tok is not None and mdl.exists() and tok.exists()):
            return None
        try:
            import sherpa_onnx

            t0 = time.perf_counter()
            rec = sherpa_onnx.OfflineRecognizer.from_fire_red_asr_ctc(
                model=str(mdl),
                tokens=str(tok),
                num_threads=int(
                    getattr(config, "ASR_THREADS_OFFLINE", config.ASR_THREADS)
                ),
                provider="cpu",
                debug=False,
            )
            print(
                f"[load] firered-asr2-ctc 中文/方言 2pass 就绪 {(time.perf_counter() - t0):.1f}s",
                flush=True,
            )
            return rec
        except Exception as exc:  # noqa: BLE001
            print(f"[load] firered-asr2-ctc 加载失败，回退 SenseVoice(zh): {exc}", flush=True)
            return None

    def _get_offline_recognizer(self, lang: str | None) -> Any:
        """双轨专语种 2-Pass：英文优先 NVIDIA Parakeet-TDT-0.6B-v2，中文默认 SenseVoice(zh)（可选 FireRedASR2-CTC 方言版）。"""
        if (
            lang in ("zh", "en")
            and bool(getattr(config, "ASR_EXPLICIT_LANG_2PASS", True))
            and getattr(self, "_real_sensevoice_loaded", False)
            and config.SHERPA_SENSEVOICE_MODEL.exists()
        ):
            rec_map = getattr(self, "_recognizers_by_lang", None)
            if rec_map is None:
                rec_map = {}
                self._recognizers_by_lang = rec_map
            cached = rec_map.get(lang)
            if cached is not None:
                return cached
            lock = getattr(self, "_lang_rec_lock", None) or threading.Lock()
            with lock:
                cached = rec_map.get(lang)
                if cached is not None:
                    return cached
                if lang == "en":
                    pk = self._try_load_parakeet_en_offline()
                    if pk is not None:
                        rec_map[lang] = pk
                        return pk
                if lang == "zh":
                    fr = self._try_load_firered2_zh_offline()
                    if fr is not None:
                        rec_map[lang] = fr
                        return fr
                import sherpa_onnx

                t0 = time.perf_counter()
                rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                    model=str(config.SHERPA_SENSEVOICE_MODEL),
                    tokens=str(config.SHERPA_SENSEVOICE_TOKENS),
                    num_threads=int(
                        getattr(config, "ASR_THREADS_OFFLINE", config.ASR_THREADS)
                    ),
                    use_itn=True,
                    debug=False,
                    language=lang,
                )
                rec_map[lang] = rec
                print(
                    f"[load] sensevoice 2pass ({lang}) 就绪 {(time.perf_counter() - t0):.1f}s",
                    flush=True,
                )
                return rec
        return self.recognizer

    def _init_sherpa_zipformer_en_online(self) -> None:
        enc = getattr(config, "SHERPA_ZIPFORMER_EN_ENCODER", None)
        dec = getattr(config, "SHERPA_ZIPFORMER_EN_DECODER", None)
        joi = getattr(config, "SHERPA_ZIPFORMER_EN_JOINER", None)
        tok = getattr(config, "SHERPA_ZIPFORMER_EN_TOKENS", None)
        if not (
            enc is not None
            and dec is not None
            and joi is not None
            and tok is not None
            and enc.exists()
            and dec.exists()
            and joi.exists()
            and tok.exists()
        ):
            return
        try:
            import sherpa_onnx

            t0 = time.perf_counter()
            self.online_en = sherpa_onnx.OnlineRecognizer.from_transducer(
                tokens=str(tok),
                encoder=str(enc),
                decoder=str(dec),
                joiner=str(joi),
                num_threads=int(
                    getattr(config, "ASR_THREADS_ONLINE", config.ASR_THREADS)
                ),
                sample_rate=int(config.SAMPLE_RATE),
                enable_endpoint_detection=False,
                decoding_method="greedy_search",
                modeling_unit="bpe",
                provider="cpu",
                debug=False,
            )
            print(
                f"[load] zipformer-en 英文流式识别就绪 {(time.perf_counter() - t0):.1f}s",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001
            self.online_en = None
            print(f"[load] zipformer-en 加载失败，回退 Paraformer: {exc}", flush=True)

    def _select_online(self, lang: str | None) -> tuple[Any, bool]:
        if lang == "en" and getattr(self, "online_en", None) is not None:
            return self.online_en, True
        return self.online, False

    def _init_sherpa_paraformer_online(self) -> None:
        import sherpa_onnx

        enc = config.SHERPA_PF_ONLINE_ENCODER
        dec = config.SHERPA_PF_ONLINE_DECODER
        tok = config.SHERPA_PF_ONLINE_TOKENS
        if not (enc.exists() and dec.exists() and tok.exists()):
            raise FileNotFoundError(
                f"缺少流式 Paraformer，请运行 scripts/download_sherpa_paraformer_online.py\n"
                f"  need {enc.name}, {dec.name}, {tok.name}"
            )
        t0 = time.perf_counter()
        self.online = sherpa_onnx.OnlineRecognizer.from_paraformer(
            tokens=str(tok),
            encoder=str(enc),
            decoder=str(dec),
            num_threads=int(
                getattr(config, "ASR_THREADS_ONLINE", config.ASR_THREADS)
            ),
            sample_rate=int(config.SAMPLE_RATE),
            enable_endpoint_detection=False,
            provider="cpu",
            debug=False,
        )
        print(
            f"[load] paraformer 在线识别就绪 {(time.perf_counter() - t0):.1f}s",
            flush=True,
        )

    def transcribe(self, audio: np.ndarray) -> AsrResult:
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        if audio.size == 0:
            return AsrResult("", 0.0, 0)
        if self.is_true_streaming:
            return self._transcribe_paraformer_online_oneshot(audio)
        return self._transcribe_sherpa_offline(audio)

    def feed_stream(
        self, new_audio: np.ndarray, state: AsrIncState, *, lang: str | None = None
    ) -> AsrResult:
        """仅真流式：喂新到样本（不整段缓冲拷贝）。"""
        if not self.is_true_streaming:
            raise RuntimeError("feed_stream 仅用于 sherpa_paraformer_online")
        new_audio = np.asarray(new_audio, dtype=np.float32).reshape(-1)
        if state.finished:
            return AsrResult(state.text, 0.0, 0)
        if state.stream is None:
            rec, is_en_zf = self._select_online(lang)
            state.online_recognizer = rec
            state.is_zipformer_en = is_en_zf
            state.stream = rec.create_stream()
            state.decoded_samples = 0
        rec = getattr(state, "online_recognizer", None) or self.online
        is_en_zf = bool(getattr(state, "is_zipformer_en", False))
        if new_audio.size == 0:
            return AsrResult(state.text, 0.0, 0)

        t0 = time.perf_counter()
        state.stream.accept_waveform(config.SAMPLE_RATE, new_audio)
        while rec.is_ready(state.stream):
            rec.decode_stream(state.stream)
        text = _norm_online_text(rec.get_result(state.stream) or "", is_en_zf)
        ms = (time.perf_counter() - t0) * 1000
        fed = int(new_audio.size)
        state.decoded_samples += fed
        state.text = text
        state.calls += 1
        state.total_model_ms += ms
        return AsrResult(text, ms, fed)

    def transcribe_incremental(
        self, full_audio: np.ndarray, state: AsrIncState, *, lang: str | None = None
    ) -> AsrResult:
        """
        离线 SenseVoice：重叠窗增量。
        真流式优先 feed_stream()；若传入整段音频仍可工作。
        """
        full_audio = np.asarray(full_audio, dtype=np.float32).reshape(-1)
        if full_audio.size == 0:
            return AsrResult(state.text, 0.0, 0)

        if self.is_true_streaming:
            new = full_audio[state.decoded_samples :]
            return self.feed_stream(new, state, lang=lang)

        if not config.ASR_INCREMENTAL or state.decoded_samples <= 0:
            res = self.transcribe(full_audio)
            state.decoded_samples = full_audio.size
            state.text = res.text
            state.calls += 1
            state.total_model_ms += res.ms
            return AsrResult(state.text, res.ms, full_audio.size)

        overlap = int(config.ASR_OVERLAP_SEC * config.SAMPLE_RATE)
        start = max(0, state.decoded_samples - overlap)
        if full_audio.size - state.decoded_samples < int(0.15 * config.SAMPLE_RATE):
            return AsrResult(state.text, 0.0, 0)

        clip = full_audio[start:]
        res = self.transcribe(clip)
        merged = merge_overlap_text(state.text, res.text)
        state.text = merged
        state.decoded_samples = full_audio.size
        state.calls += 1
        state.total_model_ms += res.ms
        return AsrResult(merged, res.ms, clip.size)

    def _run_2pass_pair(
        self,
        online_fn: Callable[[], AsrResult],
        offline_fn: Callable[[], AsrResult],
    ) -> tuple[AsrResult, AsrResult]:
        """跑 online + offline 解码；ASR_2PASS_PARALLEL 时并行否则串行。"""
        pool = self._2pass_pool
        if pool is None or not bool(getattr(config, "ASR_2PASS_PARALLEL", True)):
            return online_fn(), offline_fn()
        fut_on = pool.submit(online_fn)
        fut_off = pool.submit(offline_fn)
        try:
            online = fut_on.result()
        except Exception as exc:  # noqa: BLE001
            print(f"[ASR 2pass parallel online error] {exc}")
            online = online_fn()
        try:
            offline = fut_off.result()
        except Exception as exc:  # noqa: BLE001
            print(f"[ASR 2pass parallel offline error] {exc}")
            offline = offline_fn()
        return online, offline

    def transcribe_with_2pass_parts(
        self, audio: np.ndarray, *, lang: str | None = None
    ) -> tuple[AsrResult, AsrResult | None, AsrResult]:
        """oneshot 2pass；(online, offline|None, merged)。合并规则同 transcribe_with_2pass。"""
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        if audio.size == 0:
            empty = AsrResult("", 0.0, 0)
            return empty, None, empty
        if self.is_true_streaming:
            if not self._2pass or self.recognizer is None:
                one = self._transcribe_paraformer_online_oneshot(audio, lang=lang)
                return one, None, one
            online, offline = self._run_2pass_pair(
                lambda: self._transcribe_paraformer_online_oneshot(audio, lang=lang),
                lambda: self._transcribe_sherpa_offline(audio, lang=lang),
            )
            merged_t = prefer_2pass_asr(online.text, offline.text)
            ms = float(online.ms) + float(offline.ms)
            return online, offline, AsrResult(merged_t, ms, int(audio.size))
        one = self.transcribe(audio)
        return one, None, one

    def transcribe_with_2pass(
        self, audio: np.ndarray, *, lang: str | None = None
    ) -> AsrResult:
        """投机定稿用的独立 oneshot（+ SenseVoice）；不占用 live state。"""
        _on, _off, merged = self.transcribe_with_2pass_parts(audio, lang=lang)
        return merged

    def transcribe_offline_only(
        self, audio: np.ndarray, *, lang: str | None = None
    ) -> AsrResult:
        """仅 SenseVoice/离线路径 — 用于 re-arm 投机（无 Paraformer oneshot）。"""
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        if audio.size == 0:
            return AsrResult("", 0.0, 0)
        if self.recognizer is None:
            if not self._2pass_ready.is_set():
                self.wait_2pass_ready(timeout=2.0)
            if self.recognizer is None:
                return AsrResult("", 0.0, int(audio.size))
        return self._transcribe_sherpa_offline(audio, lang=lang)

    def finalize_online_only(
        self, full_audio: np.ndarray, state: AsrIncState, *, lang: str | None = None
    ) -> AsrResult:
        """仅刷 live 流式状态（无 offline）。配合 offline-hint re-arm。"""
        full_audio = np.asarray(full_audio, dtype=np.float32).reshape(-1)
        if not self.is_true_streaming:
            return self.transcribe(full_audio)
        return self._finalize_paraformer_online(full_audio, state, lang=lang)

    def merge_online_with_offline_hint(
        self,
        online: AsrResult,
        offline_text: str,
        offline_ms: float,
    ) -> AsrResult:
        """与 finalize_stream 相同的 prefer_2pass 合并；ms = online + offline hint。"""
        stream_t = (online.text or "").strip()
        off_t = (offline_text or "").strip()
        merged = prefer_2pass_asr(stream_t, off_t)
        ms = float(online.ms) + float(offline_ms)
        if merged != stream_t:
            print(
                f"[ASR 2pass offline {float(offline_ms):.0f}ms] "
                f"{stream_t!r} → {merged!r}"
            )
        return AsrResult(merged, ms, int(online.audio_samples))

    def finalize_stream_pair(
        self, full_audio: np.ndarray, state: AsrIncState, *, lang: str | None = None
    ) -> tuple[AsrResult, AsrResult | None, AsrResult]:
        """与 finalize_stream 相同合并；额外返回 (online, offline|None, merged)。

        只供观测（eval 双假设）；不改变 prefer_2pass / 配置。
        """
        full_audio = np.asarray(full_audio, dtype=np.float32).reshape(-1)
        if not self.is_true_streaming:
            one = self.transcribe(full_audio)
            return one, None, one
        if not self._2pass or self.recognizer is None or full_audio.size == 0:
            online = self._finalize_paraformer_online(full_audio, state, lang=lang)
            return online, None, online
        online, offline = self._run_2pass_pair(
            lambda: self._finalize_paraformer_online(full_audio, state, lang=lang),
            lambda: self._transcribe_sherpa_offline(full_audio, lang=lang),
        )
        stream_t = (online.text or "").strip()
        off_t = (offline.text or "").strip()
        merged_t = prefer_2pass_asr(stream_t, off_t)
        ms = float(online.ms) + float(offline.ms)
        merged = AsrResult(merged_t, ms, int(full_audio.size))
        return online, offline, merged

    def finalize_stream(
        self, full_audio: np.ndarray, state: AsrIncState, *, lang: str | None = None
    ) -> AsrResult:
        online, offline, merged = self.finalize_stream_pair(full_audio, state, lang=lang)
        stream_t = (online.text or "").strip()
        merged_t = (merged.text or "").strip()
        if offline is not None and merged_t != stream_t:
            print(
                f"[ASR 2pass offline {offline.ms:.0f}ms] "
                f"{stream_t!r} → {merged_t!r}"
            )
        return merged

    @staticmethod
    def _mark_paraformer_final(stream) -> bool:
        """刷 CIF / 短末块（sherpa OnlineStream 选项）。"""
        setter = getattr(stream, "set_option", None)
        if setter is None:
            return False
        try:
            setter("is_final", "1")
            return True
        except Exception:
            return False

    def _finalize_paraformer_online(
        self, full_audio: np.ndarray, state: AsrIncState, *, lang: str | None = None
    ) -> AsrResult:
        if state.stream is None:
            return self._transcribe_paraformer_online_oneshot(full_audio, lang=lang)

        rec = getattr(state, "online_recognizer", None) or self.online
        is_en_zf = bool(getattr(state, "is_zipformer_en", False))
        t0 = time.perf_counter()
        fed = 0
        if full_audio.size > state.decoded_samples:
            tail = full_audio[state.decoded_samples :]
            fed = int(tail.size)
            state.stream.accept_waveform(config.SAMPLE_RATE, tail)
            state.decoded_samples = full_audio.size
        # pad/input_finished 前设 is_final（仅 Paraformer 需要）
        if not is_en_zf:
            self._mark_paraformer_final(state.stream)
        pad_sec = float(getattr(config, "ONLINE_TAIL_PAD_SEC", 1.0))
        pad_n = int(pad_sec * config.SAMPLE_RATE)
        if pad_n > 0:
            pad = np.zeros(pad_n, dtype=np.float32)
            state.stream.accept_waveform(config.SAMPLE_RATE, pad)
            fed += pad_n
        state.stream.input_finished()
        while rec.is_ready(state.stream):
            rec.decode_stream(state.stream)
        text = _norm_online_text(rec.get_result(state.stream) or "", is_en_zf)
        ms = (time.perf_counter() - t0) * 1000
        state.text = text
        state.finished = True
        state.calls += 1
        state.total_model_ms += ms
        return AsrResult(text, ms, fed)

    def _transcribe_paraformer_online_oneshot(
        self, audio: np.ndarray, *, lang: str | None = None
    ) -> AsrResult:
        rec, is_en_zf = self._select_online(lang)
        t0 = time.perf_counter()
        stream = rec.create_stream()
        stream.accept_waveform(config.SAMPLE_RATE, audio)
        if not is_en_zf:
            self._mark_paraformer_final(stream)
        pad_sec = float(getattr(config, "ONLINE_TAIL_PAD_SEC", 1.0))
        pad_n = int(max(0.0, pad_sec) * config.SAMPLE_RATE)
        if pad_n > 0:
            stream.accept_waveform(
                config.SAMPLE_RATE, np.zeros(pad_n, dtype=np.float32)
            )
        stream.input_finished()
        while rec.is_ready(stream):
            rec.decode_stream(stream)
        text = _norm_online_text(rec.get_result(stream) or "", is_en_zf)
        ms = (time.perf_counter() - t0) * 1000
        return AsrResult(text, ms, audio.size)

    def _transcribe_sherpa_offline(
        self, audio: np.ndarray, *, lang: str | None = None
    ) -> AsrResult:
        rec = self._get_offline_recognizer(lang)
        t0 = time.perf_counter()
        stream = rec.create_stream()
        stream.accept_waveform(config.SAMPLE_RATE, audio)
        rec.decode_stream(stream)
        text = (stream.result.text or "").strip()
        ms = (time.perf_counter() - t0) * 1000
        return AsrResult(text, ms, audio.size)
