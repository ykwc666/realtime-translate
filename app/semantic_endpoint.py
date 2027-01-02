"""语义完整性端点检测器（文本句法 + Pipecat Smart Turn v3.2 语音原生 ONNX 双模融合）。

默认由 config.ENDPOINT_SEMANTIC_ENABLED 控制开关（False 保持 V2 冻结口径）。
当 models/smart_turn.onnx 存在且 ENDPOINT_SMART_TURN_ONNX=True 时，对文本中性的停顿
直接用 Whisper-Tiny 编码器（8MB INT8 ONNX）从原始波形韵律/语调判断“说完没”。
"""
from __future__ import annotations

import collections
import functools
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import config
from .mt_policy import is_weekday_incomplete

_TERM_PUNCT_RE = re.compile(r"[。？！?!.]$")

_ZH_COMPLETE_SHORT = frozenset(
    {
        "好的",
        "好",
        "可以",
        "没问题",
        "谢谢",
        "谢谢你",
        "感谢",
        "明白",
        "明白了",
        "知道了",
        "收到",
        "对",
        "是的",
        "没错",
        "行",
        "嗯",
        "你好",
        "再见",
        "拜拜",
        "可以吗",
        "对吧",
        "好不好",
        "行吗",
    }
)
_EN_COMPLETE_SHORT_RE = re.compile(
    r"^(?:sounds good|got it|thank you|thanks|okay|ok|yes|yeah|no|nope|sure|"
    r"all right|alright|great|perfect|fine|bye|goodbye|hello|hi|how are you|"
    r"does that make sense|make sense|any questions)$",
    re.I,
)

# 中文未完尾词 / 悬空连词 / 介词 / 填充词
_ZH_INCOMPLETE_TAIL_RE = re.compile(
    r"(?:因为|但是|可是|不过|如果|要是|虽然|尽管|所以|因此|而且|并且|或者|还是|"
    r"就是|然后|那么|那|关于|对于|至于|按照|根据|通过|为了|由于|其实|我觉得|"
    r"我认为|也就是说|比如说|例如|比如|这个方案|那个问题|这个|那个|"
    r"大概|大约|差不多|可能|应该|需要|准备|打算|希望|想|要|"
    r"星期|礼拜|周|下午|上午|晚上|今天|明天|昨天|"
    r"[的得地把被在往向给跟和与同或])$"
)

# 英文悬空从属/并列连词、介词、冠词、代词、助动词
_EN_INCOMPLETE_WORDS = frozenset(
    {
        "because",
        "although",
        "though",
        "if",
        "unless",
        "when",
        "while",
        "since",
        "that",
        "which",
        "who",
        "whom",
        "whose",
        "and",
        "but",
        "or",
        "so",
        "yet",
        "nor",
        "to",
        "for",
        "with",
        "about",
        "of",
        "in",
        "on",
        "at",
        "by",
        "from",
        "into",
        "onto",
        "the",
        "a",
        "an",
        "my",
        "your",
        "his",
        "her",
        "our",
        "their",
        "this",
        "these",
        "those",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "have",
        "has",
        "had",
        "will",
        "would",
        "shall",
        "should",
        "can",
        "could",
        "may",
        "might",
        "must",
    }
)
_EN_INCOMPLETE_TAIL_PHRASES = (
    "we should",
    "i think",
    "i feel like",
    "you know",
    "for example",
    "such as",
    "in order",
    "kind of",
    "sort of",
    "want to",
    "going to",
    "need to",
    "have to",
)
_ZH_FINAL_PARTICLE_RE = re.compile(r"[吗呢吧啊啦嘛呀哦噢]$|了$")


# ---------------------------------------------------------------------------
# Pure-NumPy Whisper 80-bin Log-Mel extractor (matches transformers.WhisperFeatureExtractor)
# Zero transformers import overhead (~3ms on CPU for 8s window).
# ---------------------------------------------------------------------------
_WHISPER_SR = 16000
_WHISPER_N_FFT = 400
_WHISPER_HOP = 160
_WHISPER_N_MELS = 80
_WHISPER_CHUNK_SEC = 8
_WHISPER_MAX_SAMPLES = _WHISPER_SR * _WHISPER_CHUNK_SEC  # 128_000


def _hz_to_mel_slaney(freq: np.ndarray | float) -> np.ndarray:
    f = np.asarray(freq, dtype=np.float64)
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / (200.0 / 3.0)
    logstep = np.log(6.4) / 27.0
    linear = f / (200.0 / 3.0)
    log_part = min_log_mel + np.log(np.maximum(f, min_log_hz) / min_log_hz) / logstep
    return np.where(f >= min_log_hz, log_part, linear)


def _mel_to_hz_slaney(mels: np.ndarray) -> np.ndarray:
    m = np.asarray(mels, dtype=np.float64)
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / (200.0 / 3.0)
    logstep = np.log(6.4) / 27.0
    linear = (200.0 / 3.0) * m
    log_part = min_log_hz * np.exp(logstep * (m - min_log_mel))
    return np.where(m >= min_log_mel, log_part, linear)


@functools.lru_cache(maxsize=2)
def _whisper_mel_filters(
    sr: int = _WHISPER_SR, n_fft: int = _WHISPER_N_FFT, n_mels: int = _WHISPER_N_MELS
) -> np.ndarray:
    """Slaney-normalized mel filterbank identical to OpenAI Whisper / HF WhisperFeatureExtractor."""
    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sr / 2.0, n_freqs, dtype=np.float64)
    min_mel = float(_hz_to_mel_slaney(0.0))
    max_mel = float(_hz_to_mel_slaney(sr / 2.0))
    mel_pts = np.linspace(min_mel, max_mel, n_mels + 2, dtype=np.float64)
    f_pts = _mel_to_hz_slaney(mel_pts)
    f_diff = np.diff(f_pts)
    ramps = f_pts[None, :] - fft_freqs[:, None]  # (n_freqs, n_mels + 2)
    lower = -ramps[:, :-2] / f_diff[:-1]
    upper = ramps[:, 2:] / f_diff[1:]
    weights = np.maximum(0.0, np.minimum(lower, upper))  # (n_freqs, n_mels)
    enorm = 2.0 / (f_pts[2 : n_mels + 2] - f_pts[:n_mels])
    weights *= enorm[None, :]
    return weights.T.astype(np.float32)  # (n_mels, n_freqs)


@functools.lru_cache(maxsize=2)
def _whisper_hann_window(n_fft: int = _WHISPER_N_FFT) -> np.ndarray:
    # Periodic Hann window matching torch.hann_window(400, periodic=True)
    n = np.arange(n_fft, dtype=np.float64)
    return (0.5 - 0.5 * np.cos(2.0 * np.pi * n / n_fft)).astype(np.float32)


def extract_whisper_log_mel(
    audio: np.ndarray, *, max_seconds: int = _WHISPER_CHUNK_SEC
) -> np.ndarray:
    """提取与 Pipecat Smart Turn v3.2 对齐的 [1, 80, 800] log-mel 特征（左零填充）。"""
    wav = np.asarray(audio, dtype=np.float32).reshape(-1)
    max_len = int(max_seconds * _WHISPER_SR)
    if wav.size > max_len:
        wav = wav[-max_len:]
    elif wav.size < max_len:
        # Smart Turn 约定：最新语音靠右对齐，左侧补零
        wav = np.pad(wav, (max_len - wav.size, 0), mode="constant")

    # Reflect-pad by n_fft // 2 on both sides (matches torch.stft center=True)
    pad = _WHISPER_N_FFT // 2
    padded = np.pad(wav, (pad, pad), mode="reflect")
    # Frame into (n_frames, n_fft) using stride_tricks (drop last frame to match Whisper 800 frames)
    n_frames = 1 + (padded.size - _WHISPER_N_FFT) // _WHISPER_HOP
    n_frames = min(n_frames, max_len // _WHISPER_HOP)
    stride = padded.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        padded,
        shape=(n_frames, _WHISPER_N_FFT),
        strides=(stride * _WHISPER_HOP, stride),
    )
    windowed = frames * _whisper_hann_window(_WHISPER_N_FFT)[None, :]
    spec = np.fft.rfft(windowed, n=_WHISPER_N_FFT, axis=1)
    magnitudes = (spec.real * spec.real + spec.imag * spec.imag).T  # (201, n_frames)
    mel_spec = _whisper_mel_filters() @ magnitudes  # (80, n_frames)
    log_spec = np.log10(np.maximum(mel_spec, 1e-10))
    log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
    log_spec = (log_spec + 4.0) / 4.0
    return log_spec[None, :, :].astype(np.float32)


_SHARED_SMART_TURN_LOCK = threading.Lock()
_SHARED_SMART_TURN_RUNNERS: dict[str, "SmartTurnOnnxRunner"] = {}


def get_shared_smart_turn_runner(model_path: Path | None = None) -> "SmartTurnOnnxRunner":
    """进程级共享 Smart Turn v3.2 单例（避免双工模式重复加载两份 ONNX Session）。"""
    p = Path(model_path) if model_path is not None else (config.MODELS_DIR / "smart_turn.onnx")
    key = str(p.resolve() if p.exists() else p)
    with _SHARED_SMART_TURN_LOCK:
        runner = _SHARED_SMART_TURN_RUNNERS.get(key)
        if runner is None:
            runner = SmartTurnOnnxRunner(p)
            _SHARED_SMART_TURN_RUNNERS[key] = runner
        return runner


def prewarm_smart_turn() -> bool:
    """后台渐进启动时预热 Smart Turn v3.2 ONNX，避免首次停顿在音频线程冷加载。"""
    if not bool(getattr(config, "ENDPOINT_SMART_TURN_ONNX", True)):
        return False
    p = config.MODELS_DIR / "smart_turn.onnx"
    if not p.is_file():
        return False
    runner = get_shared_smart_turn_runner(p)
    return runner._ensure_session() is not None


class SmartTurnOnnxRunner:
    """线程安全的 Pipecat Smart Turn v3.2 CPU ONNX 推理封装（带按停顿去重缓存）。"""

    def __init__(self, model_path: Path, *, num_threads: int | None = None) -> None:
        self.model_path = Path(model_path)
        self.num_threads = int(
            num_threads
            if num_threads is not None
            else getattr(config, "ENDPOINT_SMART_TURN_THREADS", 1)
        )
        self._lock = threading.Lock()
        self._session: Any = None
        self._input_name: str = "input_features"
        self._load_failed = False
        # 小型 4 槽 LRU 缓存，避免双工 mic + loopback 互相驱逐单槽缓存
        self._cache: collections.OrderedDict[tuple[Any, ...], float] = collections.OrderedDict()
        self._cache_maxsize: int = 4
        self.infer_count: int = 0
        self.last_ms: float = 0.0

    def _ensure_session(self) -> Any | None:
        if self._session is not None:
            return self._session
        if self._load_failed or not self.model_path.is_file():
            return None
        try:
            import onnxruntime as ort

            so = ort.SessionOptions()
            so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            so.inter_op_num_threads = 1
            so.intra_op_num_threads = max(1, self.num_threads)
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            sess = ort.InferenceSession(
                str(self.model_path), sess_options=so, providers=["CPUExecutionProvider"]
            )
            self._input_name = sess.get_inputs()[0].name
            self._session = sess
            print(
                f"[smart-turn] ONNX 就绪 ({self.model_path.name}, threads={self.num_threads})",
                flush=True,
            )
            return self._session
        except Exception as exc:  # noqa: BLE001
            self._load_failed = True
            print(f"[smart-turn] 加载失败，回退纯文本规则: {exc}")
            return None

    def predict(
        self, audio: np.ndarray, *, cache_token: tuple[Any, ...] | None = None
    ) -> float | None:
        wav = np.asarray(audio, dtype=np.float32).reshape(-1)
        if wav.size < int(0.35 * _WHISPER_SR):
            return None
        if cache_token is not None:
            key: tuple[Any, ...] = ("tok", *cache_token)
        else:
            # 无显式停顿 token 时，按 20ms 帧 RMS >= 0.015（高于底噪峰值）定位有效语音末尾，
            # 防止背景底噪毛刺随每 100ms 静音块后移导致缓存 0% 命中
            frame_len = 320  # 20ms @ 16kHz
            n_frames = wav.size // frame_len
            if n_frames > 0:
                frames = wav[: n_frames * frame_len].reshape(n_frames, frame_len)
                frm_rms = np.sqrt(np.mean(np.square(frames), axis=1, dtype=np.float64))
                nz = np.flatnonzero(frm_rms >= 0.015)
                speech_end = (int(nz[-1]) + 1) * frame_len if nz.size else wav.size
            else:
                abs_w = np.abs(wav)
                nz = np.flatnonzero(abs_w >= 0.015)
                speech_end = int(nz[-1]) + 1 if nz.size else wav.size
            peak_bucket = (
                int(round(float(np.abs(wav[:speech_end]).max()) * 200))
                if speech_end > 0
                else 0
            )
            key = ("sp", speech_end // 1600, peak_bucket)
            # 仅保留语音结尾 + 0.25s 尾静音送入模型，避免拉长静音反复偏移 8s 窗口
            trim_end = min(wav.size, speech_end + int(0.25 * _WHISPER_SR))
            if trim_end >= int(0.35 * _WHISPER_SR):
                wav = wav[:trim_end]
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                return cached
            sess = self._ensure_session()
            if sess is None:
                return None
            t0 = time.perf_counter()
            feats = extract_whisper_log_mel(wav)
            out = sess.run(None, {self._input_name: feats})
            raw = float(np.asarray(out[0]).reshape(-1)[0])
            # Smart Turn v3.2 输出已在 [0, 1]（带 sigmoid），做安全钳位
            prob = max(0.0, min(1.0, raw))
            self.last_ms = (time.perf_counter() - t0) * 1000.0
            self.infer_count += 1
            self._cache[key] = prob
            self._cache.move_to_end(key)
            while len(self._cache) > self._cache_maxsize:
                self._cache.popitem(last=False)
            return prob


@dataclass(frozen=True)
class TurnAssessment:
    completeness: float  # 0.0 (clearly incomplete) .. 1.0 (clearly complete)
    state: str  # complete | incomplete | uncertain
    recommended_silence_sec: float
    reason: str
    audio_prob: float | None = None


class SemanticTurnDetector:
    """中英语义端点评估器（文本快速规则 + Pipecat Smart Turn v3.2 音频原生 ONNX 融合）。"""

    def __init__(
        self,
        *,
        fast_silence_sec: float | None = None,
        normal_silence_sec: float | None = None,
        hold_silence_sec: float | None = None,
        onnx_path: Path | None = None,
        use_onnx: bool | None = None,
    ) -> None:
        self._fast = float(
            fast_silence_sec
            if fast_silence_sec is not None
            else getattr(config, "ENDPOINT_FAST_SILENCE_SEC", 0.25)
        )
        self._normal = float(
            normal_silence_sec
            if normal_silence_sec is not None
            else getattr(config, "VAD_SILENCE_SEC", 0.45)
        )
        self._hold = float(
            hold_silence_sec
            if hold_silence_sec is not None
            else max(0.95, float(getattr(config, "ENDPOINT_COMPLETION_WINDOW_SEC", 0.95)))
        )
        self._onnx_path = Path(onnx_path) if onnx_path is not None else (config.MODELS_DIR / "smart_turn.onnx")
        self._use_onnx = (
            bool(use_onnx)
            if use_onnx is not None
            else bool(getattr(config, "ENDPOINT_SMART_TURN_ONNX", True))
        )
        self._onnx_runner: SmartTurnOnnxRunner | None = (
            get_shared_smart_turn_runner(self._onnx_path)
            if (self._use_onnx and onnx_path is None)
            else (SmartTurnOnnxRunner(self._onnx_path) if self._use_onnx else None)
        )

    def has_onnx_model(self) -> bool:
        return self._onnx_path.is_file()

    def assess(
        self,
        text: str,
        *,
        force_src_lang: str | None = None,
        audio: np.ndarray | None = None,
        cache_token: tuple[Any, ...] | None = None,
    ) -> TurnAssessment:
        t = (text or "").strip()
        if not t:
            # 空文本直接返回，不烧 Smart Turn ONNX
            return TurnAssessment(0.5, "uncertain", self._normal, "empty")

        # 1) 兼容「星期」白名单未完检测（硬约束，不被声学覆盖）
        if is_weekday_incomplete(t):
            return TurnAssessment(0.1, "incomplete", self._hold, "weekday_incomplete")

        has_cjk = bool(re.search(r"[\u4e00-\u9fff]", t))
        core = re.sub(r"[，,；;：:、\s]+$", "", t).strip()
        no_punct = re.sub(r"[。？！?!.，,；;：:、]+$", "", core).strip()
        if not no_punct:
            return TurnAssessment(0.5, "uncertain", self._normal, "punct_only")

        if force_src_lang == "en" and not re.search(r"[A-Za-z]", no_punct):
            return TurnAssessment(0.5, "uncertain", self._normal, "en_non_latin_noise")

        text_ass = self._assess_zh(core, no_punct) if has_cjk else self._assess_en(core, no_punct)
        if text_ass.state != "uncertain":
            # 文本已高置信判定（明确完整短句/终结标点或明确悬空连词）→ 0ms 返回，不烧 ONNX
            return text_ass
        return self._maybe_fuse_audio(text_ass, audio=audio, cache_token=cache_token)

    def _maybe_fuse_audio(
        self,
        text_ass: TurnAssessment,
        *,
        audio: np.ndarray | None,
        cache_token: tuple[Any, ...] | None = None,
    ) -> TurnAssessment:
        if (
            audio is None
            or not self._use_onnx
            or self._onnx_runner is None
            or not bool(getattr(config, "ENDPOINT_SMART_TURN_ONNX", True))
            or not self.has_onnx_model()
        ):
            return text_ass
        prob = self._onnx_runner.predict(audio, cache_token=cache_token)
        if prob is None:
            return text_ass
        complete_thr = float(getattr(config, "ENDPOINT_SMART_TURN_COMPLETE_THR", 0.65))
        incomplete_thr = float(getattr(config, "ENDPOINT_SMART_TURN_INCOMPLETE_THR", 0.25))
        if prob >= complete_thr:
            return TurnAssessment(
                completeness=prob,
                state="complete",
                recommended_silence_sec=self._fast,
                reason=f"smart_turn_complete:{prob:.2f}",
                audio_prob=prob,
            )
        if prob <= incomplete_thr:
            return TurnAssessment(
                completeness=prob,
                state="incomplete",
                recommended_silence_sec=self._hold,
                reason=f"smart_turn_incomplete:{prob:.2f}",
                audio_prob=prob,
            )
        return TurnAssessment(
            completeness=prob,
            state="uncertain",
            recommended_silence_sec=self._normal,
            reason=f"smart_turn_neutral:{prob:.2f}",
            audio_prob=prob,
        )

    def _assess_zh(self, core: str, no_punct: str) -> TurnAssessment:
        if no_punct in _ZH_COMPLETE_SHORT:
            return TurnAssessment(0.95, "complete", self._fast, "zh_complete_short")
        if _TERM_PUNCT_RE.search(core):
            return TurnAssessment(0.92, "complete", self._fast, "zh_term_punct")
        if _ZH_INCOMPLETE_TAIL_RE.search(no_punct):
            return TurnAssessment(0.2, "incomplete", self._hold, "zh_dangling_tail")
        if core.endswith(("，", ",", "；", ";", "、")):
            return TurnAssessment(0.25, "incomplete", self._hold, "zh_open_comma")
        if len(no_punct) >= 6 and _ZH_FINAL_PARTICLE_RE.search(no_punct):
            return TurnAssessment(0.85, "complete", self._fast, "zh_final_particle")
        return TurnAssessment(0.55, "uncertain", self._normal, "zh_neutral")

    def _assess_en(self, core: str, no_punct: str) -> TurnAssessment:
        low = no_punct.lower().strip()
        if _EN_COMPLETE_SHORT_RE.fullmatch(low):
            return TurnAssessment(0.95, "complete", self._fast, "en_complete_short")
        if _TERM_PUNCT_RE.search(core):
            return TurnAssessment(0.92, "complete", self._fast, "en_term_punct")
        for phrase in _EN_INCOMPLETE_TAIL_PHRASES:
            if low.endswith(phrase):
                return TurnAssessment(0.2, "incomplete", self._hold, f"en_tail_phrase:{phrase}")
        words = low.split()
        if words and words[-1].strip(".,!?;:'\"") in _EN_INCOMPLETE_WORDS:
            return TurnAssessment(
                0.2, "incomplete", self._hold, f"en_dangling_word:{words[-1]}"
            )
        if core.endswith((",", ";", ":")):
            return TurnAssessment(0.25, "incomplete", self._hold, "en_open_comma")
        # 不再用粗暴的 len(words) >= 5 判完整，防止英文句中换气被砍成残句；交由 Smart Turn 韵律裁决
        return TurnAssessment(0.55, "uncertain", self._normal, "en_neutral")
