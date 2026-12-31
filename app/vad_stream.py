from __future__ import annotations

import collections
from dataclasses import dataclass

import numpy as np

from . import config


def _vad_is_speech_detected(vad: object) -> bool:
    """兼容 sherpa-onnx 方法 is_speech_detected() 与 mock 布尔属性。"""
    attr = getattr(vad, "is_speech_detected", False)
    return bool(attr() if callable(attr) else attr)


class SpeechGatedAgc:
    """轻量纯 CPU 前端：80Hz 二阶 Butterworth 高通 + SNR 门控数字 AGC2。

    只放大信噪比达标的低电平语音，不抬高纯风扇底噪。
    """

    def __init__(
        self,
        sample_rate: int = config.SAMPLE_RATE,
        *,
        target_rms: float = 0.04,
        max_gain: float = 6.0,
        snr_ratio: float = 2.8,
    ) -> None:
        self.sr = int(sample_rate)
        self.target_rms = float(target_rms)
        self.max_gain = float(max_gain)
        self.snr_ratio = float(snr_ratio)
        self._noise_rms = 0.0015
        self._gain = 1.0
        self._sos = None
        self._zi = None
        try:
            from scipy.signal import butter

            self._sos = butter(2, 80.0 / (self.sr / 2.0), btype="highpass", output="sos")
            self._zi = np.zeros((self._sos.shape[0], 2), dtype=np.float64)
        except Exception:  # noqa: BLE001
            self._sos = None
            self._zi = None

    def reset(self) -> None:
        self._noise_rms = 0.0015
        self._gain = 1.0
        if self._sos is not None:
            self._zi = np.zeros((self._sos.shape[0], 2), dtype=np.float64)

    def process(self, win: np.ndarray) -> np.ndarray:
        x = np.asarray(win, dtype=np.float32).reshape(-1)
        if x.size == 0:
            return x
        if self._sos is not None and self._zi is not None:
            from scipy.signal import sosfilt

            xf, self._zi = sosfilt(self._sos, x.astype(np.float64), zi=self._zi)
            x = xf.astype(np.float32)
        rms = float(np.sqrt(np.mean(np.square(x), dtype=np.float64)))
        if rms < self._noise_rms * 2.0:
            self._noise_rms = 0.92 * self._noise_rms + 0.08 * rms
            self._noise_rms = max(0.0002, min(self._noise_rms, 0.02))
        snr_floor = max(self._noise_rms * self.snr_ratio, 0.0010)
        if rms >= snr_floor and rms < self.target_rms:
            desired = min(self.max_gain, self.target_rms / max(rms, 1e-6))
        else:
            desired = 1.0 if rms < snr_floor else min(self.max_gain, self.target_rms / max(rms, 1e-6))
        alpha = 0.35 if desired > self._gain else 0.15
        self._gain = (1.0 - alpha) * self._gain + alpha * desired
        return np.clip(x * np.float32(self._gain), -0.98, 0.98).astype(np.float32)


@dataclass
class SpeechSegment:
    audio: np.ndarray
    start_sample: int
    end_sample: int


def create_endpoint():
    """工厂：silero（默认）| ten | energy 回退。"""
    backend = (config.VAD_BACKEND or "silero").lower()
    if backend == "ten" and config.TEN_VAD_ONNX.exists():
        try:
            return SherpaVadEndpoint(kind="ten")
        except Exception as exc:  # noqa: BLE001
            print(f"[vad] TEN-VAD 初始化失败，尝试 Silero: {exc}")
            backend = "silero"
    if backend == "silero" and config.SILERO_VAD_ONNX.exists():
        try:
            return SherpaVadEndpoint(kind="silero")
        except Exception as exc:  # noqa: BLE001
            print(f"[vad] Silero 初始化失败，回退能量 VAD: {exc}")
    return EnergyEndpoint()


class EnergyEndpoint:
    """半双工麦环路的轻量句尾检测。"""

    def __init__(
        self,
        sample_rate: int = config.SAMPLE_RATE,
        silence_sec: float = config.VAD_SILENCE_SEC,
        min_speech_sec: float = config.MIN_SPEECH_SEC,
        energy_threshold: float | None = None,
    ) -> None:
        self.sr = sample_rate
        self.silence_needed = int(silence_sec * sample_rate)
        self.min_speech = int(min_speech_sec * sample_rate)
        self.energy_threshold = (
            config.VAD_ENERGY_THRESHOLD if energy_threshold is None else energy_threshold
        )
        self._noise_ema = self.energy_threshold * 0.4
        # 实麦探针（只读）
        self.open_peak: float | None = None
        self.open_rms: float | None = None
        self.open_prob: float | None = None
        self.last_emit_path: str | None = None
        self.emit_silence_forced_count = 0
        self.reset()

    @property
    def in_speech(self) -> bool:
        return self._speech_started

    @property
    def trailing_silence_sec(self) -> float:
        if not self._speech_started:
            return 0.0
        return float(self._silence) / float(self.sr)

    def reset(self) -> None:
        self._buf = np.zeros(0, dtype=np.float32)
        self._speech_started = False
        self._silence = 0
        self._absolute_pos = 0
        self._utt_start = 0

    def _rms(self, chunk: np.ndarray) -> float:
        if chunk.size == 0:
            return 0.0
        return float(np.sqrt(np.mean(np.square(chunk), dtype=np.float64)))

    def _note_open(self, chunk: np.ndarray) -> None:
        """开说那一窗原始峰值/RMS（未加权）；prob 无 API → null。"""
        if chunk.size == 0:
            self.open_peak = 0.0
            self.open_rms = 0.0
        else:
            self.open_peak = float(np.max(np.abs(chunk)))
            self.open_rms = float(
                np.sqrt(np.mean(np.square(chunk), dtype=np.float64))
            )
        self.open_prob = None

    def _is_speech(self, chunk: np.ndarray) -> bool:
        rms = self._rms(chunk)
        if not self._speech_started:
            # 静音时缓慢适应噪声底
            self._noise_ema = 0.95 * self._noise_ema + 0.05 * rms
            thr = max(self.energy_threshold, self._noise_ema * 3.5)
        else:
            thr = max(self.energy_threshold * 0.7, self._noise_ema * 2.2)
        return rms >= thr

    def feed(self, chunk: np.ndarray) -> SpeechSegment | None:
        chunk = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if chunk.size == 0:
            return None

        speaking = self._is_speech(chunk)
        if speaking:
            if not self._speech_started:
                self._speech_started = True
                self._utt_start = self._absolute_pos
                self._buf = np.zeros(0, dtype=np.float32)
                self._note_open(chunk)
            self._silence = 0
            self._buf = np.concatenate([self._buf, chunk])
        elif self._speech_started:
            self._silence += chunk.size
            self._buf = np.concatenate([self._buf, chunk])
            if self._silence >= self.silence_needed and self._buf.size >= self.min_speech:
                keep = max(
                    self.min_speech,
                    self._buf.size - self._silence + int(0.08 * self.sr),
                )
                audio = self._buf[:keep].copy()
                start = self._utt_start
                end = start + audio.size
                self.last_emit_path = "silence_forced"
                self.emit_silence_forced_count += 1
                self.reset()
                self._absolute_pos = end
                return SpeechSegment(audio=audio, start_sample=start, end_sample=end)

        self._absolute_pos += chunk.size
        return None


class SherpaVadEndpoint:
    """sherpa-onnx Silero / TEN-VAD，API 与 EnergyEndpoint 兼容。"""

    def __init__(self, kind: str = "silero") -> None:
        import sherpa_onnx

        kind = (kind or "silero").lower()
        self.kind = kind
        self.sr = config.SAMPLE_RATE
        vad_cfg = sherpa_onnx.VadModelConfig()
        if kind == "ten":
            if not config.TEN_VAD_ONNX.exists():
                raise FileNotFoundError(config.TEN_VAD_ONNX)
            vad_cfg.ten_vad.model = str(config.TEN_VAD_ONNX)
            vad_cfg.ten_vad.threshold = float(
                getattr(config, "VAD_TEN_THRESHOLD", 0.5)
            )
            vad_cfg.ten_vad.min_silence_duration = float(config.VAD_SILENCE_SEC)
            # C++ 开说确认用较短窗口（0.20s），最终输出仍由 _emit_utt 按 MIN_SPEECH_SEC 拦截短噪声
            ten_min_sp = float(getattr(config, "VAD_TEN_MIN_SPEECH_SEC", 0.20) or 0.20)
            vad_cfg.ten_vad.min_speech_duration = min(ten_min_sp, float(config.MIN_SPEECH_SEC))
            vad_cfg.ten_vad.max_speech_duration = float(config.VAD_MAX_UTT_SEC)
            window = int(vad_cfg.ten_vad.window_size)
        else:
            if not config.SILERO_VAD_ONNX.exists():
                raise FileNotFoundError(config.SILERO_VAD_ONNX)
            vad_cfg.silero_vad.model = str(config.SILERO_VAD_ONNX)
            vad_cfg.silero_vad.threshold = float(
                getattr(config, "VAD_SILERO_THRESHOLD", 0.6)
            )
            vad_cfg.silero_vad.min_silence_duration = float(config.VAD_SILENCE_SEC)
            vad_cfg.silero_vad.min_speech_duration = float(config.MIN_SPEECH_SEC)
            vad_cfg.silero_vad.max_speech_duration = float(config.VAD_MAX_UTT_SEC)
            window = int(vad_cfg.silero_vad.window_size)
        vad_cfg.sample_rate = config.SAMPLE_RATE
        vad_cfg.num_threads = 1
        vad_cfg.provider = "cpu"
        self._vad = sherpa_onnx.VoiceActivityDetector(vad_cfg, buffer_size_in_seconds=60)
        self._window = window
        self._pending = np.zeros(0, dtype=np.float32)
        self._speech_started = False
        self._utt_chunks: list[np.ndarray] = []
        self._utt_len = 0
        self._absolute_pos = 0
        self._utt_start = 0
        self._silence_samples = 0
        self._silence_base = int(float(config.VAD_SILENCE_SEC) * self.sr)
        self._silence_hang = int(
            (
                float(config.VAD_SILENCE_SEC)
                + float(getattr(config, "VAD_HANG_EXTRA_SILENCE_SEC", 0.7))
            )
            * self.sr
        )
        self._silence_needed = self._silence_base
        self._hang_hold = False
        self._min_speech = int(float(config.MIN_SPEECH_SEC) * self.sr)
        preroll_sec = max(0.0, float(getattr(config, "VAD_PREROLL_SEC", 0.30) or 0.0))
        preroll_wins = max(0, int(round(preroll_sec * self.sr / max(1, window))))
        self._preroll: collections.deque[np.ndarray] = collections.deque(maxlen=max(1, preroll_wins))
        self._preroll_enabled = preroll_wins > 0
        self._agc = SpeechGatedAgc(self.sr) if bool(getattr(config, "VAD_AGC_ENABLED", False)) else None
        # 实麦探针（只读；不参与切分）
        self.open_peak: float | None = None
        self.open_rms: float | None = None
        self.open_prob: float | None = None
        self.last_emit_path: str | None = None
        self.emit_silence_forced_count = 0

    def _note_open(self, win: np.ndarray) -> None:
        """开说那一窗原始峰值/RMS（未加权增益）；TEN 窗概率 API 不可用 → null。"""
        if win.size == 0:
            self.open_peak = 0.0
            self.open_rms = 0.0
        else:
            self.open_peak = float(np.max(np.abs(win)))
            self.open_rms = float(
                np.sqrt(np.mean(np.square(win), dtype=np.float64))
            )
        self.open_prob = None

    @property
    def in_speech(self) -> bool:
        # 优先用本侧 latch；segment pop 后 silero 标志可能滞后
        return self._speech_started or (
            _vad_is_speech_detected(self._vad) and self._utt_len > 0
        )

    @property
    def trailing_silence_sec(self) -> float:
        if not self._speech_started:
            return 0.0
        return float(self._silence_samples) / float(self.sr)

    def set_hang_hold(self, hold: bool) -> None:
        """strong-hang 期间忽略过早 segment pop；静音底限不变。"""
        self._hang_hold = bool(hold)
        self._silence_needed = self._silence_base

    def reopen_after_hold(self) -> None:
        """候选切被吞后继续听（仲裁补全窗）。"""
        self._speech_started = True
        self._silence_samples = 0

    def reset(self) -> None:
        self._vad.reset()
        self._pending = np.zeros(0, dtype=np.float32)
        self._speech_started = False
        self._utt_chunks = []
        self._utt_len = 0
        self._silence_samples = 0
        self._hang_hold = False
        self._silence_needed = self._silence_base
        self._preroll.clear()
        if self._agc is not None:
            self._agc.reset()
        # 保持 absolute_pos 连续



    def _append_utt(self, arr: np.ndarray) -> None:
        if arr.size:
            self._utt_chunks.append(arr)
            self._utt_len += int(arr.size)

    def _take_utt_audio(self) -> np.ndarray:
        if not self._utt_chunks:
            return np.zeros(0, dtype=np.float32)
        audio = (
            self._utt_chunks[0].copy()
            if len(self._utt_chunks) == 1
            else np.concatenate(self._utt_chunks)
        )
        self._utt_chunks = []
        self._utt_len = 0
        return audio

    def _emit_utt(self, audio: np.ndarray) -> SpeechSegment | None:
        if audio.size < self._min_speech:
            self._speech_started = False
            self._utt_chunks = []
            self._utt_len = 0
            self._silence_samples = 0
            return None
        start = self._utt_start
        end = start + audio.size
        self._speech_started = False
        self._utt_chunks = []
        self._utt_len = 0
        self._silence_samples = 0
        return SpeechSegment(audio=audio.copy(), start_sample=start, end_sample=end)

    def flush(self) -> SpeechSegment | None:
        """刷出缓冲中剩余语音（文件/仿真结束）。"""
        try:
            self._vad.flush()
        except Exception:
            pass
        out = None
        while not self._vad.empty():
            seg = self._vad.front
            samples = np.asarray(seg.samples, dtype=np.float32).reshape(-1)
            self._vad.pop()
            if samples.size:
                out = SpeechSegment(
                    audio=samples.copy(),
                    start_sample=self._utt_start,
                    end_sample=self._utt_start + samples.size,
                )
        if out is None and self._utt_len > 0:
            self.last_emit_path = "flush"
            out = self._emit_utt(self._take_utt_audio())
        else:
            if out is not None:
                self.last_emit_path = "flush"
            self._speech_started = False
            self._utt_chunks = []
            self._utt_len = 0
            self._silence_samples = 0
        return out

    def feed(self, chunk: np.ndarray) -> SpeechSegment | None:
        chunk = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if chunk.size == 0:
            return None
        self._pending = np.concatenate([self._pending, chunk])
        out: SpeechSegment | None = None

        while self._pending.size >= self._window:
            win = self._pending[: self._window]
            self._pending = self._pending[self._window :]
            agc_active = self._agc is not None
            win_proc = self._agc.process(win) if self._agc is not None else win
            # 弱峰窗：未启用 AGC2 时保留旧弱信号放大实验开关（仅送 VAD/RMS 门）
            win_vad = win_proc
            if not agc_active:
                gain_max = float(getattr(config, "VAD_WEAK_GAIN_MAX", 0.0) or 0.0)
                peak_cap = float(getattr(config, "VAD_WEAK_GAIN_PEAK_MAX", 0.03) or 0.03)
                if gain_max > 1.0:
                    peak = float(np.max(np.abs(win))) if win.size else 0.0
                    if 0.0 < peak < peak_cap:
                        rms0 = float(np.sqrt(np.mean(np.square(win), dtype=np.float64)))
                        target = float(
                            getattr(
                                config,
                                "VAD_SPEECH_RMS_MIN",
                                getattr(config, "VAD_ENERGY_THRESHOLD", 0.015),
                            )
                        )
                        if rms0 > 1e-6 and rms0 < target:
                            g = min(gain_max, target / rms0)
                            win_vad = np.clip(win * np.float32(g), -1.0, 1.0)
            self._vad.accept_waveform(win_vad.tolist())
            detected = _vad_is_speech_detected(self._vad)
            # 软能量门：拒绝近静音/风扇底噪误开说（用与 VAD 相同的处理窗）
            rms = float(np.sqrt(np.mean(np.square(win_vad), dtype=np.float64)))
            energy_floor = float(
                getattr(
                    config,
                    "VAD_SPEECH_RMS_MIN",
                    getattr(config, "VAD_ENERGY_THRESHOLD", 0.015),
                )
            )
            if agc_active:
                energy_floor = min(energy_floor, 0.012)
            # 当 AGC2 已将低电平人声抬升至能量门上方时，配合神经 VAD 判定
            if detected and (self._speech_started or rms >= energy_floor):
                self._silence_samples = 0
                if not self._speech_started:
                    self._speech_started = True
                    pre_chunks = list(self._preroll) if self._preroll_enabled else []
                    self._preroll.clear()
                    if pre_chunks:
                        pre_audio = np.concatenate(pre_chunks)
                        self._utt_start = max(0, self._absolute_pos - int(pre_audio.size))
                        self._utt_chunks = [pre_audio]
                        self._utt_len = int(pre_audio.size)
                    else:
                        self._utt_start = self._absolute_pos
                        self._utt_chunks = []
                        self._utt_len = 0
                    self._note_open(win)  # 原始窗，非 win_vad
                self._append_utt(win_proc)
            elif self._speech_started:
                # 神经 VAD 已落回静音 → 自行累计尾静音并在达到 _silence_needed 时强制 endpoint。
                self._append_utt(win_proc)
                self._silence_samples += int(win.size)
                if self._silence_samples >= self._silence_needed:
                    forced = self._emit_utt(self._take_utt_audio())
                    if forced is not None:
                        self.last_emit_path = "silence_forced"
                        self.emit_silence_forced_count += 1
                        out = forced
            elif self._preroll_enabled:
                self._preroll.append(win_proc.copy())
            self._absolute_pos += win.size

            while not self._vad.empty():
                seg = self._vad.front
                samples = np.asarray(seg.samples, dtype=np.float32).reshape(-1)
                self._vad.pop()
                if samples.size < self._min_speech:
                    continue
                # 始终 emit — dual_track 仲裁决定 hold 或 cut。
                # 此处吞 pop 会导致「星期」粘住直到 unchanged=9。
                start = self._utt_start
                end = start + samples.size
                out = SpeechSegment(
                    audio=samples.copy(), start_sample=start, end_sample=end
                )
                self.last_emit_path = "model_endpoint"
                self._speech_started = False
                self._utt_chunks = []
                self._utt_len = 0
                self._silence_samples = 0
        return out




# 向后兼容别名（默认 kind=silero）
SileroVadEndpoint = SherpaVadEndpoint


def vad_backend_label(ep: object) -> str:
    kind = getattr(ep, "kind", None)
    if kind:
        return f"{type(ep).__name__}({kind})"
    return type(ep).__name__


def segment_audio(
    audio: np.ndarray, block_ms: int = 100
) -> list[SpeechSegment]:
    """用与实机相同的 Silero/TEN/Energy endpoint 切 wav（无 FunASR）。"""
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if audio.size == 0:
        return []
    ep = create_endpoint()
    block = max(1, int(config.SAMPLE_RATE * block_ms / 1000))
    out: list[SpeechSegment] = []
    for i in range(0, audio.size, block):
        seg = ep.feed(audio[i : i + block])
        if seg is not None:
            out.append(seg)
    # 排空尾段语音
    pad = np.zeros(
        int(config.VAD_SILENCE_SEC * config.SAMPLE_RATE) + block * 2, dtype=np.float32
    )
    for _ in range(12):
        seg = ep.feed(pad)
        if seg is not None:
            out.append(seg)
            break
    else:
        flush = getattr(ep, "flush", None)
        if callable(flush):
            seg = flush()
            if seg is not None and seg.audio.size:
                out.append(seg)
    if not out and audio.size >= int(config.MIN_SPEECH_SEC * config.SAMPLE_RATE):
        out.append(
            SpeechSegment(audio=audio.copy(), start_sample=0, end_sample=audio.size)
        )
    return out
