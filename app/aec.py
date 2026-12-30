"""轻量级软件回声消除器（NLMS 自适应滤波 + 双讲保护）。

用于外放 TTS / 会议对端声音场景下抵消麦克风拾到的回声，
无需强制戴耳机或静音丢字。默认通过 config.MIC_AEC_ENABLED 控制开关。
"""
from __future__ import annotations

import collections
import queue
import threading

import numpy as np


def _resample_linear(x: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr or x.size == 0:
        return x
    duration = x.size / float(src_sr)
    n_out = max(1, int(round(duration * dst_sr)))
    x_old = np.linspace(0.0, 1.0, num=x.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
    return np.interp(x_new, x_old, x).astype(np.float32)


def measure_erle_db(mic_with_echo: np.ndarray, cleaned: np.ndarray) -> float:
    """计算回声返回损耗增强 ERLE (dB)，越大表示回声抵消越彻底。"""
    m = np.asarray(mic_with_echo, dtype=np.float64).reshape(-1)
    e = np.asarray(cleaned, dtype=np.float64).reshape(-1)
    n = min(m.size, e.size)
    if n == 0:
        return 0.0
    pm = float(np.mean(m[:n] ** 2)) + 1e-12
    pe = float(np.mean(e[:n] ** 2)) + 1e-12
    return float(10.0 * np.log10(pm / pe))


class SoftwareAec:
    """线程安全 NLMS 声学回声消除器。

    - feed_reference(): 喂入即将/正在播放的远端参考信号（TTS 或对端音频）
    - process_mic(): 对麦克风帧做自适应回声抵消（含双讲检测冻结权重）
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        filter_len: int = 1024,
        mu: float = 0.25,
        eps: float = 1e-4,
        double_talk_ratio: float = 3.0,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.filter_len = max(32, int(filter_len))
        self.mu = float(mu)
        self.eps = float(eps)
        self.double_talk_ratio = float(double_talk_ratio)
        self._weights = np.zeros(self.filter_len, dtype=np.float32)
        self._hist = np.zeros(self.filter_len, dtype=np.float32)
        self._ref_q: collections.deque[float] = collections.deque(
            maxlen=self.sample_rate * 5
        )
        # 无锁参考帧入队：PortAudio 播放回调仅 put_nowait，绝不持锁或重采样
        self._pending_ref_q: queue.SimpleQueue[tuple[np.ndarray, int]] = queue.SimpleQueue()
        self._lock = threading.Lock()
        self.last_erle_db: float = 0.0

    def reset(self) -> None:
        while True:
            try:
                self._pending_ref_q.get_nowait()
            except queue.Empty:
                break
        with self._lock:
            self._weights.fill(0.0)
            self._hist.fill(0.0)
            self._ref_q.clear()
            self.last_erle_db = 0.0

    def feed_reference(self, samples: np.ndarray, sample_rate: int | None = None) -> None:
        """无锁投递参考 PCM（可在 PortAudio 实时回调中安全调用）。"""
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return
        sr = int(sample_rate or self.sample_rate)
        self._pending_ref_q.put_nowait((arr.copy(), sr))

    def _drain_pending_refs_unlocked(self) -> None:
        while True:
            try:
                arr, sr = self._pending_ref_q.get_nowait()
            except queue.Empty:
                break
            if sr != self.sample_rate:
                arr = _resample_linear(arr, sr, self.sample_rate)
            self._ref_q.extend(arr.tolist())

    def _pop_reference(self, n: int) -> np.ndarray:
        out = np.zeros(n, dtype=np.float32)
        avail = min(n, len(self._ref_q))
        for i in range(avail):
            out[i] = self._ref_q.popleft()
        return out

    def process_mic(
        self,
        mic_chunk: np.ndarray,
        *,
        reference: np.ndarray | None = None,
    ) -> np.ndarray:
        """消除 mic_chunk 中的回声；可选直接传入等长 reference 便于离线/测试。"""
        mic = np.asarray(mic_chunk, dtype=np.float32).reshape(-1)
        n = mic.size
        if n == 0:
            return mic
        with self._lock:
            if reference is not None:
                ref = np.asarray(reference, dtype=np.float32).reshape(-1)
                if ref.size < n:
                    padded = np.zeros(n, dtype=np.float32)
                    padded[: ref.size] = ref
                    ref = padded
                else:
                    ref = ref[:n]
            else:
                self._drain_pending_refs_unlocked()
                if len(self._ref_q) == 0:
                    return mic.copy()
                ref = self._pop_reference(n)

            ref_energy = float(np.mean(ref * ref))
            if ref_energy < 1e-8:
                # 远端静音：直接推进历史并返回原声，避免权重漂移
                shift = min(n, self.filter_len)
                if shift == self.filter_len:
                    self._hist[:] = ref[-self.filter_len :]
                else:
                    self._hist[:-shift] = self._hist[shift:]
                    self._hist[-shift:] = ref[-shift:]
                return mic.copy()

            # 双讲保护：近端能量远超远端参考时冻结权重更新，仍执行抵消
            mic_energy = float(np.mean(mic * mic))
            adapt = mic_energy <= self.double_talk_ratio * max(
                ref_energy, 1e-6
            ) * max(1.0, float(np.sum(self._weights * self._weights)) * 2.0 + 1.0)

            out = np.empty(n, dtype=np.float32)
            w = self._weights
            fl = self.filter_len
            # 拼接历史窗口便于向量化切片
            x_full = np.concatenate((self._hist, ref))
            mu = self.mu
            eps = self.eps

            # 逐采样 NLMS（100ms=1600 样本，fl=256..1024 下 <2ms/块）
            for i in range(n):
                x = x_full[i + 1 : i + 1 + fl]
                y = float(np.dot(w, x))
                e = float(mic[i]) - y
                out[i] = e
                if adapt:
                    norm = float(np.dot(x, x)) + eps
                    w += (mu * e / norm) * x

            self._hist[:] = x_full[-fl:]
            self.last_erle_db = measure_erle_db(mic, out)
            return out
