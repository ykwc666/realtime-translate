"""在线多人说话人分离（3D-Speaker CAM++ ONNX + 增量余弦质心聚类）。

专门用于双工模式的对方音轨（peer / loopback）：
- 物理双音轨已区分「我 (mic)」与「对方 (loopback)」；
- 当对面会议室有多位发言人轮流发言时，对每句 >=0.6s 语音抽取 192/512 维 CAM++ 声纹向量
  （单核 CPU 约 15–25ms），通过在线余弦质心聚类自动打标 Peer-1 / Peer-2 / Peer-3，
  并透传至字幕流、DialogueMemory 与 MeetingCopilot（实现按人头归属的纪要与待办）。
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import config


def _trim_silence(
    wav: np.ndarray,
    sample_rate: int,
    *,
    rms_thr: float = 0.008,
    frame_ms: int = 20,
) -> tuple[np.ndarray, float]:
    """裁掉首尾低能量静音帧（20ms RMS < 0.008），返回 (裁剪后波形, 有效语音秒数)。"""
    frame_len = max(1, int(sample_rate * frame_ms / 1000))
    n_frames = wav.size // frame_len
    if n_frames <= 0:
        return wav, 0.0
    frames = wav[: n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(np.square(frames), axis=1, dtype=np.float64))
    active = np.flatnonzero(rms >= rms_thr)
    if active.size == 0:
        return wav, 0.0
    start = int(active[0]) * frame_len
    end = min(wav.size, (int(active[-1]) + 1) * frame_len)
    trimmed = wav[start:end]
    return trimmed, float(trimmed.size) / float(sample_rate)


@dataclass(frozen=True)
class SpeakerMatch:
    speaker_id: str  # e.g. "Peer-1", "Peer-2"
    similarity: float
    is_new: bool
    ms: float


class OnlineSpeakerTracker:
    """线程安全的在线声纹追踪器（支持 CAM++ ONNX 或纯向量单元测试）。"""

    def __init__(
        self,
        *,
        model_path: Path | None = None,
        threshold: float | None = None,
        max_speakers: int | None = None,
        label_prefix: str = "Peer",
        min_audio_sec: float = 0.6,
        num_threads: int | None = None,
        enabled: bool | None = None,
    ) -> None:
        self.model_path = (
            Path(model_path)
            if model_path is not None
            else Path(
                getattr(
                    config,
                    "SPEAKER_CAMPPLUS_MODEL",
                    config.MODELS_DIR / "speaker" / "campplus_cn_en_common_200k.onnx",
                )
            )
        )
        self.threshold = float(
            threshold
            if threshold is not None
            else getattr(config, "PEER_SPEAKER_SIM_THRESHOLD", 0.52)
        )
        self.max_speakers = max(
            1,
            int(
                max_speakers
                if max_speakers is not None
                else getattr(config, "PEER_SPEAKER_MAX_SPEAKERS", 8)
            ),
        )
        self.label_prefix = str(label_prefix or "Peer").strip()
        self.min_audio_sec = max(0.2, float(min_audio_sec))
        self.num_threads = max(
            1,
            int(
                num_threads
                if num_threads is not None
                else getattr(config, "PEER_SPEAKER_THREADS", 1)
            ),
        )
        self._enabled = (
            bool(enabled)
            if enabled is not None
            else bool(getattr(config, "PEER_SPEAKER_DIARIZATION", True))
        )
        self._lock = threading.Lock()
        self._extractor: Any = None
        self._load_failed = False
        self._centroids: list[tuple[str, np.ndarray, int]] = []  # (label, unit_vec, count)
        self._seeded_labels: set[str] = set()  # 跨会议持久化加载的具名声纹（如 Alex）
        self._last_label: str = ""

    def has_model(self) -> bool:
        return self.model_path.is_file()

    @property
    def speaker_count(self) -> int:
        with self._lock:
            return len(self._centroids)

    def reset(self) -> None:
        with self._lock:
            self._centroids.clear()
            self._seeded_labels.clear()
            self._last_label = ""

    def seed_profiles(self, profiles: list[tuple[str, np.ndarray]]) -> int:
        """启动时注入跨会议持久化的 192 维具名声纹（如 Alex），下次开会一开口直接认出本人。"""
        added = 0
        with self._lock:
            existing = {lbl for lbl, _c, _cnt in self._centroids}
            for name, raw_vec in profiles:
                lbl = str(name or "").strip()
                if not lbl or lbl in existing:
                    continue
                v = np.asarray(raw_vec, dtype=np.float32).reshape(-1)
                norm = float(np.linalg.norm(v))
                if v.size == 0 or norm <= 1e-8 or not np.isfinite(norm):
                    continue
                self._centroids.append((lbl, (v / norm).astype(np.float32), 3))
                self._seeded_labels.add(lbl)
                existing.add(lbl)
                added += 1
        return added

    def get_centroid(self, label: str) -> np.ndarray | None:
        """返回指定说话人当前的归一化 192 维声纹质心（供改名时持久化到 SQLite）。"""
        target = str(label or "").strip()
        if not target:
            return None
        with self._lock:
            for lbl, vec, _cnt in self._centroids:
                if lbl == target:
                    return vec.copy()
        return None

    def rename(self, old_label: str, new_name: str) -> np.ndarray | None:
        """在线重命名说话人质心标签（Peer-1 → Alex），并返回其声纹质心供跨会议持久化。"""
        old = str(old_label or "").strip()
        new = str(new_name or "").strip()
        if not old or not new:
            return None
        with self._lock:
            for idx, (lbl, vec, cnt) in enumerate(self._centroids):
                if lbl == old or lbl == new:
                    self._centroids[idx] = (new, vec, cnt)
                    self._seeded_labels.add(new)
                    if self._last_label == old:
                        self._last_label = new
                    return vec.copy()
        return None

    def _ensure_extractor(self) -> Any | None:
        if self._extractor is not None:
            return self._extractor
        if self._load_failed or not self._enabled or not self.model_path.is_file():
            return None
        try:
            import sherpa_onnx

            t0 = time.perf_counter()
            cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                model=str(self.model_path),
                num_threads=self.num_threads,
                debug=False,
                provider="cpu",
            )
            self._extractor = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)
            print(
                f"[speaker] CAM++ 声纹分离就绪 ({self.model_path.name}, "
                f"dim={self._extractor.dim}, {(time.perf_counter() - t0)*1000:.0f}ms)",
                flush=True,
            )
            return self._extractor
        except Exception as exc:  # noqa: BLE001
            self._load_failed = True
            print(f"[speaker] CAM++ 加载失败，跳过多人分离: {exc}", flush=True)
            return None

    def extract_embedding(
        self, audio: np.ndarray, sample_rate: int = config.SAMPLE_RATE
    ) -> np.ndarray | None:
        wav = np.asarray(audio, dtype=np.float32).reshape(-1)
        min_samples = int(self.min_audio_sec * sample_rate)
        if wav.size < min_samples:
            return None
        # 先裁掉首尾低能量静音（避免 0.60s pre-roll + 0.45s 尾静音稀释短句声纹），过短则回退原始波形
        trimmed, _active_sec = _trim_silence(wav, sample_rate, rms_thr=0.008, frame_ms=20)
        if trimmed.size >= min_samples:
            wav = trimmed
        # 仅取最长 6 秒代表性片段，防止超长句拖慢声纹提取
        max_samples = int(6.0 * sample_rate)
        if wav.size > max_samples:
            wav = wav[:max_samples]
        with self._lock:
            ext = self._ensure_extractor()
            if ext is None:
                return None
            stream = ext.create_stream()
            stream.accept_waveform(sample_rate=int(sample_rate), waveform=wav.tolist())
            stream.input_finished()
            if not ext.is_ready(stream):
                return None
            vec = np.asarray(ext.compute(stream), dtype=np.float32).reshape(-1)
            norm = float(np.linalg.norm(vec))
            if norm <= 1e-8 or not np.isfinite(norm):
                return None
            return vec / norm

    def assign_embedding(
        self,
        vec: np.ndarray,
        *,
        elapsed_ms: float = 0.0,
        allow_update: bool = True,
    ) -> SpeakerMatch:
        v = np.asarray(vec, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(v))
        if norm > 1e-8:
            v = v / norm
        with self._lock:
            best_idx = -1
            best_sim = -1.0
            for idx, (_lbl, centroid, _cnt) in enumerate(self._centroids):
                sim = float(np.dot(v, centroid))
                if sim > best_sim:
                    best_sim = sim
                    best_idx = idx

            if best_idx >= 0 and best_sim >= self.threshold:
                lbl, old_c, cnt = self._centroids[best_idx]
                # 仅高置信匹配（>=0.65 且满足有效时长门槛）才更新质心；
                # 持久化具名声纹超慢速更新（0.02）防单句边缘片段污染，匿名质心衰减步长
                if allow_update and best_sim >= 0.65:
                    if lbl in self._seeded_labels:
                        alpha = 0.02
                    else:
                        alpha = max(0.05, 1.0 / (cnt + 1))
                    new_c = (1.0 - alpha) * old_c + alpha * v
                    cn = float(np.linalg.norm(new_c))
                    if cn > 1e-8:
                        new_c = new_c / cn
                    self._centroids[best_idx] = (lbl, new_c, cnt + 1)
                self._last_label = lbl
                return SpeakerMatch(lbl, best_sim, False, elapsed_ms)

            # 匿名新说话人单独计数（Peer-1 / Peer-2），不与跨会议具名声纹（如 Alex）冲突或抢名
            anon_count = sum(1 for lbl, _c, _cnt in self._centroids if lbl not in self._seeded_labels)
            if anon_count < self.max_speakers:
                existing_labels = {lbl for lbl, _c, _cnt in self._centroids}
                n_idx = anon_count + 1
                lbl = f"{self.label_prefix}-{n_idx}"
                while lbl in existing_labels:
                    n_idx += 1
                    lbl = f"{self.label_prefix}-{n_idx}"
                self._centroids.append((lbl, v.copy(), 1))
                self._last_label = lbl
                return SpeakerMatch(lbl, max(0.0, best_sim), True, elapsed_ms)

            # 达到最大人数上限时归入最接近的已有质心
            lbl = self._centroids[max(0, best_idx)][0]
            self._last_label = lbl
            return SpeakerMatch(lbl, max(0.0, best_sim), False, elapsed_ms)

    def identify(
        self, audio: np.ndarray, sample_rate: int = config.SAMPLE_RATE
    ) -> SpeakerMatch | None:
        if not self._enabled or not self.has_model():
            return None
        t0 = time.perf_counter()
        wav = np.asarray(audio, dtype=np.float32).reshape(-1)
        if wav.size < int(self.min_audio_sec * sample_rate):
            with self._lock:
                if self._last_label:
                    return SpeakerMatch(self._last_label, 1.0, False, 0.0)
            return None
        _trimmed, active_sec = _trim_silence(wav, sample_rate, rms_thr=0.008, frame_ms=20)
        vec = self.extract_embedding(wav, sample_rate=sample_rate)
        if vec is None:
            return None
        ms = (time.perf_counter() - t0) * 1000.0
        return self.assign_embedding(
            vec, elapsed_ms=ms, allow_update=(active_sec >= 1.2)
        )
