"""流式 GTCRN 麦克风神经降噪（sherpa-onnx OnlineSpeechDenoiser，~0.5MB ONNX）。

支持三种模式（config.MIC_DENOISE_MODE / MIC_DENOISE）：
- off:    完全直通（零开销）
- always: 全程 GTCRN 实时降噪（兼容旧 MIC_DENOISE=True）
- auto:   自适应底噪门控 GTCRN——安静环境直通零染色、零算力；检测到持续底噪
          （如风扇/键盘/咖啡馆 >= MIC_DENOISE_AUTO_ON_RMS）自动迟滞切入 GTCRN 降噪。
"""
from __future__ import annotations

import collections
from pathlib import Path

import numpy as np

from . import config


class MicDenoiser:
    """按帧对齐的流式神经降噪（支持 off / always / auto 自适应底噪门控）。"""

    def __init__(self, *, mode: str | None = None) -> None:
        self._dn = None
        self._frame = 256
        self._buf = np.zeros(0, dtype=np.float32)
        if mode is not None:
            resolved = str(mode).strip().lower()
        else:
            cfg_mode = str(getattr(config, "MIC_DENOISE_MODE", "off") or "off").strip().lower()
            if cfg_mode in ("auto", "always"):
                resolved = cfg_mode
            elif bool(getattr(config, "MIC_DENOISE", False)):
                resolved = "always"
            else:
                resolved = "off"
        self.mode = resolved
        self._auto_on_rms = float(getattr(config, "MIC_DENOISE_AUTO_ON_RMS", 0.006))
        self._auto_off_rms = float(getattr(config, "MIC_DENOISE_AUTO_OFF_RMS", 0.0035))
        # ~2.88s (180 * 16ms) 长窗 10% 分位底噪估计，避免安静房间连续说话误触发 GTCRN
        self._rms_window: collections.deque[float] = collections.deque(maxlen=180)
        self._noise_floor_rms: float = 0.0
        self._active: bool = self.mode == "always"
        self.frames_denoised: int = 0
        self.frames_bypassed: int = 0

        path = Path(getattr(config, "GTCRN_MODEL", config.MODELS_DIR / "gtcrn_simple.onnx"))
        if self.mode == "off":
            print("[denoise] off (MIC_DENOISE=False)")
            return
        if not path.is_file():
            print(f"[denoise] missing {path} — pass-through; run scripts/download_gtcrn.py")
            self.mode = "off"
            self._active = False
            return
        try:
            import sherpa_onnx

            model_cfg = sherpa_onnx.OfflineSpeechDenoiserModelConfig(
                gtcrn=sherpa_onnx.OfflineSpeechDenoiserGtcrnModelConfig(
                    model=str(path)
                ),
                num_threads=int(getattr(config, "MIC_DENOISE_THREADS", 1)),
                provider="cpu",
            )
            cfg = sherpa_onnx.OnlineSpeechDenoiserConfig(model=model_cfg)
            self._dn = sherpa_onnx.OnlineSpeechDenoiser(cfg)
            self._frame = int(self._dn.frame_shift_in_samples)
            print(
                f"[denoise] GTCRN online mode={self.mode} frame={self._frame} "
                f"sr={self._dn.sample_rate}"
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[denoise] init failed: {exc} — pass-through")
            self._dn = None
            self.mode = "off"
            self._active = False

    @property
    def enabled(self) -> bool:
        return self._dn is not None

    @property
    def active(self) -> bool:
        return self._dn is not None and self._active

    @property
    def noise_floor_rms(self) -> float:
        return self._noise_floor_rms

    def _reset_gtcrn_state(self) -> None:
        if self._dn is None:
            return
        reset_fn = getattr(self._dn, "reset", None)
        if callable(reset_fn):
            try:
                reset_fn()
            except Exception:  # noqa: BLE001
                pass

    def _update_auto_gate(self, frame: np.ndarray) -> bool:
        """基于 ~2.88s 滑动窗口 10% 分位 RMS 估计环境底噪，带迟滞与稳态噪声快速切入防抖。"""
        rms = float(np.sqrt(np.mean(np.square(frame), dtype=np.float64))) if frame.size else 0.0
        self._rms_window.append(rms)
        n = len(self._rms_window)
        if n >= 25:
            vals = sorted(self._rms_window)
            # 长窗 10% 分位作为稳态底噪估计（安静房间连续说话仍保留停顿/音节谷值，不误触）
            floor = vals[max(0, int(n * 0.10))]
            recent = sorted(list(self._rms_window)[-25:])
            recent_p10 = recent[max(0, int(len(recent) * 0.10))]
            recent_p90 = recent[min(len(recent) - 1, int(len(recent) * 0.90))]
            # 持续平坦底噪（如风扇/白噪突然开启）：连续 400ms 低动态范围且全部高于门槛
            stationary_noisy = (
                recent_p10 >= self._auto_on_rms
                and recent_p90 <= recent_p10 * 2.0
            )
            self._noise_floor_rms = max(floor, recent_p10) if stationary_noisy else floor
            if not self._active and (floor >= self._auto_on_rms or stationary_noisy):
                self._reset_gtcrn_state()
                self._active = True
            elif self._active and (
                recent_p90 <= self._auto_off_rms
                or (floor <= self._auto_off_rms and recent_p10 <= self._auto_off_rms)
            ):
                self._active = False
        return self._active

    def process(self, chunk: np.ndarray) -> np.ndarray:
        chunk = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if self._dn is None or chunk.size == 0:
            return chunk
        self._buf = np.concatenate([self._buf, chunk])
        out: list[np.ndarray] = []
        sr = int(config.SAMPLE_RATE)
        while self._buf.size >= self._frame:
            frame = self._buf[: self._frame]
            self._buf = self._buf[self._frame :]
            use_gtcrn = True if self.mode == "always" else self._update_auto_gate(frame)
            if not use_gtcrn:
                self.frames_bypassed += 1
                out.append(frame)
                continue
            try:
                denoised = self._dn.run(frame, sr)
                samples = np.asarray(denoised.samples, dtype=np.float32).reshape(-1)
                self.frames_denoised += 1
            except Exception:  # noqa: BLE001
                samples = frame
                self.frames_bypassed += 1
            out.append(samples)
        if not out:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(out)

    def flush(self) -> np.ndarray:
        if self._dn is None:
            rem = self._buf
            self._buf = np.zeros(0, dtype=np.float32)
            return rem
        out: list[np.ndarray] = []
        if self._buf.size:
            if not self._active and self.mode == "auto":
                out.append(self._buf.copy())
                self._buf = np.zeros(0, dtype=np.float32)
                return np.concatenate(out)
            # 补零至整帧
            need = self._frame - (self._buf.size % self._frame)
            if need != self._frame:
                self._buf = np.concatenate(
                    [self._buf, np.zeros(need, dtype=np.float32)]
                )
            while self._buf.size >= self._frame:
                frame = self._buf[: self._frame]
                self._buf = self._buf[self._frame :]
                try:
                    samples = np.asarray(
                        self._dn.run(frame, int(config.SAMPLE_RATE)).samples,
                        dtype=np.float32,
                    ).reshape(-1)
                except Exception:  # noqa: BLE001
                    samples = frame
                out.append(samples)
        if self._active:
            try:
                tail = np.asarray(self._dn.flush().samples, dtype=np.float32).reshape(-1)
                if tail.size:
                    out.append(tail)
            except Exception:  # noqa: BLE001
                pass
        self._buf = np.zeros(0, dtype=np.float32)
        if not out:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(out)
