"""投机定稿（Speculative Finalize）调度器：从 dual_track.py 抽离。

设计原则：
- 保持 job 字典结构与原有 spec_counters 契约完全一致，兼容现有单元测试。
- 支持首枪 full 2pass 与 re-arm offline-hint 两种模式。
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import config
from .speculate_lead import estimate_2pass_wall_ms, speculate_trigger_silence_sec


@dataclass
class SpecOfflineHint:
    """re-arm 仅 offline 命中：CUT 须与 live online finalize 合并。"""

    offline_text: str
    offline_ms: float
    audio_samples: int = 0


def default_spec_counters() -> dict[str, Any]:
    return {
        "starts": 0,
        "hits": 0,
        "cancel_speech": 0,
        "miss_grow": 0,
        "miss_timeout": 0,
        "skip_headstart": 0,
        "restarts": 0,
        "cpu_ms": 0.0,
    }


def note_spec_cpu(counters: dict[str, Any], job: dict | None) -> None:
    if not job:
        return
    wall = float(job.get("wall_ms") or 0.0)
    if wall <= 0.0 and job.get("t0"):
        wall = (time.perf_counter() - float(job["t0"])) * 1000.0
    if wall > 0.0:
        counters["cpu_ms"] = float(counters.get("cpu_ms", 0.0)) + wall


def launch_spec_job(
    *,
    asr: Any,
    snap: np.ndarray,
    token: int,
    is_restart: bool,
    use_offline: bool,
    starts_after: int,
    sil: float,
    need: float,
    audio_sec: float,
    pred_ms: float,
    lang: str | None = None,
) -> dict[str, Any]:
    job: dict[str, Any] = {
        "token": token,
        "n": int(snap.size),
        "t0": time.perf_counter(),
        "done": threading.Event(),
        "res": None,
        "restart": is_restart,
        "kind": "offline" if use_offline else "full",
        "wall_ms": 0.0,
    }

    def run() -> None:
        try:
            if use_offline:
                try:
                    res = asr.transcribe_offline_only(snap, lang=lang)
                except TypeError:
                    res = asr.transcribe_offline_only(snap)
                job["res"] = res
                job["offline_text"] = (res.text or "").strip()
                job["offline_ms"] = float(res.ms)
            else:
                parts = getattr(asr, "transcribe_with_2pass_parts", None)
                if callable(parts):
                    try:
                        on, off, merged = parts(snap, lang=lang)
                    except TypeError:
                        on, off, merged = parts(snap)
                    job["res"] = merged
                    job["online_text"] = (on.text or "").strip()
                    job["offline_text"] = (
                        (off.text or "").strip() if off is not None else ""
                    )
                    job["offline_ms"] = float(off.ms) if off is not None else 0.0
                else:
                    try:
                        job["res"] = asr.transcribe_with_2pass(snap, lang=lang)
                    except TypeError:
                        job["res"] = asr.transcribe_with_2pass(snap)
        except Exception as exc:  # noqa: BLE001
            print(f"[ASR spec error] {exc}")
        finally:
            job["wall_ms"] = (time.perf_counter() - float(job["t0"])) * 1000.0
            job["done"].set()

    threading.Thread(target=run, daemon=True).start()
    kind_s = f" kind={job['kind']}" if is_restart else ""
    print(
        f"[ASR spec start sil={sil:.2f}s need={need:.2f}s "
        f"audio_sec={audio_sec:.2f} pred_decode_ms={pred_ms:.0f} "
        f"samples={snap.size} utt_starts={starts_after}{kind_s}]"
    )
    return job


def compute_spec_need(audio_sec: float, min_sil: float) -> tuple[float, float]:
    need = speculate_trigger_silence_sec(
        audio_sec,
        adaptive=bool(getattr(config, "ASR_SPECULATE_ADAPTIVE_LEAD", False)),
        vad_silence_sec=float(config.VAD_SILENCE_SEC),
        fixed_silence_sec=float(getattr(config, "ASR_SPECULATE_SILENCE_SEC", 0.25)),
        min_silence_sec=min_sil,
        margin_sec=float(getattr(config, "ASR_SPECULATE_ADAPTIVE_MARGIN_SEC", 0.05)),
    )
    pred_ms = estimate_2pass_wall_ms(audio_sec)
    return need, pred_ms


def resolve_spec_job(
    *,
    job: dict[str, Any] | None,
    utt_id: int,
    audio: np.ndarray,
    last_partial_text: str,
    counters: dict[str, Any],
) -> tuple[Any | None, str | None, str | None]:
    """等待并校验投机任务；返回 (result_or_hint|None, obs_online, obs_offline)。"""
    if job is None:
        return None, None, None
    if int(job.get("token", -1)) != utt_id:
        note_spec_cpu(counters, job)
        return None, None, None

    # 1) 快照之后又出现语音 -> 投机作废，回退到流式收尾
    n0 = int(job.get("n", 0))
    grew_n = int(audio.size) - n0
    if grew_n > int(0.15 * config.SAMPLE_RATE):
        tail = np.asarray(audio[n0:], dtype=np.float32).reshape(-1)
        use_p90 = bool(getattr(config, "ASR_SPEC_MISS_GROW_USE_P90", True))
        rms = 0.0
        if tail.size:
            if use_p90:
                win = max(1, int(0.03 * config.SAMPLE_RATE))
                if tail.size < win:
                    rms = float(np.sqrt(np.mean(np.square(tail), dtype=np.float64)))
                else:
                    n_fr = int(tail.size // win)
                    frames = tail[: n_fr * win].reshape(n_fr, win)
                    fr = np.sqrt(np.mean(np.square(frames), axis=1, dtype=np.float64))
                    rms = float(np.percentile(fr, 90))
            else:
                rms = float(np.sqrt(np.mean(np.square(tail), dtype=np.float64)))
        floor = float(getattr(config, "VAD_SPEECH_RMS_MIN", 0.035)) * 0.45
        if rms >= floor:
            counters["miss_grow"] = int(counters.get("miss_grow", 0)) + 1
            tag = "rms_p90" if use_p90 else "rms"
            print(f"[ASR spec miss audio+{grew_n} {tag}={rms:.4f}]")
            note_spec_cpu(counters, job)
            return None, None, None

    # 2) 快照仍有效 -> 只等同一个 job
    done = bool(job["done"].is_set())
    age = time.perf_counter() - float(job.get("t0", time.perf_counter()))
    headstart = float(getattr(config, "ASR_SPECULATE_MIN_HEADSTART_SEC", 0.15))
    if not done and age < headstart and not bool(job.get("restart")):
        counters["skip_headstart"] = int(counters.get("skip_headstart", 0)) + 1
        print(f"[ASR spec skip no-headstart age={age:.2f}s]")
        note_spec_cpu(counters, job)
        return None, None, None

    budget = float(getattr(config, "ASR_SPECULATE_WAIT_SEC", 0.55)) + float(
        getattr(config, "ASR_SPECULATE_LATE_WAIT_SEC", 0.8)
    )
    remain = max(0.05, budget - age)
    t_wait = time.perf_counter()
    if not done:
        job["done"].wait(timeout=remain)
    if not job["done"].is_set():
        print(f"[ASR spec drain age={age:.2f}s]")
        job["done"].wait(timeout=2.0)
    if not job["done"].is_set():
        counters["miss_timeout"] = int(counters.get("miss_timeout", 0)) + 1
        print(f"[ASR spec miss timeout age={age:.2f}s]")
        note_spec_cpu(counters, job)
        return None, None, None

    res = job.get("res")
    note_spec_cpu(counters, job)
    if res is None:
        return None, None, None
    waited = (time.perf_counter() - t_wait) * 1000
    counters["hits"] = int(counters.get("hits", 0)) + 1
    if str(job.get("kind") or "full") == "offline":
        off_t = (
            str(job.get("offline_text") or "").strip()
            or (getattr(res, "text", "") or "").strip()
        )
        off_ms = float(
            job.get("offline_ms")
            if job.get("offline_ms") is not None
            else getattr(res, "ms", 0.0)
        )
        print(f"[ASR spec offline-hint {off_ms:.0f}ms waited={waited:.0f}ms] {off_t!r}")
        return (
            SpecOfflineHint(
                offline_text=off_t,
                offline_ms=off_ms,
                audio_samples=int(getattr(res, "audio_samples", 0) or job.get("n", 0)),
            ),
            None,
            None,
        )

    spec_t = (res.text or "").strip()
    partial = (last_partial_text or "").strip()
    if (
        bool(getattr(config, "ASR_SPEC_REJECT_STALE", True))
        and partial
        and spec_t
        and len(partial) >= len(spec_t) + 12
        and spec_t.lower() not in partial.lower()
    ):
        counters["miss_stale"] = int(counters.get("miss_stale", 0)) + 1
        print(
            f"[ASR spec miss stale short={spec_t[:40]!r} partial={partial[:48]!r}]"
        )
        note_spec_cpu(counters, job)
        return None, None, None

    print(f"[ASR spec hit {res.ms:.0f}ms waited={waited:.0f}ms] {spec_t!r}")
    obs_on = str(job.get("online_text") or "").strip() or None
    obs_off = str(job.get("offline_text") or "").strip() or None
    return res, obs_on, obs_off
