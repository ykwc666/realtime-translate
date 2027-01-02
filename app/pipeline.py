from __future__ import annotations

import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from . import config
from .asr_stream import StreamingAsr
from .audio_io import LoopbackStream, MicStream, list_loopback_devices, load_wav, record_until_enter
from .dual_track import DualTrackEngine
from .event_bus import EventBus, ReadyStatusEvent
from .translate import Translator
from .tts_play import TtsPlayer
from .vad_stream import segment_audio


@dataclass
class TurnResult:
    source: str
    translated: str
    src_lang: str
    tgt_lang: str
    asr_ms: float
    mt_ms: float
    tts_ms: float
    e2e_ms: float


def _post_utt_echo_pad(mute_fn, *drain_fns) -> None:  # noqa: ANN001
    """一句结束后：在音频线程可选的回声静音 pad。

    FINALIZE_WAIT_TTS 为 False 时，pad 已在 tts_queue（TTS 线程）内执行，
    采集循环此处不得 sleep。
    """
    if not bool(getattr(config, "FINALIZE_WAIT_TTS", True)):
        return
    pad = float(getattr(config, "PLAYBACK_MUTE_PAD_SEC", 0.0) or 0.0)
    if pad <= 0 or mute_fn is None:
        return
    mute_fn(True)
    for d in drain_fns:
        if callable(d):
            d()
    time.sleep(pad)
    for d in drain_fns:
        if callable(d):
            d()
    mute_fn(False)


class TranslatePipeline:
    def __init__(
        self,
        enable_tts: bool = True,
        harvest=None,
        mic_probe=None,
        session_recorder=None,
        subtitle_writer=None,
        process_t0: float | None = None,
        tts_warmup_langs: tuple[str, ...] | None = None,
        tts_preload_bg_langs: tuple[str, ...] = (),
        event_bus: EventBus | None = None,
        progressive_boot: bool | None = None,
        memory=None,
        glossary=None,
        llm_client=None,
        memory_store=None,
    ) -> None:  # noqa: ANN001
        if progressive_boot is None:
            progressive_boot = bool(getattr(config, "PROGRESSIVE_BOOT", False))
        self.progressive_boot = bool(progressive_boot)
        self.event_bus = event_bus or EventBus()
        self.memory = memory
        self.glossary = glossary
        self.llm_client = llm_client
        self.memory_store = memory_store
        self._peer_speaker_tracker = None
        self._prewarmed_speaker_tracker = None
        self._tts_q = None
        self._active_mute_cb = None
        self._boot_pool: ThreadPoolExecutor | None = None
        self._boot_futures: list[Future] = []
        self._boot_done = threading.Event()
        print(
            f"加载模型中（CPU）ASR={config.ASR_BACKEND} MT={config.MT_BACKEND} "
            f"engine={getattr(config, 'MT_ENGINE', 'ct2')} progressive={self.progressive_boot}…"
        )
        t0 = time.perf_counter()
        self._emit_ready("asr_online", "loading")
        self.asr = StreamingAsr(lazy_2pass=self.progressive_boot)
        self._emit_ready("asr_online", "ready", (time.perf_counter() - t0) * 1000.0)
        self.translator = Translator(
            lazy_init=self.progressive_boot,
            memory=self.memory,
            glossary=self.glossary,
            llm_client=self.llm_client,
        )
        self.tts = TtsPlayer() if enable_tts else None
        # 可选 HarvestWriter（仅旁路；见 app/harvest.py）
        self.harvest = harvest
        # 实麦自检埋点（由 run.py 注入；只记录，见 app/mic_probe.py）
        self.mic_probe = mic_probe
        # 会后重译旁路录音（降噪前；见 app/session_record.py）
        self.session_recorder = session_recorder
        # 双语字幕旁路（见 app/subtitle.py）；默认 None → 热路径零开销
        self.subtitle_writer = subtitle_writer
        langs = tts_warmup_langs if tts_warmup_langs is not None else ("zh", "en")

        if self.progressive_boot:
            self._start_progressive_warmup(
                langs=langs,
                tts_preload_bg_langs=tts_preload_bg_langs,
            )
            now = time.perf_counter()
            ready_sec = now - t0
            print(
                f"[boot] 可开口就绪 {ready_sec:.1f}s（其余组件后台并行预热中）",
                flush=True,
            )
            if process_t0 is not None:
                dep = t0 - process_t0
                total = now - process_t0
                print(
                    f"[boot] 依赖导入 {dep:.1f}s | 可开口初始化 {ready_sec:.1f}s | 进程总 {total:.1f}s",
                    flush=True,
                )
            print("优化记录见 docs/OPTIMIZATION_LOG.md ；测速: python scripts/bench.py --tag ...")
            return

        if self.tts:
            self._warmup_tts_sync(langs, tts_preload_bg_langs)
        else:
            self._emit_ready("tts", "skipped")
        self._emit_ready("asr_2pass", "ready" if getattr(self.asr, "_2pass", False) else "skipped")
        self._warmup_mt_sync()
        self._warmup_punct_sync()
        self._boot_done.set()
        now = time.perf_counter()
        print(f"模型就绪，用时 {(now - t0):.1f}s")
        if process_t0 is not None:
            dep = t0 - process_t0
            init = now - t0
            total = now - process_t0
            print(
                f"[boot] 依赖导入 {dep:.1f}s | 模型初始化 {init:.1f}s | 进程总 {total:.1f}s",
                flush=True,
            )
        print("优化记录见 docs/OPTIMIZATION_LOG.md ；测速: python scripts/bench.py --tag ...")

    def _emit_ready(
        self,
        component: str,
        status: str,
        ms: float | None = None,
        detail: str = "",
    ) -> None:
        self.event_bus.publish(
            ReadyStatusEvent(component=component, status=status, ms=ms, detail=detail)
        )

    def _warmup_tts_sync(
        self,
        langs: tuple[str, ...],
        tts_preload_bg_langs: tuple[str, ...] = (),
    ) -> None:
        if not self.tts:
            self._emit_ready("tts", "skipped")
            return
        t0 = time.perf_counter()
        self._emit_ready("tts", "loading")
        try:
            if self.tts.output_device is not None:
                print(f"TTS 输出设备 index={self.tts.output_device}")
            else:
                print("TTS 输出设备=系统默认（可用 TTS_OUTPUT_DEVICE_NAME 与环回分离）")
            label = "+".join(langs) if langs else "none"
            print(f"TTS 预热（{label}）…", flush=True)
            costs = self.tts.warmup(langs)
            parts = [f"{k}={costs.get(k, 0):.0f}ms" for k in langs if k in costs]
            print(f"TTS 预热完成 {' '.join(parts)}", flush=True)
            if tts_preload_bg_langs:
                print(
                    f"TTS 后台预载 {'+'.join(tts_preload_bg_langs)}…",
                    flush=True,
                )
                self.tts.preload_background(tuple(tts_preload_bg_langs))
            self._emit_ready("tts", "ready", (time.perf_counter() - t0) * 1000.0)
        except Exception as exc:  # noqa: BLE001
            self._emit_ready("tts", "error", (time.perf_counter() - t0) * 1000.0, str(exc))
            print(f"[boot] TTS 预热失败: {exc}", flush=True)

    def _warmup_mt_sync(self) -> None:
        t0 = time.perf_counter()
        self._emit_ready("mt", "loading")
        try:
            # ASR/MT tiny warmup（避开 TM 命中句，确保 CT2 两边都热）
            if hasattr(self.translator, "wait_ready"):
                self.translator.wait_ready(timeout=60.0)
            _ = self.translator.translate("你好，世界", record_memory=False)
            _ = self.translator.translate("hello world", record_memory=False)
            self._emit_ready("mt", "ready", (time.perf_counter() - t0) * 1000.0)
        except Exception as exc:  # noqa: BLE001
            self._emit_ready("mt", "error", (time.perf_counter() - t0) * 1000.0, str(exc))
            print(f"[boot] MT 预热失败: {exc}", flush=True)

    def _warmup_punct_sync(self) -> None:
        if not bool(getattr(config, "ASR_PUNCT_DISPLAY", False)):
            self._emit_ready("punct", "skipped")
            return
        t0 = time.perf_counter()
        self._emit_ready("punct", "loading")
        try:
            from .punct import add_punctuation, punct_available

            if punct_available():
                add_punctuation("你好")  # lazy-load OfflinePunctuation
                self._emit_ready("punct", "ready", (time.perf_counter() - t0) * 1000.0)
            else:
                self._emit_ready("punct", "skipped")
        except Exception as exc:  # noqa: BLE001
            self._emit_ready("punct", "error", (time.perf_counter() - t0) * 1000.0, str(exc))
            print(f"[boot] punct 预热失败: {exc}", flush=True)

    def _start_progressive_warmup(
        self,
        *,
        langs: tuple[str, ...],
        tts_preload_bg_langs: tuple[str, ...] = (),
    ) -> None:
        self._boot_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="boot")

        def _load_2pass() -> None:
            t0 = time.perf_counter()
            if hasattr(self.asr, "start_2pass_load"):
                self._emit_ready("asr_2pass", "loading")
                # 按本机实际启用的方向后台预热专语种 2pass（Parakeet-TDT-0.6B-v2 / SenseVoice-zh）
                preload_l = tuple(
                    lg for lg in ("zh", "en") if lg in langs or lg in tts_preload_bg_langs or not langs
                ) or ("zh", "en")
                try:
                    self.asr.start_2pass_load(
                        on_status=lambda st, ms, detail: self._emit_ready(
                            "asr_2pass", st, ms, detail
                        ),
                        preload_langs=preload_l,
                    )
                except TypeError:
                    self.asr.start_2pass_load(
                        on_status=lambda st, ms, detail: self._emit_ready(
                            "asr_2pass", st, ms, detail
                        )
                    )
                self.asr.wait_2pass_ready(timeout=60.0)
            else:
                self._emit_ready(
                    "asr_2pass",
                    "ready" if getattr(self.asr, "_2pass", False) else "skipped",
                    (time.perf_counter() - t0) * 1000.0,
                )
            # 同步预热 Smart Turn v3.2 共享 ONNX（约 150ms），避免首次停顿在音频线程冷加载
            try:
                from .semantic_endpoint import prewarm_smart_turn

                prewarm_smart_turn()
            except Exception:  # noqa: BLE001
                pass

        def _load_mt() -> None:
            if hasattr(self.translator, "start_async_init"):
                self._emit_ready("mt", "loading")
                self.translator.start_async_init()
            self._warmup_mt_sync()

        def _load_tts() -> None:
            self._warmup_tts_sync(langs, tts_preload_bg_langs)

        def _load_punct() -> None:
            self._warmup_punct_sync()

        self._boot_futures = [
            self._boot_pool.submit(_load_2pass),
            self._boot_pool.submit(_load_mt),
            self._boot_pool.submit(_load_tts),
            self._boot_pool.submit(_load_punct),
        ]
        if str(getattr(config, "MT_ENGINE", "ct2")).strip().lower() in ("llm", "hybrid"):
            def _load_llm() -> None:
                if hasattr(self.translator, "warmup_llm"):
                    self.translator.warmup_llm(
                        on_status=lambda st, ms, detail: self._emit_ready(
                            "llm", st, ms, detail
                        )
                    )

            self._boot_futures.append(self._boot_pool.submit(_load_llm))

        def _load_speaker() -> None:
            if not bool(getattr(config, "PEER_SPEAKER_DIARIZATION", True)):
                return
            try:
                from .speaker_id import OnlineSpeakerTracker

                trk = OnlineSpeakerTracker()
                if trk.has_model():
                    trk._ensure_extractor()
                    self._prewarmed_speaker_tracker = trk
                    cur_trk = self._peer_speaker_tracker
                    if (
                        cur_trk is not None
                        and getattr(cur_trk, "_extractor", None) is None
                        and getattr(trk, "_extractor", None) is not None
                    ):
                        cur_trk._extractor = trk._extractor
            except Exception:  # noqa: BLE001
                pass

        def _mark_done() -> None:
            for f in list(self._boot_futures):
                try:
                    f.result()
                except Exception as exc:  # noqa: BLE001
                    print(f"[boot] background task error: {exc}", flush=True)
            self._boot_done.set()
            print("[boot] 全部后台组件预热完成", flush=True)
            # 核心组件就绪后再低优先级后台预热 CAM++，避免与 Smart Turn/ASR 争抢启动 CPU
            threading.Thread(target=_load_speaker, name="boot-speaker", daemon=True).start()

        threading.Thread(target=_mark_done, name="boot-monitor", daemon=True).start()

    def wait_all_ready(self, timeout: float = 120.0) -> bool:
        """等待所有后台并行预热任务完成（离线模式/测试用）。"""
        ok = self._boot_done.wait(timeout=timeout)
        if ok:
            self._wait_tts_preload()
        return ok

    def _wait_tts_preload(self) -> None:
        """开口前等后台音色预载完，避免首句 speak 路径同步加载。"""
        if self.tts is None:
            return
        th = getattr(self.tts, "_preload_thread", None)
        if th is None or not th.is_alive():
            # 可能已完成；再 join 一次无害
            self.tts.wait_preload(timeout=0.0)
            return
        print("[TTS] 等待后台预载完成（不把加载放进首播路径）…", flush=True)
        if not self.tts.wait_preload(timeout=120.0):
            print("[TTS] 后台预载等待超时，继续（可能首播仍会同步加载）", flush=True)

    def _attach_engine(self, engine: DualTrackEngine) -> None:
        if self.harvest is not None:
            self.harvest.attach_engine(engine)
        if self.session_recorder is not None:
            self.session_recorder.attach_engine(engine)
        if self.mic_probe is not None:
            self.mic_probe.attach_engine(engine)
        if self.subtitle_writer is not None:
            engine.subtitle_writer = self.subtitle_writer
        engine.event_bus = self.event_bus
        spk_tracker = getattr(engine, "speaker_tracker", None)
        if spk_tracker is not None:
            pre = getattr(self, "_prewarmed_speaker_tracker", None)
            if (
                pre is not None
                and getattr(pre, "_extractor", None) is not None
                and getattr(spk_tracker, "_extractor", None) is None
            ):
                spk_tracker._extractor = pre._extractor
            self._peer_speaker_tracker = spk_tracker
            ms = getattr(self, "memory_store", None)
            if ms is not None and hasattr(ms, "list_speaker_voiceprints"):
                try:
                    saved = ms.list_speaker_voiceprints()
                    if saved:
                        seeded = spk_tracker.seed_profiles(saved)
                        if seeded:
                            print(f"[speaker] 已载入 {seeded} 条跨会议持久化声纹", flush=True)
                except Exception:  # noqa: BLE001
                    pass

    def close(self) -> None:
        pool = getattr(self, "_boot_pool", None)
        if pool is not None:
            self._boot_pool = None
            try:
                pool.shutdown(wait=False)
            except Exception:  # noqa: BLE001
                pass
        asr_closer = getattr(getattr(self, "asr", None), "close", None)
        if callable(asr_closer):
            try:
                asr_closer()
            except Exception:  # noqa: BLE001
                pass
        for llm in (
            getattr(self, "llm_client", None),
            getattr(getattr(self, "translator", None), "llm_client", None),
        ):
            closer = getattr(llm, "close", None)
            if callable(closer):
                try:
                    closer()
                except Exception:  # noqa: BLE001
                    pass
        sched = getattr(getattr(self, "translator", None), "_refine_scheduler", None)
        if sched is not None and callable(getattr(sched, "close", None)):
            try:
                sched.close()
            except Exception:  # noqa: BLE001
                pass
        if self.tts is not None and callable(getattr(self.tts, "close", None)):
            try:
                self.tts.close()
            except Exception:  # noqa: BLE001
                pass
        if self.session_recorder is not None:
            try:
                self.session_recorder.close()
            except Exception as exc:  # noqa: BLE001
                print(f"[record] close error: {exc}")
            self.session_recorder = None
        if self.mic_probe is not None:
            self.mic_probe.close()
            self.mic_probe = None
        if self.subtitle_writer is not None:
            try:
                self.subtitle_writer.close()
            except Exception as exc:  # noqa: BLE001
                print(f"[subtitle] close error: {exc}")
            self.subtitle_writer = None

    def process_audio(self, audio: np.ndarray, play: bool = True) -> TurnResult | None:
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        if audio.size < int(config.MIN_SPEECH_SEC * config.SAMPLE_RATE):
            print("（太短，已忽略）")
            return None

        t0 = time.perf_counter()
        asr = self.asr.transcribe(audio)
        if not asr.text:
            print("（未识别到有效文本）")
            return None
        print(f"[ASR {asr.ms:.0f}ms] {asr.text}")

        mt = self.translator.translate(asr.text)
        print(f"[MT  {mt.ms:.0f}ms] {mt.src_lang}->{mt.tgt_lang}: {mt.text}")

        tts_ms = 0.0
        if play and self.tts and mt.text:
            syn, _dur = self.tts.speak(mt.text, mt.tgt_lang, save_wav=False)
            tts_ms = syn.ms
            print(f"[TTS {tts_ms:.0f}ms] voice={syn.voice}")

        e2e = (time.perf_counter() - t0) * 1000
        print(f"[E2E {e2e:.0f}ms]")
        return TurnResult(
            source=asr.text,
            translated=mt.text,
            src_lang=mt.src_lang,
            tgt_lang=mt.tgt_lang,
            asr_ms=asr.ms,
            mt_ms=mt.ms,
            tts_ms=tts_ms,
            e2e_ms=e2e,
        )

    def run_file(self, path: str, play: bool = True) -> list[TurnResult]:
        self.wait_all_ready(timeout=120.0)
        self._wait_tts_preload()
        audio = load_wav(path)
        segs = segment_audio(audio)
        segs_audio = [s.audio for s in segs] if segs else [audio]
        results: list[TurnResult] = []
        for i, seg in enumerate(segs_audio, 1):
            print(f"\n--- 片段 {i}/{len(segs_audio)} ---")
            r = self.process_audio(seg, play=play)
            if r:
                results.append(r)
        return results

    def run_ptt(self) -> None:
        self._wait_tts_preload()
        print("半双工 PTT：每轮录音，说完按 Enter；Ctrl+C 退出")
        while True:
            try:
                audio = record_until_enter()
            except KeyboardInterrupt:
                print("\n退出")
                break
            print("\n--- 处理本句 ---")
            self.process_audio(audio, play=True)

    def run_vad(self) -> None:
        print(
            f"双轨实机 VAD：partial={config.PARTIAL_INTERVAL_SEC}s，"
            f"静音={config.VAD_SILENCE_SEC}s，句尾整句 MT（中途不译）；Ctrl+C 退出"
        )
        from .denoise import MicDenoiser

        mic = MicStream()
        denoise = MicDenoiser()
        aec = None
        if bool(getattr(config, "MIC_AEC_ENABLED", False)):
            from .aec import SoftwareAec

            aec = SoftwareAec(
                sample_rate=config.SAMPLE_RATE,
                filter_len=int(getattr(config, "MIC_AEC_FILTER_LEN", 512)),
                mu=float(getattr(config, "MIC_AEC_MU", 0.35)),
            )
            if self.tts is not None:
                self.tts.on_playback_pcm = aec.feed_reference
            self._emit_ready("aec", "ready")
        engine = DualTrackEngine(
            self.asr,
            self.translator,
            self.tts,
            play=self.tts is not None,
            force_src_lang="zh",
            label="mic",
        )
        if hasattr(engine.tts_q, "set_mute_cb"):
            engine.tts_q.set_mute_cb(mic.mute)
        self._tts_q = engine.tts_q
        self._active_mute_cb = mic.mute
        self._attach_engine(engine)
        mic.start()
        try:
            for chunk in mic.chunks():
                # 会后录音：降噪前原麦块
                if self.session_recorder is not None:
                    self.session_recorder.write_chunk(chunk)
                if aec is not None:
                    chunk = aec.process_mic(chunk)
                chunk = denoise.process(chunk)
                if chunk.size == 0:
                    continue
                finished = engine.feed_chunk(
                    chunk,
                    mute_cb=mic.mute,
                    allow_async_partial=True,
                )
                if finished is not None:
                    _post_utt_echo_pad(mic.mute, mic.drain)
        except KeyboardInterrupt:
            print("\n退出")
        finally:
            self._tts_q = None
            self._active_mute_cb = None
            if self.tts is not None and aec is not None:
                self.tts.on_playback_pcm = None
            mic.stop()
            engine.close()

    def run_loopback(self) -> None:
        """仅对端→我：WASAPI 环回（预期英文）→ 中文 TTS。"""
        devices = list_loopback_devices()
        print(
            "环回对端→我：系统播放声 → ASR → en→zh → 中文播报；Ctrl+C 退出\n"
            f"  可选环回: {devices or ['(无)']}\n"
            "  注意：TTS 若与环回同设备会自听；已独立启用 LOOPBACK_MUTE_ON_TTS。"
        )
        lb = LoopbackStream()
        # 复用同一份只读 ASR 模型权重（解码状态按句隔离），省 ~500MB RAM 与二次冷启动
        engine = DualTrackEngine(
            self.asr,
            self.translator,
            self.tts,
            play=self.tts is not None,
            force_src_lang="en",
            label="loopback",
        )
        if hasattr(engine.tts_q, "set_loopback_mute_cb"):
            engine.tts_q.set_loopback_mute_cb(lb.mute)
        self._tts_q = engine.tts_q
        self._active_mute_cb = lb.mute if config.LOOPBACK_MUTE_ON_TTS else None
        self._attach_engine(engine)
        lb.start()
        try:
            for chunk in lb.chunks():
                finished = engine.feed_chunk(
                    chunk,
                    mute_cb=None,
                    allow_async_partial=True,
                )
                if finished is not None and config.LOOPBACK_MUTE_ON_TTS:
                    _post_utt_echo_pad(lb.mute, lb.drain)
        except KeyboardInterrupt:
            print("\n退出")
        finally:
            self._tts_q = None
            self._active_mute_cb = None
            lb.stop()
            engine.close()

    def run_duplex(self, tts_route: str = "both") -> None:
        """麦（zh→en）+ 环回（en→zh）并行线程。tts_route: both | peer_only | off。"""
        devices = list_loopback_devices()
        route = (tts_route or "both").strip().lower()
        print(
            f"BabelLive 双通道（tts_route={route}）：麦 zh→en + 环回 en→zh；Ctrl+C 退出\n"
            f"  环回设备候选: {devices or ['(无)']}\n"
            "  提示：无虚拟声卡时建议 --tts-route peer_only，避免自身英文 TTS 回灌环回。"
        )
        from .denoise import MicDenoiser

        mic = MicStream()
        lb = LoopbackStream()
        denoise = MicDenoiser()
        aec = None
        if bool(getattr(config, "MIC_AEC_ENABLED", False)):
            from .aec import SoftwareAec

            aec = SoftwareAec(
                sample_rate=config.SAMPLE_RATE,
                filter_len=int(getattr(config, "MIC_AEC_FILTER_LEN", 512)),
                mu=float(getattr(config, "MIC_AEC_MU", 0.35)),
            )
            # 仅在显式分离 TTS 输出设备时才额外挂载 TTS 参考，防止与 loopback 重复灌入造成漂移
            if self.tts is not None and str(getattr(config, "TTS_OUTPUT_DEVICE_NAME", "") or "").strip():
                self.tts.on_playback_pcm = aec.feed_reference
            self._emit_ready("aec", "ready")
        play_mic = (self.tts is not None) and (route == "both")
        play_lb = (self.tts is not None) and (route in ("both", "peer_only"))
        # 复用 self.asr 权重，消除二次同步加载（节省 ~500MB RAM）
        eng_mic = DualTrackEngine(
            self.asr,
            self.translator,
            self.tts,
            play=play_mic,
            force_src_lang="zh",
            label="mic",
        )
        eng_lb = DualTrackEngine(
            self.asr,
            self.translator,
            self.tts,
            play=play_lb,
            force_src_lang="en",
            label="loopback",
        )
        from .tts_queue import RefCountedMute

        mic_mute_rc = RefCountedMute(mic.mute)
        lb_mute_rc = RefCountedMute(lb.mute)
        eng_mic.tts_q.channel = "mic"
        eng_lb.tts_q.channel = "loopback"

        def _mic_mute_for_mic(m: bool) -> None:
            mic_mute_rc.acquire("mic") if m else mic_mute_rc.release("mic")

        def _mic_mute_for_lb(m: bool) -> None:
            mic_mute_rc.acquire("loopback") if m else mic_mute_rc.release("loopback")

        def _lb_mute_for_mic(m: bool) -> None:
            lb_mute_rc.acquire("mic") if m else lb_mute_rc.release("mic")

        def _lb_mute_for_lb(m: bool) -> None:
            lb_mute_rc.acquire("loopback") if m else lb_mute_rc.release("loopback")

        if hasattr(eng_mic.tts_q, "set_mute_cb"):
            eng_mic.tts_q.set_mute_cb(_mic_mute_for_mic)
        if hasattr(eng_lb.tts_q, "set_mute_cb") and play_lb:
            eng_lb.tts_q.set_mute_cb(_mic_mute_for_lb)
        if hasattr(eng_mic.tts_q, "set_loopback_mute_cb"):
            eng_mic.tts_q.set_loopback_mute_cb(_lb_mute_for_mic)
        if hasattr(eng_lb.tts_q, "set_loopback_mute_cb"):
            eng_lb.tts_q.set_loopback_mute_cb(_lb_mute_for_lb)
        self._attach_engine(eng_mic)
        self._attach_engine(eng_lb)
        stop = threading.Event()

        def _mute_both(muted: bool) -> None:
            mic_mute_rc.acquire("post_pad") if muted else mic_mute_rc.release("post_pad")
            if config.LOOPBACK_MUTE_ON_TTS:
                lb_mute_rc.acquire("post_pad") if muted else lb_mute_rc.release("post_pad")

        def _mute_copilot(muted: bool) -> None:
            mic_mute_rc.acquire("copilot") if muted else mic_mute_rc.release("copilot")
            if config.LOOPBACK_MUTE_ON_TTS:
                lb_mute_rc.acquire("copilot") if muted else lb_mute_rc.release("copilot")

        self._tts_q = (
            eng_mic.tts_q
            if eng_mic.tts_q.enabled
            else (eng_lb.tts_q if eng_lb.tts_q.enabled else None)
        )
        self._active_mute_cb = _mute_copilot

        def _run_mic() -> None:
            try:
                for chunk in mic.chunks():
                    if stop.is_set():
                        break
                    if self.session_recorder is not None:
                        self.session_recorder.write_chunk(chunk)
                    if aec is not None:
                        chunk = aec.process_mic(chunk)
                    chunk = denoise.process(chunk)
                    if chunk.size == 0:
                        continue
                    finished = eng_mic.feed_chunk(
                        chunk, mute_cb=_mic_mute_for_mic, allow_async_partial=True
                    )
                    if finished is not None:
                        _post_utt_echo_pad(
                            _mute_both, mic.drain, lb.drain
                        )
            except Exception as exc:  # noqa: BLE001
                print(f"[mic thread] {exc}")

        def _run_lb() -> None:
            try:
                for chunk in lb.chunks():
                    if stop.is_set():
                        break
                    if self.session_recorder is not None and hasattr(
                        self.session_recorder, "write_peer_chunk"
                    ):
                        self.session_recorder.write_peer_chunk(chunk)
                    if aec is not None:
                        aec.feed_reference(chunk, config.SAMPLE_RATE)
                    finished = eng_lb.feed_chunk(
                        chunk,
                        mute_cb=_mic_mute_for_lb if play_lb else None,
                        allow_async_partial=True,
                    )
                    if finished is not None and config.LOOPBACK_MUTE_ON_TTS:
                        _post_utt_echo_pad(
                            _mute_both, mic.drain, lb.drain
                        )
            except Exception as exc:  # noqa: BLE001
                print(f"[loopback thread] {exc}")

        mic.start()
        lb.start()
        t_mic = threading.Thread(target=_run_mic, daemon=True)
        t_lb = threading.Thread(target=_run_lb, daemon=True)
        t_mic.start()
        t_lb.start()
        try:
            while t_mic.is_alive() or t_lb.is_alive():
                t_mic.join(timeout=0.5)
                t_lb.join(timeout=0.5)
        except KeyboardInterrupt:
            print("\n退出")
        finally:
            self._tts_q = None
            self._active_mute_cb = None
            stop.set()
            mic.stop()
            lb.stop()
            t_mic.join(timeout=2.0)
            t_lb.join(timeout=2.0)
            if self.tts is not None and aec is not None:
                self.tts.on_playback_pcm = None
            eng_mic.close()
            eng_lb.close()

    def run_dualsim(self, path: str, play: bool = False) -> list:
        """离线双轨仿真：将 wav 分块喂入（无麦）。"""
        self.wait_all_ready(timeout=120.0)
        self._wait_tts_preload()
        audio = load_wav(path)
        block = int(config.SAMPLE_RATE * 0.1)
        chunks = [
            audio[i : i + block] for i in range(0, len(audio), block) if audio[i : i + block].size
        ]
        print(
            f"双轨仿真：{path}，{len(chunks)} 个 100ms 块，"
            f"partial={config.PARTIAL_INTERVAL_SEC}s play={play}"
        )
        engine = DualTrackEngine(self.asr, self.translator, self.tts, play=play)
        self._attach_engine(engine)
        return engine.run_on_chunks(iter(chunks), mute_cb=None, async_partial=False)
