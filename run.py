from __future__ import annotations

import time as _time

PROCESS_T0 = _time.perf_counter()  # 进程内最早可用时刻

import argparse
import sys

from app.config import setup_env


def _harden_stdio() -> None:
    """把 stdout/stderr 固定成 UTF-8。

    重定向到文件或管道时，Python 默认用系统 ANSI 代码页（中文 Windows = cp936）；
    输出里一旦出现 GBK 没有的字符（历史上是 `↔`）就会抛 UnicodeEncodeError，
    `run.py > out.log 2>&1`、gate 子进程、soak 采集全部在加载模型阶段直接挂掉。
    控制台交互本来走 UTF-8（PEP 528），这里统一后两边一致。
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError, OSError):
            pass


def main(argv: list[str] | None = None) -> int:
    _harden_stdio()
    setup_env()
    parser = argparse.ArgumentParser(description="BabelLive — 全本地端侧实时双语互译系统（CPU）")
    parser.add_argument(
        "--mode",
        choices=["ptt", "vad", "file", "dualsim", "loopback", "duplex"],
        default="ptt",
        help=(
            "ptt=按Enter; vad=麦→英; loopback=环回对端→中; "
            "duplex=麦+环回; file/dualsim=离线"
        ),
    )
    parser.add_argument("--file", type=str, default="", help="file/dualsim 的 wav 路径")
    parser.add_argument("--no-tts", action="store_true", help="只识别+翻译，不播报")
    parser.add_argument(
        "--list-loopback",
        action="store_true",
        help="列出 WASAPI 环回设备后退出",
    )
    parser.add_argument(
        "--list-output",
        action="store_true",
        help="列出播放设备（供 TTS_OUTPUT_DEVICE_NAME）后退出",
    )
    parser.add_argument(
        "--harvest",
        action="store_true",
        help="会话采集到 data/harvest/*.jsonl（见 app/harvest.py 契约）",
    )
    parser.add_argument(
        "--source-desc",
        type=str,
        default="",
        help="--harvest 时必填：音源描述（写入每行）",
    )
    parser.add_argument(
        "--no-record",
        action="store_true",
        help="关闭会后旁路录音（默认 vad/duplex 开启）",
    )
    parser.add_argument(
        "--post",
        type=str,
        default="",
        help="会后重译：latest 或 data/sessions/<id> 路径",
    )
    parser.add_argument(
        "--live",
        type=str,
        default="",
        help="会后对照用的 live/harvest jsonl（默认 session/live.jsonl）",
    )
    parser.add_argument(
        "--subtitle",
        action="store_true",
        help="开启双语字幕状态写盘（默认 data/live/subtitle.json）",
    )
    parser.add_argument(
        "--subtitle-path",
        type=str,
        default="",
        help="字幕 JSON 路径（配合 --subtitle；默认 data/live/subtitle.json）",
    )
    parser.add_argument(
        "--subtitle-serve",
        action="store_true",
        help="本机起字幕页 http://127.0.0.1:8765/（隐含开启 --subtitle）",
    )
    parser.add_argument(
        "--preset",
        type=str,
        default="",
        help="YAML 场景预设名或路径（如 call_low_latency / meeting_high_acc）",
    )
    parser.add_argument(
        "--no-progressive-boot",
        action="store_true",
        help="禁用渐进并行启动（恢复串行加载全部模型后才返回）",
    )
    parser.add_argument(
        "--mt-engine",
        choices=["ct2", "llm", "hybrid"],
        default="",
        help="翻译引擎: ct2=本地离线(默认), llm=上下文LLM(超时回退ct2), hybrid=ct2初稿+LLM精修",
    )
    parser.add_argument(
        "--glossary",
        type=str,
        default="",
        help="自定义动态术语表 JSON 路径（默认 data/glossary.json）",
    )
    parser.add_argument(
        "--semantic-turn",
        action="store_true",
        help="启用语义完整性端点检测（完整句 0.25s 快切，未完句防误切）",
    )
    parser.add_argument(
        "--no-stream-draft-mt",
        action="store_true",
        help="禁用说话中途的浅灰流式草稿译文",
    )
    parser.add_argument(
        "--overlay",
        action="store_true",
        help="启动原生桌面置顶透明悬浮字幕窗（隐含开启 --subtitle-serve）",
    )
    parser.add_argument(
        "--summarize",
        action="store_true",
        help="配合 --post 使用：自动生成 summary.md 与 glossary_suggestions.json",
    )
    parser.add_argument(
        "--apply-glossary",
        type=str,
        default="",
        help="将指定会话目录的 glossary_suggestions.json 合入术语表（术语飞轮）",
    )
    parser.add_argument(
        "--tts-route",
        choices=["both", "peer_only", "off"],
        default="both",
        help="duplex 播报路由: both=双路播报, peer_only=仅播对方中文译文(防回声推荐), off=纯字幕",
    )
    args = parser.parse_args(argv)

    if args.preset.strip():
        from app.settings import PipelineConfig

        preset_cfg = PipelineConfig.from_yaml(args.preset.strip())
        preset_cfg.apply_to_config()
        print(f"[preset] 已加载场景预设: {args.preset.strip()}", flush=True)
    if args.mt_engine:
        from app import config as _cfg

        _cfg.MT_ENGINE = args.mt_engine
    if args.glossary.strip():
        from pathlib import Path as _Path

        from app import config as _cfg

        _cfg.GLOSSARY_PATH = _Path(args.glossary.strip())
    if args.semantic_turn:
        from app import config as _cfg

        _cfg.ENDPOINT_SEMANTIC_ENABLED = True
    if args.no_stream_draft_mt:
        from app import config as _cfg

        _cfg.STREAM_DRAFT_MT_ENABLED = False

    if args.list_loopback:
        from app.audio_io import list_loopback_devices

        for name in list_loopback_devices():
            print(name)
        return 0
    if args.list_output:
        from app.audio_io import list_output_devices

        for idx, name, ch in list_output_devices():
            print(f"{idx}\t{ch}ch\t{name}")
        return 0

    # 术语飞轮一键合入
    if args.apply_glossary.strip():
        from app import config as _cfg
        from app.glossary import GlossaryStore
        from app.meeting_copilot import apply_glossary_suggestions

        gs = GlossaryStore(getattr(_cfg, "GLOSSARY_PATH", None))
        added = apply_glossary_suggestions(args.apply_glossary.strip(), gs)
        print(f"[glossary] 已从 {args.apply_glossary.strip()} 合入 {len(added)} 条术语")
        return 0

    # 会后重译：不占实时锁、不启麦
    if args.post.strip():
        from app.retranscribe import retranscribe_session

        retranscribe_session(
            args.post.strip(),
            live_path=args.live.strip() or None,
            summarize=bool(args.summarize),
        )
        return 0

    if args.harvest and not args.source_desc.strip():
        print("--harvest 需要 --source-desc", file=sys.stderr)
        return 2

    # 实时模式：只允许单进程
    if args.mode in ("vad", "loopback", "duplex", "ptt"):
        from app.single_instance import acquire_run_lock

        if not acquire_run_lock(args.mode):
            return 3

    harvest = None
    session_recorder = None
    memory_store = None
    meeting_agent = None
    shared_llm = None
    copilot_llm = None
    subtitle_writer = None
    subtitle_httpd = None
    pipe = None

    try:
        if args.harvest:
            from app.harvest import HarvestWriter, next_harvest_path

            harvest = HarvestWriter(
                next_harvest_path(), mode=args.mode, source_desc=args.source_desc.strip()
            )

        print("[boot] 开始导入依赖 …", flush=True)
        from app.mic_probe import MicProbe
        from app.pipeline import TranslatePipeline

        if args.mode in ("vad", "duplex", "dualsim") and not args.no_record:
            from app.session_record import SessionRecorder

            session_recorder = SessionRecorder(
                mode=args.mode,
                src_lang="zh",
                tgt_lang="en",
            )

        if args.overlay:
            args.subtitle_serve = True
        if args.subtitle_serve:
            args.subtitle = True

        from app import config as _cfg
        from app.context_memory import DialogueMemory
        from app.event_bus import EventBus
        from app.glossary import GlossaryStore
        from app.meeting_agent import ProactiveMeetingAgent
        from app.meeting_copilot import MeetingCopilot
        from app.memory_store import PersistentMemoryStore

        event_bus = EventBus()
        memory = DialogueMemory(max_turns=int(getattr(_cfg, "MT_CONTEXT_TURNS", 5)))
        glossary_store = GlossaryStore(getattr(_cfg, "GLOSSARY_PATH", None))
        memory_store = PersistentMemoryStore()
        session_tag = _time.strftime("%Y%m%d-%H%M%S")

        def _on_agent_state_change(snap: dict) -> None:
            if subtitle_writer is not None:
                acts = snap.get("action_items") or []
                open_acts = sum(1 for a in acts if a.get("status") != "done")
                terms = snap.get("pending_terms") or []
                decs = snap.get("decisions") or []
                cits = snap.get("rag_citations") or []
                subtitle_writer.set_telemetry(
                    agent_open_actions=open_acts,
                    agent_pending_terms=len(terms),
                    agent_decisions=len(decs),
                    agent_citations=len(cits),
                )

        try:
            meeting_agent = ProactiveMeetingAgent(
                session_id=session_tag,
                event_bus=event_bus,
                memory_store=memory_store,
                glossary_store=glossary_store,
                on_state_change=_on_agent_state_change,
            )
        except TypeError:
            meeting_agent = ProactiveMeetingAgent(
                session_id=session_tag,
                event_bus=event_bus,
                memory_store=memory_store,
                glossary_store=glossary_store,
            )
            if hasattr(meeting_agent, "on_state_change"):
                meeting_agent.on_state_change = _on_agent_state_change

        from app.mt_llm import create_copilot_llm_translator, create_llm_translator, is_hy_mt_model

        from pathlib import Path as _Path

        _gguf_exists = _Path(
            getattr(
                _cfg,
                "MT_LOCAL_GGUF_PATH",
                _cfg.MODELS_DIR / "llm" / "HY-MT1.5-1.8B-Q4_K_M.gguf",
            )
        ).is_file()
        _env_llm = bool(
            __import__("os").environ.get("RT_LLM_BASE_URL")
            or __import__("os").environ.get("OPENAI_BASE_URL")
        )
        if _gguf_exists or _env_llm or str(getattr(_cfg, "MT_ENGINE", "ct2")).lower() in ("llm", "hybrid"):
            shared_llm = create_llm_translator()

        _shared_name = str(
            getattr(shared_llm, "model_path", None)
            or getattr(getattr(shared_llm, "cfg", None), "model", "")
            or ""
        )
        if shared_llm is not None and not is_hy_mt_model(_shared_name):
            copilot_llm = shared_llm
        else:
            copilot_llm = create_copilot_llm_translator()

        try:
            copilot = MeetingCopilot(
                memory,
                glossary_store,
                llm_client=copilot_llm,
                memory_store=memory_store,
                session_id=session_tag,
                agent=meeting_agent,
            )
        except TypeError:
            copilot = MeetingCopilot(
                memory,
                glossary_store,
                llm_client=copilot_llm,
                memory_store=memory_store,
                session_id=session_tag,
            )

        if args.subtitle:
            from app.subtitle import DEFAULT_SUBTITLE_PATH, SubtitleWriter

            sp = args.subtitle_path.strip()
            sub_path = sp if sp else str(DEFAULT_SUBTITLE_PATH)
            subtitle_writer = SubtitleWriter(sub_path, event_bus=event_bus)
            if args.subtitle_serve:
                from scripts.subtitle_server import serve_in_thread

                def _speak_reply(text: str, lang: str = "en") -> None:
                    import threading as _th

                    def _bg() -> None:
                        if pipe is None:
                            return
                        tts_q = getattr(pipe, "_tts_q", None)
                        if tts_q is not None and getattr(tts_q, "enabled", False):
                            tts_q.submit(text, lang, utt_id=-1, seq=0, version=0)
                            return
                        if pipe.tts is not None:
                            mute_cb = getattr(pipe, "_active_mute_cb", None)
                            if callable(mute_cb):
                                try:
                                    mute_cb(True)
                                except Exception:  # noqa: BLE001
                                    pass
                            try:
                                try:
                                    pipe.tts.speak(text, lang, save_wav=False, owner="copilot")
                                except TypeError:
                                    pipe.tts.speak(text, lang, save_wav=False)
                            finally:
                                if callable(mute_cb):
                                    try:
                                        mute_cb(False)
                                    except Exception:  # noqa: BLE001
                                        pass

                    _th.Thread(target=_bg, name="copilot-speak", daemon=True).start()

                subtitle_httpd, _ = serve_in_thread(
                    state_path=subtitle_writer.path,
                    subtitle_writer=subtitle_writer,
                    event_bus=event_bus,
                    glossary_store=glossary_store,
                    copilot=copilot,
                    memory=memory,
                    memory_store=memory_store,
                    agent=meeting_agent,
                    speak_cb=_speak_reply,
                    speaker_tracker_getter=lambda: getattr(pipe, "_peer_speaker_tracker", None),
                )
                if args.overlay:
                    from app.overlay_ui import start_overlay_in_thread

                    actual_port = subtitle_httpd.server_address[1]
                    start_overlay_in_thread(f"http://127.0.0.1:{actual_port}")

        # vad：固定中→英，只预热 en。
        # ptt/file/dualsim：方向按内容检测——同步预热 en，后台预载 zh，开口前等齐，
        # 避免英文 wav 首播中文时懒加载卡 ~7s（CURSOR_PROMPT_MEASURE_PROTOCOL）。
        # loopback：对端→中只预热 zh；duplex：双语同步预热。
        tts_preload_bg_langs: tuple[str, ...] = ()
        if args.mode == "loopback":
            tts_warmup_langs: tuple[str, ...] = ("zh",)
        elif args.mode == "duplex":
            tts_warmup_langs = ("zh", "en")
        elif args.mode == "vad":
            tts_warmup_langs = ("en",)
        else:
            tts_warmup_langs = ("en",)
            tts_preload_bg_langs = ("zh",)

        pipe = TranslatePipeline(
            enable_tts=not args.no_tts,
            harvest=harvest,
            mic_probe=MicProbe(),
            session_recorder=session_recorder,
            subtitle_writer=subtitle_writer,
            process_t0=PROCESS_T0,
            tts_warmup_langs=tts_warmup_langs,
            tts_preload_bg_langs=tts_preload_bg_langs,
            event_bus=event_bus,
            progressive_boot=False if args.no_progressive_boot else None,
            memory=memory,
            glossary=glossary_store,
            llm_client=shared_llm,
            memory_store=memory_store,
        )
        # 生产接线：触发 Copilot 时自动暂停后台 Hy-MT3 精修让出 CPU 核心
        from app.dual_track import get_refine_scheduler

        copilot.pause_refine_cb = get_refine_scheduler(pipe.translator).set_paused

        if args.mode == "file":
            if not args.file:
                print("file 模式需要 --file path.wav", file=sys.stderr)
                return 2
            pipe.run_file(args.file, play=not args.no_tts)
        elif args.mode == "dualsim":
            if not args.file:
                print("dualsim 模式需要 --file path.wav", file=sys.stderr)
                return 2
            pipe.run_dualsim(args.file, play=not args.no_tts)
        elif args.mode == "vad":
            pipe.run_vad()
        elif args.mode == "loopback":
            pipe.run_loopback()
        elif args.mode == "duplex":
            pipe.run_duplex(tts_route=args.tts_route)
        else:
            pipe.run_ptt()
        return 0
    finally:
        if harvest is not None:
            try:
                harvest.close()
            except Exception:  # noqa: BLE001
                pass
        if pipe is not None:
            try:
                pipe.close()
            except Exception:  # noqa: BLE001
                pass
        else:
            if session_recorder is not None:
                try:
                    session_recorder.close()
                except Exception:  # noqa: BLE001
                    pass
            if subtitle_writer is not None:
                try:
                    subtitle_writer.close()
                except Exception:  # noqa: BLE001
                    pass
            if shared_llm is not None:
                closer = getattr(shared_llm, "close", None)
                if callable(closer):
                    try:
                        closer()
                    except Exception:  # noqa: BLE001
                        pass
        if copilot_llm is not None and copilot_llm is not shared_llm:
            closer = getattr(copilot_llm, "close", None)
            if callable(closer):
                try:
                    closer()
                except Exception:  # noqa: BLE001
                    pass
        if subtitle_httpd is not None:
            try:
                subtitle_httpd.shutdown()
            except Exception:  # noqa: BLE001
                pass
            try:
                subtitle_httpd.server_close()
            except Exception:  # noqa: BLE001
                pass
        if meeting_agent is not None:
            try:
                meeting_agent.close()
            except Exception:  # noqa: BLE001
                pass
        if memory_store is not None:
            try:
                memory_store.close()
            except Exception:  # noqa: BLE001
                pass


if __name__ == "__main__":
    raise SystemExit(main())
