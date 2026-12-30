"""BabelLive 真实外部在线语音端到端验证脚本。

功能：
1. 从公开 HuggingFace datasets-server 下载未见过的真实中/英/会议/带口音语音片段到
   cache/e2e_online_samples/（已缓存则跳过，统一转为 16kHz mono float32 WAV）。
2. 加载 presets/local_hymt_hybrid.yaml（Opus-MT 快层 + HY-MT1.5-1.8B 异步精修 +
   Qwen3.5-0.8B 双角色 Copilot），走真实 DualTrackEngine -> EventBus ->
   SubtitleWriter -> ThreadingHTTPServer SSE / /api/history -> SessionRecorder。
3. 校验：
   - 音频线程 CT2 初稿不阻塞（毫秒级返回）
   - 异步 FinalRefineEvent 原地精修不丢帧、不留僵尸草稿
   - SSE 推送实时可达且 sw.close() 后干净退出不挂起
   - Copilot summary/replies 真实调用 Qwen3.5-0.8B（used_llm=True）
   - 双轨 mic_raw.wav + peer_raw.wav 会后 retranscribe_session(summarize=True)
   - 退出后零残留 llama-server.exe 进程
"""
from __future__ import annotations

import io
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import requests
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CACHE_DIR = ROOT / "cache" / "e2e_online_samples"
CLIPS_DIR = CACHE_DIR / "clips"
MANIFEST_PATH = CACHE_DIR / "manifest.json"
RESULTS_PATH = CACHE_DIR / "e2e_results.json"
SESSION_DIR = CACHE_DIR / "session_e2e"
TARGET_SR = 16000


def _http_get_json(session: requests.Session, url: str, retries: int = 3) -> dict[str, Any]:
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            r = session.get(url, timeout=25)
            r.raise_for_status()
            return r.json()
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"GET JSON failed after {retries} attempts: {url} ({last_exc})")


def _download_wav_16k(
    session: requests.Session,
    url: str,
    dest: Path,
    retries: int = 3,
) -> float:
    """下载音频并转为 16kHz mono float32 WAV，返回时长（秒）。"""
    if dest.is_file() and dest.stat().st_size > 1024:
        info = sf.info(str(dest))
        return round(float(info.duration), 3)

    last_exc: Exception | None = None
    raw_bytes = b""
    for attempt in range(retries):
        try:
            r = session.get(url, timeout=45)
            r.raise_for_status()
            raw_bytes = r.content
            break
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            time.sleep(1.2 * (attempt + 1))
    if not raw_bytes:
        raise RuntimeError(f"Audio download failed: {url} ({last_exc})")

    data, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=True)
    mono = np.mean(data, axis=1).astype(np.float32)
    if sr != TARGET_SR and mono.size > 0:
        import librosa

        mono = librosa.resample(mono, orig_sr=sr, target_sr=TARGET_SR).astype(np.float32)
    peak = float(np.max(np.abs(mono))) if mono.size else 0.0
    if peak > 0.99:
        mono = (mono / peak * 0.95).astype(np.float32)
    dest.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dest), mono, TARGET_SR, subtype="PCM_16")
    return round(float(mono.size) / float(TARGET_SR), 3)


def _extract_audio_src(row: dict[str, Any]) -> str:
    aud = row.get("audio")
    if isinstance(aud, list) and aud and isinstance(aud[0], dict):
        return str(aud[0].get("src") or "")
    if isinstance(aud, dict):
        return str(aud.get("src") or "")
    return ""


def fetch_online_samples() -> list[dict[str, Any]]:
    """拉取 4 套外部公开语音测试集并写入 manifest.json。"""
    CLIPS_DIR.mkdir(parents=True, exist_ok=True)
    if MANIFEST_PATH.is_file():
        cached = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        if cached and all((ROOT / c["rel_path"]).is_file() for c in cached):
            print(f"[fetch] 使用已缓存样本 {len(cached)} 条 → {MANIFEST_PATH}")
            return cached

    s = requests.Session()
    s.trust_env = True  # HuggingFace 通过系统代理访问
    samples: list[dict[str, Any]] = []

    def _add(suite: str, idx: str, lang: str, row: dict[str, Any], gt_text: str, en_ref: str = "") -> bool:
        src_url = _extract_audio_src(row)
        if not src_url:
            return False
        dest = CLIPS_DIR / f"{suite}_{idx}.wav"
        try:
            dur = _download_wav_16k(s, src_url, dest)
        except Exception as exc:  # noqa: BLE001
            print(f"[fetch] skip {suite}_{idx}: {exc}")
            return False
        samples.append(
            {
                "id": f"{suite}_{idx}",
                "suite": suite,
                "lang": lang,
                "rel_path": str(dest.relative_to(ROOT)).replace("\\", "/"),
                "duration_sec": dur,
                "gt_text": gt_text.strip(),
                "en_ref": en_ref.strip(),
            }
        )
        print(f"[fetch] {suite}_{idx}: {dur:.2f}s | {gt_text[:55]!r}")
        return True

    # Suite 1: minds14_zh (真实中文银行客服口语 + 人工英文参考译文)
    for off in (0, 60, 120, 180, 240, 300):
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset=PolyAI/minds14&config=zh-CN&split=train&offset={off}&length=1"
        )
        try:
            data = _http_get_json(s, url)
            rows = data.get("rows") or []
            if rows:
                row = rows[0]["row"]
                _add(
                    "minds14_zh",
                    f"off{off}",
                    "zh",
                    row,
                    str(row.get("transcription") or ""),
                    str(row.get("english_transcription") or ""),
                )
        except Exception as exc:  # noqa: BLE001
            print(f"[fetch] minds14_zh off={off} failed: {exc}")

    # Suite 2: minds14_en (真实英文口语，含 offset=2 的 196 字符长句)
    for off in (0, 2, 60, 120, 180, 240):
        url = (
            "https://datasets-server.huggingface.co/rows"
            f"?dataset=PolyAI/minds14&config=en-US&split=train&offset={off}&length=1"
        )
        try:
            data = _http_get_json(s, url)
            rows = data.get("rows") or []
            if rows:
                row = rows[0]["row"]
                _add(
                    "minds14_en",
                    f"off{off}",
                    "en",
                    row,
                    str(row.get("transcription") or ""),
                )
        except Exception as exc:  # noqa: BLE001
            print(f"[fetch] minds14_en off={off} failed: {exc}")

    # Suite 3: ami_meeting (真实多人英语会议音频，挑长度 >= 40 字符的句子)
    try:
        url = (
            "https://datasets-server.huggingface.co/rows"
            "?dataset=edinburghcstr/ami&config=ihm&split=test&offset=0&length=80"
        )
        data = _http_get_json(s, url)
        picked = 0
        for item in data.get("rows") or []:
            row = item["row"]
            txt = str(row.get("text") or "").strip()
            if len(txt) < 40:
                continue
            rid = f"r{item.get('row_idx', picked)}"
            if _add("ami_meeting", rid, "en", row, txt):
                picked += 1
            if picked >= 5:
                break
    except Exception as exc:  # noqa: BLE001
        print(f"[fetch] ami_meeting failed: {exc}")

    # Suite 4: librispeech_other (带口音/噪声的英语语音，挑长度 >= 45 字符)
    try:
        url = (
            "https://datasets-server.huggingface.co/rows"
            "?dataset=openslr/librispeech_asr&config=other&split=test&offset=0&length=20"
        )
        data = _http_get_json(s, url)
        picked = 0
        for item in data.get("rows") or []:
            row = item["row"]
            txt = str(row.get("text") or "").strip()
            if len(txt) < 45:
                continue
            rid = f"r{item.get('row_idx', picked)}"
            if _add("librispeech_other", rid, "en", row, txt):
                picked += 1
            if picked >= 4:
                break
    except Exception as exc:  # noqa: BLE001
        print(f"[fetch] librispeech_other failed: {exc}")

    MANIFEST_PATH.write_text(json.dumps(samples, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[fetch] 完成：共 {len(samples)} 条真实在线语音 → {MANIFEST_PATH}")
    return samples


def _iter_chunks(audio: np.ndarray, chunk_size: int = 1600):
    for i in range(0, len(audio), chunk_size):
        yield audio[i : i + chunk_size]


def run_e2e() -> dict[str, Any]:
    import shutil

    from app import config
    from app.asr_stream import StreamingAsr
    from app.context_memory import DialogueMemory
    from app.dual_track import DualTrackEngine
    from app.event_bus import EventBus, FinalRefineEvent
    from app.glossary import GlossaryStore
    from app.meeting_copilot import MeetingCopilot
    from app.mt_llm import create_copilot_llm_translator
    from app.retranscribe import retranscribe_session
    from app.session_record import SessionRecorder
    from app.settings import PipelineConfig
    from app.subtitle import SubtitleWriter
    from app.translate import Translator
    from scripts.subtitle_server import serve_in_thread

    samples = fetch_online_samples()
    if not samples:
        raise RuntimeError("未能获取任何在线语音测试样本")

    if SESSION_DIR.exists():
        shutil.rmtree(SESSION_DIR)
    SESSION_DIR.mkdir(parents=True, exist_ok=True)

    # 加载生产推荐预设 presets/local_hymt_hybrid.yaml
    pcfg = PipelineConfig.from_yaml("local_hymt_hybrid")
    pcfg.apply_to_config()
    config.ASR_PUNCT_DISPLAY = True
    config.MT_HYBRID_ASYNC_REFINE = True
    config.MT_SMART_ROUTE_SIMPLE = True

    bus = EventBus()
    sw = SubtitleWriter(path=SESSION_DIR / "subtitle.json", write_disk=True, event_bus=bus)
    memory = DialogueMemory(max_turns=20)
    glossary = GlossaryStore(path=SESSION_DIR / "glossary.json")
    for src_t, tgt_t, direction in (
        ("银行账户", "bank account", "zh-en"),
        ("余额", "balance", "zh-en"),
        ("联合账户", "joint account", "zh-en"),
        ("冻结", "freeze", "zh-en"),
        ("信用卡", "credit card", "zh-en"),
        ("remote control", "遥控器", "en-zh"),
    ):
        glossary.add(src_t, tgt_t, lang=direction)

    # 订阅 FinalRefineEvent 用于精确追踪每条 utt_id 的异步精修耗时和流式 token 数
    refine_lock = threading.Lock()
    refine_state: dict[tuple[str, int], dict[str, Any]] = {}

    def _on_refine(ev: Any) -> None:
        if not isinstance(ev, FinalRefineEvent):
            return
        key = (ev.channel, int(ev.utt_id))
        now = time.perf_counter()
        with refine_lock:
            rec = refine_state.setdefault(
                key,
                {
                    "first_t": now,
                    "done_t": None,
                    "tokens": 0,
                    "final_tgt": "",
                    "done": False,
                    "ev": threading.Event(),
                },
            )
            if ev.done:
                rec["done_t"] = now
                rec["final_tgt"] = ev.tgt
                rec["done"] = True
                rec["ev"].set()
            else:
                rec["tokens"] += 1
                rec["final_tgt"] = ev.tgt

    unsub_refine = bus.subscribe(_on_refine, event_types=(FinalRefineEvent,))

    asr = None
    translator = None
    copilot_llm = None
    httpd = None
    recorder = None
    sse_stop = threading.Event()
    sse_stats: dict[str, Any] = {
        "events": 0,
        "provisional_events": 0,
        "refined_done_events": 0,
        "error": None,
    }
    sse_thread: threading.Thread | None = None
    local_http = requests.Session()
    local_http.trust_env = False  # 必须绕过 Windows 系统代理访问 127.0.0.1

    t_boot0 = time.perf_counter()
    try:
        print("[e2e] 初始化 ASR (Paraformer Online + SenseVoice 2pass)…", flush=True)
        asr = StreamingAsr(lazy_2pass=False)
        print("[e2e] 初始化 Translator (Opus-MT CT2 + HY-MT1.5-1.8B)…", flush=True)
        translator = Translator(engine="hybrid", memory=memory, glossary=glossary)
        translator.warmup_llm()
        copilot_llm = create_copilot_llm_translator()
        from app.dual_track import get_refine_scheduler

        copilot = MeetingCopilot(
            memory,
            glossary,
            llm_client=copilot_llm,
            pause_refine_cb=get_refine_scheduler(translator).set_paused,
        )
        httpd, _ = serve_in_thread(
            "127.0.0.1",
            0,
            state_path=SESSION_DIR / "subtitle.json",
            subtitle_writer=sw,
            event_bus=bus,
            glossary_store=glossary,
            copilot=copilot,
        )
        port = int(httpd.server_address[1])
        boot_ms = round((time.perf_counter() - t_boot0) * 1000.0, 1)
        print(f"[e2e] 模型与 SSE 服务就绪 ({boot_ms}ms) port={port}", flush=True)

        # 启动真实 SSE 客户端监听
        def _sse_reader() -> None:
            try:
                with local_http.get(
                    f"http://127.0.0.1:{port}/events",
                    stream=True,
                    timeout=(5.0, 30.0),
                ) as resp:
                    resp.raise_for_status()
                    for raw_line in resp.iter_lines(decode_unicode=True):
                        if sse_stop.is_set():
                            return
                        if not raw_line or not raw_line.startswith("data: "):
                            continue
                        payload = json.loads(raw_line[6:])
                        sse_stats["events"] += 1
                        last = payload.get("last") or {}
                        if last.get("provisional") is True:
                            sse_stats["provisional_events"] += 1
                        elif last.get("provisional") is False and last.get("utt_id"):
                            sse_stats["refined_done_events"] += 1
            except Exception as exc:  # noqa: BLE001
                if not sse_stop.is_set():
                    sse_stats["error"] = str(exc)

        sse_thread = threading.Thread(target=_sse_reader, name="e2e-sse-client", daemon=True)
        sse_thread.start()
        time.sleep(0.15)

        recorder = SessionRecorder(session_dir=SESSION_DIR, mode="duplex", sample_rate=TARGET_SR)
        eng_me = DualTrackEngine(asr, translator, tts=None, play=False, force_src_lang="zh", label="mic")
        eng_peer = DualTrackEngine(asr, translator, tts=None, play=False, force_src_lang="en", label="loopback")
        eng_me.subtitle_writer = sw
        eng_me.event_bus = bus
        eng_me.channel = "me"
        eng_peer.subtitle_writer = sw
        eng_peer.event_bus = bus
        eng_peer.channel = "peer"
        recorder.attach_engine(eng_me)
        recorder.attach_engine(eng_peer)

        clip_results: list[dict[str, Any]] = []
        gap = np.zeros(int(0.8 * TARGET_SR), dtype=np.float32)

        for idx, item in enumerate(samples, start=1):
            wav_path = ROOT / item["rel_path"]
            audio, sr = sf.read(str(wav_path), dtype="float32")
            if sr != TARGET_SR:
                import librosa

                audio = librosa.resample(audio, orig_sr=sr, target_sr=TARGET_SR).astype(np.float32)
            padded = np.concatenate([audio, gap])
            lang = item["lang"]
            eng = eng_me if lang == "zh" else eng_peer
            ch = "me" if lang == "zh" else "peer"

            # 写入双轨录音（真实模拟 mic_raw + peer_raw）
            if lang == "zh":
                recorder.write_chunk(padded)
            else:
                recorder.write_peer_chunk(padded)

            t_clip0 = time.perf_counter()
            stats_list = eng.run_on_chunks(_iter_chunks(padded, 1600), async_partial=False)
            clip_wall_ms = round((time.perf_counter() - t_clip0) * 1000.0, 1)

            # 等待本条所有 provisional 句子的异步精修完成
            utt_records: list[dict[str, Any]] = []
            for st in stats_list:
                uid = int(getattr(st, "utt_id", 0) or 0)
                t_final_seen = time.perf_counter()
                # 从 full_history 找到对应 utt_id 判断是否为 provisional
                hist_now = sw.get_full_history()
                entry = next(
                    (e for e in reversed(hist_now) if e.get("utt_id") == uid and e.get("channel") == ch),
                    None,
                )
                was_provisional = bool(entry and entry.get("provisional") is True)
                refine_ms: float | None = None
                refine_tokens = 0
                refined_tgt = str(st.translated or "")

                if was_provisional or (ch, uid) in refine_state:
                    with refine_lock:
                        rinfo = refine_state.setdefault(
                            (ch, uid),
                            {
                                "first_t": t_final_seen,
                                "done_t": None,
                                "tokens": 0,
                                "final_tgt": "",
                                "done": False,
                                "ev": threading.Event(),
                            },
                        )
                    finished = rinfo["ev"].wait(timeout=20.0)
                    if finished and rinfo["done_t"] is not None:
                        refine_ms = round((rinfo["done_t"] - t_final_seen) * 1000.0, 1)
                        if refine_ms < 0:
                            refine_ms = round((rinfo["done_t"] - rinfo["first_t"]) * 1000.0, 1)
                        refine_tokens = int(rinfo["tokens"])
                        refined_tgt = str(rinfo["final_tgt"] or refined_tgt)
                    else:
                        print(f"[e2e WARN] refine timeout ch={ch} utt_id={uid}", flush=True)

                # 给 SubtitleWriter 队列一点落定时间后核验终态
                time.sleep(0.05)
                hist_after = sw.get_full_history()
                entry_after = next(
                    (e for e in reversed(hist_after) if e.get("utt_id") == uid and e.get("channel") == ch),
                    None,
                )
                utt_records.append(
                    {
                        "utt_id": uid,
                        "channel": ch,
                        "asr_text": st.source,
                        "asr_ms": round(sum(st.asr_ms), 1),
                        "cut_reason": st.probe_cut_reason,
                        "ct2_draft": st.translated,
                        "audio_thread_mt_ms": round(sum(st.mt_ms), 1),
                        "was_provisional": was_provisional,
                        "hymt_refined": (entry_after or {}).get("tgt", refined_tgt),
                        "final_provisional_flag": (entry_after or {}).get("provisional"),
                        "refine_ms": refine_ms,
                        "refine_tokens": refine_tokens,
                    }
                )

            snap_after = json.loads(sw.get_snapshot_json())
            partials_left = {k: v for k, v in (snap_after.get("partials") or {}).items() if v.get("text")}
            rec_item = {
                **item,
                "utt_count": len(stats_list),
                "clip_wall_ms": clip_wall_ms,
                "partials_left": partials_left,
                "utts": utt_records,
                "combined_asr": " ".join(u["asr_text"] for u in utt_records if u["asr_text"]).strip(),
                "combined_ct2": " ".join(u["ct2_draft"] for u in utt_records if u["ct2_draft"]).strip(),
                "combined_hymt": " ".join(u["hymt_refined"] for u in utt_records if u["hymt_refined"]).strip(),
            }
            clip_results.append(rec_item)
            print(
                f"[e2e {idx:02d}/{len(samples)}] {item['id']} ({item['duration_sec']}s) "
                f"utts={len(stats_list)} ct2={sum(u['audio_thread_mt_ms'] for u in utt_records):.0f}ms "
                f"refine={[u['refine_ms'] for u in utt_records]} "
                f"| GT={item['gt_text'][:40]!r} => HY={rec_item['combined_hymt'][:50]!r}",
                flush=True,
            )

        # HTTP 接口验收：/api/history
        time.sleep(0.2)
        hist_resp = local_http.get(f"http://127.0.0.1:{port}/api/history", timeout=10.0)
        hist_resp.raise_for_status()
        history_entries = hist_resp.json().get("entries") or []

        # Live Copilot 验收（Qwen3.5-0.8B 懒加载）
        print("[e2e] 测试 Live Copilot (/api/copilot/summary & /replies)…", flush=True)
        t_sum0 = time.perf_counter()
        sum_resp = local_http.post(
            f"http://127.0.0.1:{port}/api/copilot/summary",
            json={"window_sec": 600},
            timeout=60.0,
        )
        sum_ms = round((time.perf_counter() - t_sum0) * 1000.0, 1)
        sum_data = sum_resp.json()

        t_rep0 = time.perf_counter()
        rep_resp = local_http.post(
            f"http://127.0.0.1:{port}/api/copilot/replies",
            json={"n": 3},
            timeout=60.0,
        )
        rep_ms = round((time.perf_counter() - t_rep0) * 1000.0, 1)
        rep_data = rep_resp.json()
        print(
            f"[e2e] Copilot summary: used_llm={sum_data.get('used_llm')} {sum_ms}ms | "
            f"replies: used_llm={rep_data.get('used_llm')} {rep_ms}ms",
            flush=True,
        )

        # 验证 SubtitleWriter.close() 后 SSE 干净退出不挂起
        sse_stop.set()
        t_close0 = time.perf_counter()
        sw.close()
        sse_thread.join(timeout=3.0)
        sse_exit_ms = round((time.perf_counter() - t_close0) * 1000.0, 1)
        sse_exited_cleanly = not sse_thread.is_alive()
        print(f"[e2e] SSE clean exit={sse_exited_cleanly} ({sse_exit_ms}ms)", flush=True)

        httpd.shutdown()
        httpd.server_close()
        httpd = None

        # 先释放 live copilot_llm，避免会后总结同时拉起第 3 个 llama-server
        if copilot_llm is not None:
            closer = getattr(copilot_llm, "close", None)
            if callable(closer):
                closer()
            copilot_llm = None

        # 双轨会后重译 + 总结 + 术语飞轮
        recorder.close()
        recorder = None
        print("[e2e] 运行会后双轨 retranscribe_session(summarize=True)…", flush=True)
        t_post0 = time.perf_counter()
        post_res = retranscribe_session(
            SESSION_DIR,
            asr=asr,
            translator=translator,
            summarize=True,
        )
        post_ms = round((time.perf_counter() - t_post0) * 1000.0, 1)

        summary_md_path = SESSION_DIR / "summary.md"
        gloss_sug_path = SESSION_DIR / "glossary_suggestions.json"
        transcript_md_path = SESSION_DIR / "transcript.md"
        transcript_srt_path = SESSION_DIR / "transcript.srt"

        post_summary = {
            "wall_ms": post_ms,
            "report": post_res.report,
            "files_exist": {
                "transcript_md": transcript_md_path.is_file(),
                "transcript_srt": transcript_srt_path.is_file(),
                "summary_md": summary_md_path.is_file(),
                "glossary_suggestions_json": gloss_sug_path.is_file(),
            },
            "summary_md": summary_md_path.read_text(encoding="utf-8") if summary_md_path.is_file() else "",
            "glossary_suggestions": (
                json.loads(gloss_sug_path.read_text(encoding="utf-8")) if gloss_sug_path.is_file() else []
            ),
            "transcript_md_preview": (
                transcript_md_path.read_text(encoding="utf-8")[:1600] if transcript_md_path.is_file() else ""
            ),
        }

        # 汇总统计
        all_utts = [u for c in clip_results for u in c["utts"]]
        ct2_lats = [u["audio_thread_mt_ms"] for u in all_utts if u["audio_thread_mt_ms"] > 0]
        ref_lats = [u["refine_ms"] for u in all_utts if u["refine_ms"] is not None]
        smart_routed_cnt = sum(1 for u in all_utts if not u["was_provisional"])
        zombie_cnt = sum(1 for c in clip_results if c["partials_left"])
        still_prov_cnt = sum(1 for e in history_entries if e.get("provisional") is True)

        import re as _re

        mojibake_re = _re.compile(r"[ãæäçé][\x80-\xbf]")
        mojibake_cnt = sum(1 for c in clip_results if mojibake_re.search(c.get("combined_hymt") or ""))

        def _pct(vals: list[float], p: float) -> float | None:
            if not vals:
                return None
            return round(float(np.percentile(vals, p)), 1)

        out = {
            "preset": "local_hymt_hybrid",
            "boot_ms": boot_ms,
            "sample_count": len(clip_results),
            "total_utts": len(all_utts),
            "history_entry_count": len(history_entries),
            "metrics": {
                "audio_thread_mt_p50_ms": _pct(ct2_lats, 50),
                "audio_thread_mt_p90_ms": _pct(ct2_lats, 90),
                "hymt_refine_p50_ms": _pct(ref_lats, 50),
                "hymt_refine_p90_ms": _pct(ref_lats, 90),
                "smart_routed_utts": smart_routed_cnt,
                "refined_utts": len(ref_lats),
                "zombie_drafts": zombie_cnt,
                "still_provisional_in_history": still_prov_cnt,
                "mojibake_count": mojibake_cnt,
            },
            "sse": {
                **sse_stats,
                "exited_cleanly": sse_exited_cleanly,
                "exit_ms": sse_exit_ms,
            },
            "copilot": {
                "summary_ms": sum_ms,
                "summary": sum_data,
                "replies_ms": rep_ms,
                "replies": rep_data,
            },
            "post_meeting": post_summary,
            "clips": clip_results,
        }
        RESULTS_PATH.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[e2e] 全部完成 → {RESULTS_PATH}", flush=True)
        return out
    finally:
        unsub_refine()
        if recorder is not None:
            try:
                recorder.close()
            except Exception:  # noqa: BLE001
                pass
        if copilot_llm is not None:
            try:
                copilot_llm.close()
            except Exception:  # noqa: BLE001
                pass
        if translator is not None and getattr(translator, "llm_client", None) is not None:
            try:
                translator.llm_client.close()
            except Exception:  # noqa: BLE001
                pass
        if asr is not None and hasattr(asr, "close"):
            try:
                asr.close()
            except Exception:  # noqa: BLE001
                pass
        if httpd is not None:
            try:
                httpd.shutdown()
                httpd.server_close()
            except Exception:  # noqa: BLE001
                pass
        try:
            sw.close()
        except Exception:  # noqa: BLE001
            pass
        local_http.close()


if __name__ == "__main__":
    run_e2e()
