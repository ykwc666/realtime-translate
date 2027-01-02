"""双语双通道字幕状态契约 + 内存快照 SSE 推送 + 异步无 fsync 原子写盘。

旧契约完全保留（向后兼容 data/live/subtitle.json）：
  ts           epoch 秒
  state        idle | speaking | final
  partial_zh   当前 partial（兼容字段）
  last         {zh, en, t, channel, src, tgt, src_lang, tgt_lang}
  history      [{...}, ...] 最近若干条，新的在前

新增双通道字段：
  partials     {"me": {"text", "src_lang", "draft_tgt"}, "peer": {...}}
  ready        {component: status} 渐进启动就绪状态
"""
from __future__ import annotations

import json
import os
import queue
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from . import config
from .event_bus import (
    DraftMtEvent,
    EventBus,
    FinalEvent,
    FinalRefineEvent,
    PartialEvent,
    ReadyStatusEvent,
)

DEFAULT_SUBTITLE_PATH = Path(config.ROOT) / "data" / "live" / "subtitle.json"
# 含 last 共 6 条：页面跳过 last.t 后历史最多仍显示 5 条
_HISTORY_MAX = 6
_HISTORY_DISK_MAX = 40
_SESSION_HISTORY_MAX = 5000
_IDLE_GAP_SEC = 3.0
_QUEUE_MAX = 32
_TELEMETRY_DISK_INTERVAL_SEC = 0.25  # 高频 VU/telemetry 写盘节流至 ~4Hz（SSE 仍即时推送）


def _normalize_bilingual(
    src: str,
    tgt: str,
    src_lang: str | None = None,
    tgt_lang: str | None = None,
) -> tuple[str, str, str, str]:
    """确保 zh 字段始终放中文，en 字段始终放英文（修复 duplex peer 颠倒 bug）。"""
    s_lang = (src_lang or "zh").strip().lower()
    t_lang = (tgt_lang or ("en" if s_lang == "zh" else "zh")).strip().lower()
    if s_lang == "en" and t_lang == "zh":
        return tgt, src, s_lang, t_lang
    return src, tgt, s_lang, t_lang


@dataclass
class SubtitleState:
    ts: float
    state: str  # idle | speaking | final
    partial_zh: str = ""
    last: dict[str, Any] | None = None
    history: list[dict[str, Any]] = field(default_factory=list)
    partials: dict[str, dict[str, str]] = field(default_factory=dict)
    ready: dict[str, str] = field(default_factory=dict)
    speakers: dict[str, str] = field(default_factory=dict)
    telemetry: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def render(state: dict[str, Any] | None) -> dict[str, Any]:
    """页面渲染纯函数：当前行 + 历史。

    仅 final 时跳过与 last 同 t 的条目（避免大字行双显）；
    idle/speaking 时 last 不在大字行，必须留在历史。
    """
    st = state or {}
    kind = str(st.get("state") or "idle")
    partial = str(st.get("partial_zh") or "")
    last = st.get("last")
    history = st.get("history") if isinstance(st.get("history"), list) else []

    cur_zh, cur_en = "", ""
    if kind == "speaking":
        cur_zh, cur_en = partial, ""
    elif kind == "final" and isinstance(last, dict):
        cur_zh = str(last.get("zh") or "")
        cur_en = str(last.get("en") or "")

    last_t = last.get("t") if isinstance(last, dict) else None
    skip_t = last_t if kind == "final" else None
    hist_rows: list[dict[str, Any]] = []
    for h in history:
        if not isinstance(h, dict):
            continue
        if skip_t is not None and h.get("t") == skip_t:
            continue
        hist_rows.append(h)
    hist_rows = list(reversed(hist_rows))[-(_HISTORY_MAX - 1) :]

    return {"curZh": cur_zh, "curEn": cur_en, "histRows": hist_rows}


class SubtitleWriter:
    """队列 + daemon 线程；内存快照立即可供 SSE 推送，异步写盘无 fsync 阻塞。"""

    def __init__(
        self,
        path: Path | str | None = None,
        *,
        write_disk: bool = True,
        fsync: bool = False,
        event_bus: EventBus | None = None,
    ) -> None:
        self.path = Path(path) if path is not None else DEFAULT_SUBTITLE_PATH
        self.write_disk = bool(write_disk)
        self.fsync = bool(fsync)
        if self.write_disk:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._ctrl_q: queue.Queue[tuple[int, tuple | None]] = queue.Queue()
        self._vol_lock = threading.Lock()
        self._offer_seq = 0
        self._vol_speaking: dict[str, tuple[int, tuple]] = {}
        self._vol_draft: dict[str, tuple[int, tuple]] = {}
        self._vol_refine: dict[tuple[str, int], tuple[int, tuple]] = {}
        self._wake = threading.Event()
        self._last: dict[str, Any] | None = None
        self._history: list[dict[str, Any]] = []
        self._full_history: list[dict[str, Any]] = []
        self._partials: dict[str, dict[str, str]] = {}
        self._ready_lock = threading.Lock()
        self._ready: dict[str, str] = {}
        self._speaker_aliases: dict[str, str] = {}
        self._telemetry: dict[str, Any] = {}
        self._last_disk_write_t = 0.0
        self._t_seq = 0  # 保证 final.t 唯一（页面按 t 跳过 last）
        self._closed = False
        self._snap_lock = threading.Lock()
        self._snap_cond = threading.Condition(self._snap_lock)
        self._snap_version = 0
        self._snap_json = json.dumps(
            SubtitleState(ts=time.time(), state="idle").to_dict(),
            ensure_ascii=False,
            separators=(",", ":"),
        )
        self._unsub_bus = None
        self._thread = threading.Thread(
            target=self._run, name="subtitle-writer", daemon=True
        )
        self._thread.start()
        if event_bus is not None:
            self.attach_bus(event_bus)
        self.idle()
        if self.write_disk:
            print(f"[subtitle] 写盘 → {self.path.resolve()}")

    def attach_bus(self, bus: EventBus) -> None:
        if self._unsub_bus is not None:
            self._unsub_bus()
        snap = bus.snapshot_ready()
        if snap:
            with self._ready_lock:
                self._ready.update(snap)

        def _on_event(ev: Any) -> None:
            if isinstance(ev, ReadyStatusEvent):
                self.set_ready(ev.component, ev.status)
            elif isinstance(ev, DraftMtEvent):
                self.set_draft(
                    ev.channel,
                    ev.src,
                    ev.draft_tgt,
                    ev.src_lang,
                    committed_tgt=ev.committed_tgt,
                    provisional_tgt=ev.provisional_tgt,
                )
            elif isinstance(ev, FinalRefineEvent):
                self.refine_channel(
                    ev.utt_id,
                    ev.channel,
                    ev.tgt,
                    src_lang=ev.src_lang,
                    tgt_lang=ev.tgt_lang,
                    done=ev.done,
                )

        self._unsub_bus = bus.subscribe(
            _on_event, event_types=(ReadyStatusEvent, DraftMtEvent, FinalRefineEvent)
        )

    def _offer(self, item: tuple | None) -> None:
        """无损控制队列 + 高频易失态按槽位合并（保序且终句/idle 永不被旧 partial 倒置覆盖）。"""
        with self._vol_lock:
            self._offer_seq += 1
            seq = self._offer_seq
            if item is None:
                self._ctrl_q.put((seq, None))
            else:
                kind = item[0]
                if kind in ("idle", "ready", "final_ch", "rename_speaker"):
                    if kind == "final_ch":
                        ch = str(item[1])
                        sp = self._vol_speaking.get(ch)
                        if sp is not None and sp[0] < seq:
                            self._vol_speaking.pop(ch, None)
                        dr = self._vol_draft.get(ch)
                        if dr is not None and dr[0] < seq:
                            self._vol_draft.pop(ch, None)
                    elif kind == "idle":
                        for ch_k in [k for k in self._vol_speaking if k != "__telemetry__"]:
                            if self._vol_speaking[ch_k][0] < seq:
                                self._vol_speaking.pop(ch_k, None)
                        for ch_k in list(self._vol_draft):
                            if self._vol_draft[ch_k][0] < seq:
                                self._vol_draft.pop(ch_k, None)
                    self._ctrl_q.put((seq, item))
                elif kind == "speaking_ch":
                    self._vol_speaking[str(item[1])] = (seq, item)
                elif kind == "draft_ch":
                    self._vol_draft[str(item[1])] = (seq, item)
                elif kind == "telemetry":
                    self._vol_speaking["__telemetry__"] = (seq, item)
                elif kind == "refine_ch":
                    key = (str(item[2]), int(item[1]))
                    prev = self._vol_refine.get(key)
                    # Sticky done=True：防止迟到的 done=False 覆盖已定稿的 done=True
                    if prev is not None and bool(prev[1][6]) and not bool(item[6]):
                        return
                    self._vol_refine[key] = (seq, item)
        self._wake.set()

    def speaking(self, partial_zh: str) -> None:
        self.speaking_channel("me", partial_zh, src_lang="zh")

    def speaking_channel(
        self,
        channel: str,
        text: str,
        src_lang: str = "zh",
        draft_tgt: str = "",
    ) -> None:
        ch = "peer" if channel == "peer" else "me"
        self._offer(("speaking_ch", ch, str(text or ""), src_lang, str(draft_tgt or ""), time.time()))

    def set_draft(
        self,
        channel: str,
        src: str,
        draft_tgt: str,
        src_lang: str = "zh",
        *,
        committed_tgt: str = "",
        provisional_tgt: str = "",
    ) -> None:
        ch = "peer" if channel == "peer" else "me"
        self._offer(
            (
                "draft_ch",
                ch,
                str(src or ""),
                str(draft_tgt or ""),
                src_lang,
                time.time(),
                str(committed_tgt or ""),
                str(provisional_tgt or ""),
            )
        )

    def final(self, zh: str, en: str) -> None:
        self.final_channel("me", zh, en, src_lang="zh", tgt_lang="en")

    def final_channel(
        self,
        channel: str,
        src: str,
        tgt: str,
        src_lang: str = "zh",
        tgt_lang: str = "en",
        *,
        utt_id: int = 0,
        provisional: bool = False,
        speaker: str = "",
    ) -> None:
        ch = "peer" if channel == "peer" else "me"
        self._offer(
            (
                "final_ch",
                ch,
                str(src or ""),
                str(tgt or ""),
                src_lang,
                tgt_lang,
                time.time(),
                int(utt_id or 0),
                bool(provisional),
                str(speaker or "").strip(),
            )
        )

    def refine_channel(
        self,
        utt_id: int,
        channel: str,
        tgt: str,
        *,
        src_lang: str = "zh",
        tgt_lang: str = "en",
        done: bool = True,
    ) -> None:
        ch = "peer" if channel == "peer" else "me"
        self._offer(
            (
                "refine_ch",
                int(utt_id or 0),
                ch,
                str(tgt or ""),
                src_lang,
                tgt_lang,
                bool(done),
                time.time(),
            )
        )

    def get_full_history(self) -> list[dict[str, Any]]:
        """返回完整会话历史（旧→新，供 /api/history 全文检索与完整导出）。"""
        with self._snap_lock:
            return [dict(e) for e in self._full_history]

    def rename_speaker(self, old_id: str, new_name: str) -> None:
        old = str(old_id or "").strip()
        new = str(new_name or "").strip()
        if old and new:
            self._offer(("rename_speaker", old, new, time.time()))

    def set_telemetry(self, **kwargs: Any) -> None:
        self._offer(("telemetry", dict(kwargs), time.time()))

    def set_ready(self, component: str, status: str) -> None:
        self._offer(("ready", str(component), str(status), time.time()))

    def idle(self) -> None:
        self._offer(("idle", time.time()))

    def get_snapshot_json(self) -> str:
        with self._snap_lock:
            return self._snap_json

    def get_snapshot_version(self) -> int:
        with self._snap_lock:
            return self._snap_version

    def wait_for_update(self, last_version: int, timeout: float = 15.0) -> tuple[int, str]:
        """阻塞等待新快照（供 SSE 长连接即时推送）。"""
        with self._snap_cond:
            if self._snap_version == last_version:
                self._snap_cond.wait(timeout=timeout)
            return self._snap_version, self._snap_json

    def close(self) -> None:
        if self._unsub_bus is not None:
            try:
                self._unsub_bus()
            except Exception:  # noqa: BLE001
                pass
            self._unsub_bus = None
        self.idle()
        self._offer(None)
        self._thread.join(timeout=5.0)
        with self._snap_cond:
            self._closed = True
            self._snap_cond.notify_all()

    def _publish_state(self, st: SubtitleState, *, force_disk: bool = True) -> None:
        raw = json.dumps(st.to_dict(), ensure_ascii=False, separators=(",", ":"))
        with self._snap_cond:
            self._snap_json = raw
            self._snap_version += 1
            self._snap_cond.notify_all()
        if self.write_disk:
            now = time.monotonic()
            if force_disk or (now - self._last_disk_write_t) >= _TELEMETRY_DISK_INTERVAL_SEC:
                self._atomic_write(raw)
                self._last_disk_write_t = now

    def _ready_snapshot(self) -> dict[str, str]:
        with self._ready_lock:
            return dict(self._ready)

    def _active_partial_text(self) -> str:
        me = self._partials.get("me")
        if me and me.get("text"):
            return me["text"]
        peer = self._partials.get("peer")
        if peer and peer.get("text"):
            return peer["text"]
        return ""

    def _emit_idle(self, ts: float) -> None:
        self._partials.clear()
        st = SubtitleState(
            ts=ts,
            state="idle",
            partial_zh="",
            last=self._last,
            history=list(self._history),
            partials={},
            ready=self._ready_snapshot(),
            speakers=dict(self._speaker_aliases),
            telemetry=dict(self._telemetry),
        )
        self._publish_state(st, force_disk=True)

    def _next_items(self) -> list[tuple | None]:
        """按到达序号保序合并控制项与高频易失项，杜绝 final/idle 后被旧 partial 倒置。"""
        tagged: list[tuple[int, tuple | None]] = []
        with self._vol_lock:
            while True:
                try:
                    tagged.append(self._ctrl_q.get_nowait())
                except queue.Empty:
                    break
            if self._vol_speaking:
                tagged.extend(self._vol_speaking.values())
                self._vol_speaking.clear()
            if self._vol_draft:
                tagged.extend(self._vol_draft.values())
                self._vol_draft.clear()
            if self._vol_refine:
                tagged.extend(self._vol_refine.values())
                self._vol_refine.clear()
        if len(tagged) > 1:
            tagged.sort(key=lambda pair: pair[0])
        return [item for _seq, item in tagged]

    def _run(self) -> None:
        idle_deadline: float | None = None
        cur_state = "idle"
        stopped = False
        while not stopped:
            try:
                batch = self._next_items()
                if not batch:
                    timeout: float | None = None
                    if idle_deadline is not None:
                        timeout = max(0.0, idle_deadline - time.time())
                    signaled = self._wake.wait(timeout=timeout)
                    self._wake.clear()
                    if not signaled and idle_deadline is not None and time.time() >= idle_deadline:
                        cur_state = "idle"
                        self._emit_idle(time.time())
                        idle_deadline = None
                        continue
                    batch = self._next_items()
                    if not batch:
                        continue
                else:
                    self._wake.clear()

                for item in batch:
                    if item is None:
                        stopped = True
                        break
                    try:
                        cur_state, idle_deadline = self._apply_item(item, cur_state, idle_deadline)
                    except Exception as exc:  # noqa: BLE001
                        print(f"[subtitle] apply_item error: {exc}")
            except Exception as exc:  # noqa: BLE001
                print(f"[subtitle] writer loop error: {exc}")
                time.sleep(0.05)

    def _apply_item(
        self,
        item: tuple,
        cur_state: str,
        idle_deadline: float | None,
    ) -> tuple[str, float | None]:
        kind = item[0]
        if kind == "idle":
            idle_deadline = None
            cur_state = "idle"
            self._emit_idle(float(item[1]))
        elif kind == "telemetry":
            patch, ts = item[1], float(item[2])
            self._telemetry.update(patch)
            st = SubtitleState(
                ts=ts,
                state=cur_state,
                partial_zh=self._active_partial_text() if cur_state == "speaking" else "",
                last=self._last,
                history=list(self._history),
                partials={k: dict(v) for k, v in self._partials.items()},
                ready=self._ready_snapshot(),
                speakers=dict(self._speaker_aliases),
                telemetry=dict(self._telemetry),
            )
            self._publish_state(st, force_disk=False)
        elif kind == "rename_speaker":
            old_id, new_name, ts = str(item[1]), str(item[2]), float(item[3])
            self._speaker_aliases[old_id] = new_name
            for e in self._history:
                if e.get("speaker") == old_id or e.get("speaker_raw") == old_id:
                    e.setdefault("speaker_raw", old_id)
                    e["speaker"] = new_name
            if self._last and (self._last.get("speaker") == old_id or self._last.get("speaker_raw") == old_id):
                self._last.setdefault("speaker_raw", old_id)
                self._last["speaker"] = new_name
            with self._snap_lock:
                for e in self._full_history:
                    if e.get("speaker") == old_id or e.get("speaker_raw") == old_id:
                        e.setdefault("speaker_raw", old_id)
                        e["speaker"] = new_name
            st = SubtitleState(
                ts=ts,
                state=cur_state,
                partial_zh=self._active_partial_text() if cur_state == "speaking" else "",
                last=self._last,
                history=list(self._history),
                partials={k: dict(v) for k, v in self._partials.items()},
                ready=self._ready_snapshot(),
                speakers=dict(self._speaker_aliases),
                telemetry=dict(self._telemetry),
            )
            self._publish_state(st, force_disk=True)
        elif kind == "ready":
            _comp, _st, ts = item[1], item[2], float(item[3])
            with self._ready_lock:
                self._ready[_comp] = _st
                ready_snap = dict(self._ready)
            st = SubtitleState(
                ts=ts,
                state=cur_state,
                partial_zh=self._active_partial_text() if cur_state == "speaking" else "",
                last=self._last,
                history=list(self._history),
                partials={k: dict(v) for k, v in self._partials.items()},
                ready=ready_snap,
                speakers=dict(self._speaker_aliases),
                telemetry=dict(self._telemetry),
            )
            self._publish_state(st, force_disk=True)
        elif kind == "speaking_ch":
            ch, text, src_lang, draft_tgt, ts = item[1], item[2], item[3], item[4], float(item[5])
            idle_deadline = None
            cur_state = "speaking"
            prev = self._partials.get(ch) or {}
            kept_draft = draft_tgt if draft_tgt else (prev.get("draft_tgt") or "")
            p_obj: dict[str, str] = {
                "text": text,
                "src_lang": src_lang,
                "draft_tgt": kept_draft,
            }
            # 保留 LocalAgreement-2 锁定前缀与未定尾部，绝不被后续 ASR partial 擦除！
            if not draft_tgt:
                if prev.get("committed_tgt"):
                    p_obj["committed_tgt"] = prev["committed_tgt"]
                if prev.get("provisional_tgt"):
                    p_obj["provisional_tgt"] = prev["provisional_tgt"]
            self._partials[ch] = p_obj
            st = SubtitleState(
                ts=ts,
                state="speaking",
                partial_zh=self._active_partial_text(),
                last=self._last,
                history=list(self._history),
                partials={k: dict(v) for k, v in self._partials.items()},
                ready=self._ready_snapshot(),
                speakers=dict(self._speaker_aliases),
                telemetry=dict(self._telemetry),
            )
            self._publish_state(st, force_disk=True)
        elif kind == "draft_ch":
            ch, src, draft_tgt, src_lang, ts = item[1], item[2], item[3], item[4], float(item[5])
            committed_tgt = str(item[6]) if len(item) > 6 else ""
            provisional_tgt = str(item[7]) if len(item) > 7 else ""
            cur = self._partials.get(ch) or {"text": src, "src_lang": src_lang, "draft_tgt": ""}
            if not cur.get("text"):
                cur["text"] = src
            cur["draft_tgt"] = draft_tgt
            cur["src_lang"] = src_lang
            if committed_tgt or provisional_tgt:
                cur["committed_tgt"] = committed_tgt
                cur["provisional_tgt"] = provisional_tgt
            self._partials[ch] = cur
            cur_state = "speaking"
            st = SubtitleState(
                ts=ts,
                state="speaking",
                partial_zh=self._active_partial_text(),
                last=self._last,
                history=list(self._history),
                partials={k: dict(v) for k, v in self._partials.items()},
                ready=self._ready_snapshot(),
                speakers=dict(self._speaker_aliases),
                telemetry=dict(self._telemetry),
            )
            self._publish_state(st, force_disk=True)
        elif kind == "final_ch":
            ch, src, tgt, src_lang, tgt_lang, ts = (
                item[1],
                item[2],
                item[3],
                item[4],
                item[5],
                float(item[6]),
            )
            utt_id = int(item[7]) if len(item) > 7 else 0
            provisional = bool(item[8]) if len(item) > 8 else False
            speaker_raw = str(item[9]).strip() if len(item) > 9 else ""
            speaker_disp = self._speaker_aliases.get(speaker_raw, speaker_raw) if speaker_raw else ""
            self._t_seq += 1
            ts = ts + self._t_seq * 1e-6
            zh, en, s_lang, t_lang = _normalize_bilingual(src, tgt, src_lang, tgt_lang)
            entry = {
                "zh": zh,
                "en": en,
                "t": ts,
                "channel": ch,
                "src": src,
                "tgt": tgt,
                "src_lang": s_lang,
                "tgt_lang": t_lang,
            }
            if utt_id:
                entry["utt_id"] = utt_id
            if provisional:
                entry["provisional"] = True
            if speaker_disp:
                entry["speaker"] = speaker_disp
                entry["speaker_raw"] = speaker_raw
            self._partials.pop(ch, None)
            self._last = entry
            self._history = [entry, *self._history][:_HISTORY_DISK_MAX]
            with self._snap_lock:
                self._full_history.append(dict(entry))
                if len(self._full_history) > _SESSION_HISTORY_MAX:
                    self._full_history = self._full_history[-_SESSION_HISTORY_MAX:]
            cur_state = "final"
            st = SubtitleState(
                ts=ts,
                state="final",
                partial_zh="",
                last=self._last,
                history=list(self._history),
                partials={k: dict(v) for k, v in self._partials.items()},
                ready=self._ready_snapshot(),
                speakers=dict(self._speaker_aliases),
                telemetry=dict(self._telemetry),
            )
            self._publish_state(st, force_disk=True)
            idle_deadline = time.time() + _IDLE_GAP_SEC
        elif kind == "refine_ch":
            utt_id, ch, new_tgt, src_lang, tgt_lang, done, ts = (
                int(item[1]),
                item[2],
                item[3],
                item[4],
                item[5],
                bool(item[6]),
                float(item[7]),
            )
            updated = False

            def _patch_entry(e: dict[str, Any]) -> None:
                src_e = str(e.get("src") or "")
                zh, en, s_lang, t_lang = _normalize_bilingual(src_e, new_tgt, src_lang, tgt_lang)
                e["tgt"] = new_tgt
                e["zh"] = zh
                e["en"] = en
                e["src_lang"] = s_lang
                e["tgt_lang"] = t_lang
                e["provisional"] = not done

            for e in self._history:
                if e.get("utt_id") == utt_id and e.get("channel") == ch:
                    _patch_entry(e)
                    updated = True
                    break
            if self._last is not None and self._last.get("utt_id") == utt_id and self._last.get("channel") == ch:
                _patch_entry(self._last)
                updated = True
            with self._snap_lock:
                for e in reversed(self._full_history):
                    if e.get("utt_id") == utt_id and e.get("channel") == ch:
                        _patch_entry(e)
                        break
            if updated:
                st = SubtitleState(
                    ts=ts,
                    state=cur_state,
                    partial_zh=self._active_partial_text() if cur_state == "speaking" else "",
                    last=self._last,
                    history=list(self._history),
                    partials={k: dict(v) for k, v in self._partials.items()},
                    ready=self._ready_snapshot(),
                    speakers=dict(self._speaker_aliases),
                    telemetry=dict(self._telemetry),
                )
                self._publish_state(st, force_disk=True)
        return cur_state, idle_deadline

    def _atomic_write(self, raw: str) -> None:
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        try:
            with tmp.open("w", encoding="utf-8") as f:
                f.write(raw)
                f.flush()
                if self.fsync:
                    os.fsync(f.fileno())
            try:
                os.replace(tmp, self.path)
            except PermissionError:
                time.sleep(0.02)
                os.replace(tmp, self.path)
        except OSError as exc:
            print(f"[subtitle] write failed: {exc}")
            try:
                if tmp.exists():
                    tmp.unlink()
            except OSError:
                pass
