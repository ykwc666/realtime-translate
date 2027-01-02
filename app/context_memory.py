"""线程安全的双人对话上下文滑窗记忆（解决跨句指代与口语省略主语）。"""
from __future__ import annotations

import collections
import threading
import time
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Turn:
    channel: str  # me | peer
    src_lang: str
    tgt_lang: str
    src: str
    tgt: str
    ts: float = field(default_factory=time.time)
    speaker: str = ""
    turn_id: int = 0

    def role_label(self) -> str:
        if self.speaker:
            return self.speaker
        return "Me" if self.channel == "me" else "Peer"


class DialogueMemory:
    """维护最近 max_turns 轮双人对话；供 LLM 翻译与 Copilot 摘要共享。"""

    def __init__(self, max_turns: int = 5, history_cap: int = 200) -> None:
        self.max_turns = max(1, int(max_turns))
        self._turns: collections.deque[Turn] = collections.deque(
            maxlen=max(self.max_turns, int(history_cap))
        )
        self._lock = threading.Lock()
        self._total_added = 0
        self._prefix_anchor = 0
        self._next_turn_id = 0

    def add_turn(
        self,
        *,
        channel: str,
        src_lang: str,
        tgt_lang: str,
        src: str,
        tgt: str,
        ts: float | None = None,
        speaker: str = "",
        turn_id: int | None = None,
    ) -> int:
        s = (src or "").strip()
        t = (tgt or "").strip()
        if not s and not t:
            return 0
        ch = "peer" if channel == "peer" else "me"
        now_ts = time.time() if ts is None else float(ts)
        spk = str(speaker or "").strip()
        with self._lock:
            self._next_turn_id += 1
            tid = int(turn_id) if (turn_id is not None and int(turn_id) > 0) else self._next_turn_id
            if tid > self._next_turn_id:
                self._next_turn_id = tid
            turn = Turn(
                channel=ch,
                src_lang=src_lang or "zh",
                tgt_lang=tgt_lang or "en",
                src=s,
                tgt=t,
                ts=now_ts,
                speaker=spk,
                turn_id=tid,
            )
            self._turns.append(turn)
            self._total_added += 1
            return tid

    def update_turn_tgt(self, turn_id: int, new_tgt: str) -> bool:
        """按 turn_id 原地更新译文（例如后台 LLM 异步精修完成后回写上下文）。"""
        tid = int(turn_id)
        t_new = (new_tgt or "").strip()
        if tid <= 0 or not t_new:
            return False
        with self._lock:
            found = False
            updated: list[Turn] = []
            for t in self._turns:
                if t.turn_id == tid:
                    updated.append(
                        Turn(
                            channel=t.channel,
                            src_lang=t.src_lang,
                            tgt_lang=t.tgt_lang,
                            src=t.src,
                            tgt=t_new,
                            ts=t.ts,
                            speaker=t.speaker,
                            turn_id=t.turn_id,
                        )
                    )
                    found = True
                else:
                    updated.append(t)
            if found:
                self._turns.clear()
                self._turns.extend(updated)
            return found

    def recent(self, n: int | None = None) -> list[Turn]:
        k = self.max_turns if n is None else max(0, int(n))
        with self._lock:
            if k == 0:
                return []
            return list(self._turns)[-k:]

    def recent_prefix_stable(
        self,
        block_size: int | None = None,
        keep_after_compact: int = 2,
        max_total_chars: int = 1200,
    ) -> list[Turn]:
        """块淘汰追加式滑窗：在轮数与总字符预算内保持前缀字节完全一致，最大化 KV-Cache 命中率。"""
        bs = max(1, int(self.max_turns if block_size is None else block_size))
        keep = max(0, min(bs, int(keep_after_compact)))
        char_cap = max(200, int(max_total_chars))
        with self._lock:
            if not self._turns:
                return []
            base_idx = self._total_added - len(self._turns)
            rel_start = max(0, self._prefix_anchor - base_idx)
            window = list(self._turns)[rel_start:]
            total_chars = sum(min(len(t.src), 120) + min(len(t.tgt), 120) + 12 for t in window)
            if len(window) > bs or (len(window) > keep and total_chars > char_cap):
                self._prefix_anchor = max(0, self._total_added - keep)
                rel_start = max(0, self._prefix_anchor - base_idx)
                window = list(self._turns)[rel_start:]
            return window

    def since(self, window_sec: float = 120.0, now: float | None = None) -> list[Turn]:
        cutoff = (time.time() if now is None else float(now)) - max(0.0, float(window_sec))
        with self._lock:
            return [t for t in self._turns if t.ts >= cutoff]

    def format_for_prompt(self, n: int | None = None) -> str:
        turns = self.recent(n)
        if not turns:
            return ""
        lines = [f"[{t.role_label()}] {t.src} -> {t.tgt}" for t in turns]
        return "\n".join(lines)

    def rename_speaker(self, old_id: str, new_name: str) -> int:
        """把记忆中的说话人标签（如 Peer-1）追溯改名为真实姓名（如 Alex）。"""
        old = (old_id or "").strip()
        new = (new_name or "").strip()
        if not old or not new or old == new:
            return 0
        changed = 0
        with self._lock:
            updated: list[Turn] = []
            for t in self._turns:
                if t.speaker == old or (not t.speaker and old == "Peer" and t.channel == "peer"):
                    updated.append(
                        Turn(
                            channel=t.channel,
                            src_lang=t.src_lang,
                            tgt_lang=t.tgt_lang,
                            src=t.src,
                            tgt=t.tgt,
                            ts=t.ts,
                            speaker=new,
                            turn_id=t.turn_id,
                        )
                    )
                    changed += 1
                else:
                    updated.append(t)
            self._turns.clear()
            self._turns.extend(updated)
        return changed

    def clear(self) -> None:
        with self._lock:
            self._turns.clear()
            self._total_added = 0
            self._prefix_anchor = 0

    def __len__(self) -> int:
        with self._lock:
            return len(self._turns)
