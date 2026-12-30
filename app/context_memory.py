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

    def role_label(self) -> str:
        return "Me" if self.channel == "me" else "Peer"


class DialogueMemory:
    """维护最近 max_turns 轮双人对话；供 LLM 翻译与 Copilot 摘要共享。"""

    def __init__(self, max_turns: int = 5, history_cap: int = 200) -> None:
        self.max_turns = max(1, int(max_turns))
        self._turns: collections.deque[Turn] = collections.deque(
            maxlen=max(self.max_turns, int(history_cap))
        )
        self._lock = threading.Lock()

    def add_turn(
        self,
        *,
        channel: str,
        src_lang: str,
        tgt_lang: str,
        src: str,
        tgt: str,
        ts: float | None = None,
    ) -> None:
        s = (src or "").strip()
        t = (tgt or "").strip()
        if not s and not t:
            return
        ch = "peer" if channel == "peer" else "me"
        turn = Turn(
            channel=ch,
            src_lang=src_lang or "zh",
            tgt_lang=tgt_lang or "en",
            src=s,
            tgt=t,
            ts=time.time() if ts is None else float(ts),
        )
        with self._lock:
            self._turns.append(turn)

    def recent(self, n: int | None = None) -> list[Turn]:
        k = self.max_turns if n is None else max(0, int(n))
        with self._lock:
            if k == 0:
                return []
            return list(self._turns)[-k:]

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

    def clear(self) -> None:
        with self._lock:
            self._turns.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._turns)
