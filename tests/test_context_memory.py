"""DialogueMemory sliding window, time filtering, and formatting."""
from __future__ import annotations

import time

from app.context_memory import DialogueMemory


def test_memory_window_and_format() -> None:
    mem = DialogueMemory(max_turns=2)
    mem.add_turn(channel="me", src_lang="zh", tgt_lang="en", src="第一句", tgt="First")
    mem.add_turn(channel="peer", src_lang="en", tgt_lang="zh", src="Second", tgt="第二句")
    mem.add_turn(channel="me", src_lang="zh", tgt_lang="en", src="第三句", tgt="Third")

    rec = mem.recent()
    assert len(rec) == 2
    assert rec[0].src == "Second"
    assert rec[1].src == "第三句"

    prompt = mem.format_for_prompt()
    assert "[Peer] Second -> 第二句" in prompt
    assert "[Me] 第三句 -> Third" in prompt

    assert len(mem.since(window_sec=10.0, now=time.time())) == 3
    mem.clear()
    assert len(mem) == 0
