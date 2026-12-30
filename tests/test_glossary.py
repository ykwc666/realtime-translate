"""GlossaryStore CRUD, persistence, relevance matching, and hot reload."""
from __future__ import annotations

from pathlib import Path

from app.glossary import GlossaryStore


def test_glossary_crud_and_match(tmp_path: Path) -> None:
    path = tmp_path / "glossary.json"
    gs = GlossaryStore(path)
    gs.add("尾延迟", "tail latency", note="perf metric", lang="zh-en")
    gs.add("QPS", "QPS", lang="any")
    assert path.is_file()

    # 新实例从磁盘加载
    gs2 = GlossaryStore(path)
    assert len(gs2.list_entries()) == 2
    hits = gs2.match_relevant("我们要看尾延迟指标", direction="zh-en")
    assert len(hits) == 1
    assert hits[0]["tgt"] == "tail latency"

    prompt_block = gs2.format_for_prompt("请看尾延迟和 QPS", direction="zh-en")
    assert "尾延迟 => tail latency" in prompt_block
    assert "QPS => QPS" in prompt_block

    assert gs2.remove("QPS") is True
    assert gs2.remove("nonexistent") is False
    assert len(gs2.list_entries()) == 1
