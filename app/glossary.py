"""动态热词 / 术语表管理：支持 JSON 持久化、热加载、Prompt 注入与安全后检。"""
from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Any

from . import config

DEFAULT_GLOSSARY_PATH = Path(config.ROOT) / "data" / "glossary.json"


class GlossaryStore:
    """线程安全术语表存储；会中通过 HTTP API 添加后下一句即刻生效。"""

    def __init__(self, path: Path | str | None = None) -> None:
        self.path = Path(path) if path is not None else DEFAULT_GLOSSARY_PATH
        self._lock = threading.Lock()
        self._entries: list[dict[str, str]] = []
        self._mtime: float = 0.0
        self.reload()

    def _read_disk_unlocked(self) -> None:
        if not self.path.is_file():
            self._entries = []
            self._mtime = 0.0
            return
        try:
            st = self.path.stat()
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                items = raw.get("entries") or []
            elif isinstance(raw, list):
                items = raw
            else:
                items = []
            cleaned: list[dict[str, str]] = []
            for it in items:
                if not isinstance(it, dict):
                    continue
                src = str(it.get("src") or "").strip()
                tgt = str(it.get("tgt") or "").strip()
                if not src or not tgt:
                    continue
                cleaned.append(
                    {
                        "src": src,
                        "tgt": tgt,
                        "note": str(it.get("note") or "").strip(),
                        "lang": str(it.get("lang") or "any").strip().lower(),
                    }
                )
            self._entries = cleaned
            self._mtime = st.st_mtime
        except Exception as exc:  # noqa: BLE001
            print(f"[glossary] 读取失败 {self.path}: {exc}")

    def _save_disk_unlocked(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"entries": self._entries}
        raw = json.dumps(payload, ensure_ascii=False, indent=2)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(raw, encoding="utf-8")
        tmp.replace(self.path)
        try:
            self._mtime = self.path.stat().st_mtime
        except OSError:
            pass

    def _maybe_hot_reload_unlocked(self) -> None:
        if not self.path.is_file():
            return
        try:
            mt = self.path.stat().st_mtime
            if mt != self._mtime:
                self._read_disk_unlocked()
        except OSError:
            pass

    def reload(self) -> None:
        with self._lock:
            self._read_disk_unlocked()

    def list_entries(self) -> list[dict[str, str]]:
        with self._lock:
            self._maybe_hot_reload_unlocked()
            return [dict(e) for e in self._entries]

    def add(
        self,
        src: str,
        tgt: str,
        *,
        note: str = "",
        lang: str = "any",
        persist: bool = True,
    ) -> dict[str, str]:
        s = (src or "").strip()
        t = (tgt or "").strip()
        if not s or not t:
            raise ValueError("src 和 tgt 均不能为空")
        entry = {
            "src": s,
            "tgt": t,
            "note": (note or "").strip(),
            "lang": (lang or "any").strip().lower(),
        }
        with self._lock:
            self._maybe_hot_reload_unlocked()
            key = s.lower()
            for i, old in enumerate(self._entries):
                if old["src"].lower() == key:
                    self._entries[i] = entry
                    break
            else:
                self._entries.append(entry)
            if persist:
                self._save_disk_unlocked()
        return dict(entry)

    def remove(self, src: str, *, persist: bool = True) -> bool:
        key = (src or "").strip().lower()
        if not key:
            return False
        with self._lock:
            self._maybe_hot_reload_unlocked()
            before = len(self._entries)
            self._entries = [e for e in self._entries if e["src"].lower() != key]
            changed = len(self._entries) != before
            if changed and persist:
                self._save_disk_unlocked()
            return changed

    def match_relevant(
        self,
        text: str,
        *,
        direction: str | None = None,
        max_items: int = 12,
    ) -> list[dict[str, str]]:
        """筛选当前句命中的术语，纯 ASCII 术语启用词边界匹配防止 'ai' 误命中 'said'。"""
        import re

        hay = (text or "").lower()
        if not hay:
            return []
        dir_norm = (direction or "").strip().lower()
        with self._lock:
            self._maybe_hot_reload_unlocked()
            hits: list[dict[str, str]] = []
            for e in self._entries:
                el = e.get("lang") or "any"
                if dir_norm and el != "any" and el != dir_norm:
                    continue
                term_low = e["src"].lower()
                if term_low.isascii() and re.fullmatch(r"[a-z0-9][a-z0-9_\-\s]*[a-z0-9]?", term_low):
                    matched = bool(re.search(rf"(?<![a-z0-9_]){re.escape(term_low)}(?![a-z0-9_])", hay))
                else:
                    matched = term_low in hay
                if matched:
                    hits.append(dict(e))
                    if len(hits) >= max_items:
                        break
            return hits

    def format_for_prompt(
        self,
        text: str,
        *,
        direction: str | None = None,
        max_items: int = 12,
    ) -> str:
        hits = self.match_relevant(text, direction=direction, max_items=max_items)
        if not hits:
            return ""
        lines: list[str] = []
        for h in hits:
            note = f" ({h['note']})" if h.get("note") else ""
            lines.append(f"- {h['src']} => {h['tgt']}{note}")
        return "\n".join(lines)

    def apply_exact_hints(self, src_text: str, tgt_text: str, *, direction: str | None = None) -> str:
        """用于 CT2 兜底路径：仅当原文含 ASCII 术语/专词且译文缺失时做安全替换检查。"""
        out = tgt_text
        if not src_text or not out:
            return out
        for e in self.match_relevant(src_text, direction=direction):
            src_term = e["src"]
            tgt_term = e["tgt"]
            if src_term.lower() in out.lower() and tgt_term.lower() not in out.lower():
                out = re.sub(re.escape(src_term), tgt_term, out, flags=re.IGNORECASE)
        return out

    def known_src_keys(self) -> set[str]:
        with self._lock:
            self._maybe_hot_reload_unlocked()
            return {e["src"].lower() for e in self._entries}
