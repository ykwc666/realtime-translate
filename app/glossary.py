"""动态热词 / 术语表管理：支持 JSON 持久化、热加载、Prompt 注入与安全后检。"""
from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path
from typing import Any

from . import config

DEFAULT_GLOSSARY_PATH = Path(config.ROOT) / "data" / "glossary.json"
_ASCII_WORD_CHAR_RE = re.compile(r"[A-Za-z0-9_]")
_STAT_THROTTLE_SEC = 1.0


def _compile_term_pattern(term: str) -> re.Pattern[str]:
    """为术语编译安全正则：起止为 ASCII 词字符时强制词边界，防止 'AI' 误命中 'said'。"""
    esc = re.escape(term)
    prefix = r"(?<![A-Za-z0-9_])" if (term and _ASCII_WORD_CHAR_RE.fullmatch(term[0])) else ""
    suffix = r"(?![A-Za-z0-9_])" if (term and _ASCII_WORD_CHAR_RE.fullmatch(term[-1])) else ""
    return re.compile(f"{prefix}{esc}{suffix}", re.IGNORECASE)


class GlossaryStore:
    """线程安全术语表存储；会中通过 HTTP API 添加后下一句即刻生效。"""

    def __init__(self, path: Path | str | None = None) -> None:
        self.path = Path(path) if path is not None else DEFAULT_GLOSSARY_PATH
        self._lock = threading.Lock()
        self._entries: list[dict[str, str]] = []
        self._compiled: list[tuple[dict[str, str], re.Pattern[str], re.Pattern[str] | None]] = []
        self._mtime: float = 0.0
        self._last_stat_ts: float = 0.0
        self.reload()

    def _rebuild_cache_unlocked(self) -> None:
        """按词条长度降序预编译正则，支持最优先最长匹配与 lang='any' 双向匹配。"""
        ordered = sorted(
            self._entries,
            key=lambda e: (max(len(e["src"]), len(e["tgt"])), len(e["src"])),
            reverse=True,
        )
        compiled: list[tuple[dict[str, str], re.Pattern[str], re.Pattern[str] | None]] = []
        for e in ordered:
            src_pat = _compile_term_pattern(e["src"])
            tgt_pat: re.Pattern[str] | None = None
            if (e.get("lang") or "any") == "any" and e["tgt"].lower() != e["src"].lower():
                tgt_pat = _compile_term_pattern(e["tgt"])
            compiled.append((e, src_pat, tgt_pat))
        self._compiled = compiled

    def _read_disk_unlocked(self) -> None:
        self._last_stat_ts = time.monotonic()
        if not self.path.is_file():
            self._entries = []
            self._compiled = []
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
            self._rebuild_cache_unlocked()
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
        self._last_stat_ts = time.monotonic()

    def _maybe_hot_reload_unlocked(self, *, force: bool = False) -> None:
        now = time.monotonic()
        if not force and (now - self._last_stat_ts) < _STAT_THROTTLE_SEC:
            return
        self._last_stat_ts = now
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
            self._maybe_hot_reload_unlocked(force=True)
            key = s.lower()
            for i, old in enumerate(self._entries):
                if old["src"].lower() == key:
                    self._entries[i] = entry
                    break
            else:
                self._entries.append(entry)
            self._rebuild_cache_unlocked()
            if persist:
                self._save_disk_unlocked()
        return dict(entry)

    def remove(self, src: str, *, persist: bool = True) -> bool:
        key = (src or "").strip().lower()
        if not key:
            return False
        with self._lock:
            self._maybe_hot_reload_unlocked(force=True)
            before = len(self._entries)
            self._entries = [e for e in self._entries if e["src"].lower() != key]
            changed = len(self._entries) != before
            if changed:
                self._rebuild_cache_unlocked()
                if persist:
                    self._save_disk_unlocked()
            return changed

    def match_relevant(
        self,
        text: str,
        *,
        direction: str | None = None,
        max_items: int = 12,
    ) -> list[dict[str, str]]:
        """筛选当前句命中的术语（按最长优先、ASCII 词边界防误伤、lang='any' 支持双向匹配）。"""
        raw = text or ""
        if not raw.strip():
            return []
        dir_norm = (direction or "").strip().lower()
        with self._lock:
            self._maybe_hot_reload_unlocked()
            hits: list[dict[str, str]] = []
            for e, src_pat, tgt_pat in self._compiled:
                el = e.get("lang") or "any"
                if dir_norm and el != "any" and el != dir_norm:
                    continue
                if src_pat.search(raw):
                    hits.append(dict(e))
                elif el == "any" and tgt_pat is not None and tgt_pat.search(raw):
                    hits.append(
                        {
                            "src": e["tgt"],
                            "tgt": e["src"],
                            "note": e.get("note", ""),
                            "lang": "any",
                        }
                    )
            hits.sort(key=lambda h: len(h["src"]), reverse=True)
            return hits[: max(0, int(max_items))]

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
        """用于 CT2 兜底路径：仅在安全词边界下替换译文中残留的术语原文，绝不破坏子串（如 said）。"""
        out = tgt_text
        if not src_text or not out:
            return out
        for e in self.match_relevant(src_text, direction=direction):
            src_term = e["src"]
            tgt_term = e["tgt"]
            if src_term.lower() == tgt_term.lower():
                continue
            src_pat = _compile_term_pattern(src_term)
            tgt_pat = _compile_term_pattern(tgt_term)
            if src_pat.search(out) and not tgt_pat.search(out):
                out = src_pat.sub(lambda _m, rep=tgt_term: rep, out)
        return out

    def known_src_keys(self) -> set[str]:
        with self._lock:
            self._maybe_hot_reload_unlocked()
            return {e["src"].lower() for e in self._entries}
