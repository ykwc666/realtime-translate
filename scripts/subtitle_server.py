"""本机双语双通道字幕与控制服务（标准库 ThreadingHTTPServer，零外部依赖）。

  GET  /                    双人对话气泡 UI（SSE 实时推流 + 就绪灯 + 搜索/导出 + 术语/Copilot 抽屉）
  GET  /events              Server-Sent Events 实时推送（<5ms，替代 150ms 文件轮询）
  GET  /state               当前字幕状态 JSON（优先直读内存快照）
  GET  /api/devices         枚举麦克风 / WASAPI 环回 / 播放设备
  GET  /api/glossary        列出术语表（Milestone 3 注入 GlossaryStore）
  POST /api/glossary        新增/更新术语
  DELETE /api/glossary      删除术语
  POST /api/copilot/summary 总结最近 2 分钟对话（Milestone 5 注入 MeetingCopilot）
  POST /api/copilot/replies 生成 3 条英文回复建议
  POST /api/copilot/speak   可选 TTS 播报选中的回复
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.subtitle import DEFAULT_SUBTITLE_PATH  # noqa: E402

_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>BabelLive — 实时双语对话字幕</title>
<style>
  :root {
    color-scheme: dark;
    --bg: #0c0f14;
    --surface: #151a22;
    --me-bg: #1b324d;
    --peer-bg: #1e2430;
    --accent: #4fa3ff;
    --ok: #34d399;
    --warn: #fbbf24;
    --err: #f87171;
    --muted: #8b95a5;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0; height: 100%;
    overflow: hidden;
    background: var(--bg);
    color: #f3f4f6;
    font-family: "Microsoft YaHei", "PingFang SC", "Noto Sans SC", sans-serif;
  }
  .layout { display: flex; flex-direction: column; height: 100%; }
  .topbar {
    display: flex; align-items: center; justify-content: space-between;
    gap: 12px; padding: 8px 16px;
    background: var(--surface);
    border-bottom: 1px solid #242b38;
    font-size: 12px;
    flex-shrink: 0;
  }
  .pills { display: flex; gap: 6px; flex-wrap: wrap; align-items: center; }
  .pill {
    padding: 2px 8px; border-radius: 999px;
    background: #232a36; color: var(--muted);
    display: inline-flex; align-items: center; gap: 5px;
  }
  .dot { width: 7px; height: 7px; border-radius: 50%; background: #555; }
  .pill.ready .dot { background: var(--ok); }
  .pill.loading .dot { background: var(--warn); }
  .pill.error .dot { background: var(--err); }
  .tools { display: flex; gap: 6px; align-items: center; }
  .tools input {
    background: #0f131a; border: 1px solid #2c3444; border-radius: 6px;
    color: #e5e7eb; padding: 4px 8px; font-size: 12px; width: 140px;
  }
  .btn {
    background: #232a36; border: 1px solid #30394b; border-radius: 6px;
    color: #e5e7eb; padding: 4px 10px; font-size: 12px; cursor: pointer;
  }
  .btn:hover { background: #2c3545; }
  .btn.active { border-color: var(--accent); color: var(--accent); }
  .main { display: flex; flex: 1; min-height: 0; }
  .feed {
    flex: 1; overflow-y: auto; padding: 18px 22px 24px;
    display: flex; flex-direction: column; gap: 12px;
  }
  .bubble {
    max-width: 78%; padding: 10px 14px; border-radius: 14px;
    display: flex; flex-direction: column; gap: 4px;
    line-height: 1.4;
    border: 1px solid transparent;
  }
  .bubble.me { align-self: flex-end; background: var(--me-bg); border-bottom-right-radius: 4px; }
  .bubble.peer { align-self: flex-start; background: var(--peer-bg); border-bottom-left-radius: 4px; }
  .bubble.live { border-style: dashed; border-color: #3a465c; opacity: 0.9; }
  .meta { font-size: 11px; color: var(--muted); display: flex; gap: 8px; }
  .src { font-size: clamp(18px, 2.2vw, 28px); font-weight: 600; word-break: break-word; }
  .tgt { font-size: clamp(16px, 1.9vw, 24px); color: #dbeafe; word-break: break-word; }
  .live .src { color: #b6c0cf; font-weight: 500; }
  .draft { font-style: italic; color: #93c5fd; opacity: 0.85; font-size: clamp(14px, 1.6vw, 20px); }
  .drawer {
    width: 310px; background: var(--surface); border-left: 1px solid #242b38;
    padding: 12px; overflow-y: auto; display: none; flex-direction: column; gap: 10px;
    font-size: 13px;
  }
  .drawer.open { display: flex; }
  .drawer h3 { margin: 0 0 6px; font-size: 14px; }
  .card { background: #0f131a; border: 1px solid #252d3c; border-radius: 8px; padding: 8px; }
  .row-form { display: flex; flex-direction: column; gap: 6px; }
  .row-form input {
    background: #141922; border: 1px solid #2c3444; border-radius: 6px;
    color: #f3f4f6; padding: 5px 8px; font-size: 12px;
  }
  .term-item {
    display: flex; justify-content: space-between; align-items: center;
    padding: 4px 0; border-bottom: 1px solid #1f2633; font-size: 12px;
  }
</style>
</head>
<body>
<div class="layout">
  <div class="topbar">
    <div class="pills" id="pills">
      <span class="pill" data-c="conn"><span class="dot"></span>连接中</span>
    </div>
    <div class="tools">
      <input id="search" placeholder="搜索字幕…" />
      <button class="btn" id="btnPause">暂停滚动</button>
      <button class="btn" id="btnExport">导出</button>
      <button class="btn" id="btnGlossary">术语表</button>
      <button class="btn" id="btnCopilot">Copilot</button>
    </div>
  </div>
  <div class="main">
    <div class="feed" id="feed"></div>
    <div class="drawer" id="drawerGlossary">
      <h3>动态术语表（即时生效）</h3>
      <div class="card row-form">
        <input id="gSrc" placeholder="原词（如 延迟 / QPS）" />
        <input id="gTgt" placeholder="译词（如 latency）" />
        <button class="btn" id="gAdd">添加术语</button>
      </div>
      <div id="gList" class="card">加载中…</div>
    </div>
    <div class="drawer" id="drawerCopilot">
      <h3>会中实时 Copilot</h3>
      <div style="display:flex;gap:6px;">
        <button class="btn" id="cSummary" style="flex:1;">总结 2 分钟</button>
        <button class="btn" id="cReplies" style="flex:1;">3 条回复建议</button>
      </div>
      <div id="cOut" class="card" style="white-space:pre-wrap;line-height:1.5;">点击上方按钮生成摘要或回复建议。</div>
    </div>
  </div>
</div>
<script>
(function () {
  var feed = document.getElementById("feed");
  var pills = document.getElementById("pills");
  var searchEl = document.getElementById("search");
  var btnPause = document.getElementById("btnPause");
  var paused = false;
  var lastState = null;
  var connState = "loading";

  function esc(s) {
    return String(s == null ? "" : s)
      .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  function renderPills(ready) {
    var order = ["asr_online", "asr_2pass", "mt", "llm", "tts", "punct", "aec"];
    var labels = { asr_online: "ASR", asr_2pass: "2pass", mt: "MT", llm: "LLM", tts: "TTS", punct: "标点", aec: "AEC" };
    var html = '<span class="pill ' + connState + '"><span class="dot"></span>' +
      (connState === "ready" ? "BabelLive · SSE" : "BabelLive · 轮询") + "</span>";
    ready = ready || {};
    order.forEach(function (k) {
      if (!(k in ready)) return;
      var st = ready[k];
      html += '<span class="pill ' + esc(st) + '"><span class="dot"></span>' +
        esc(labels[k] || k) + ":" + esc(st) + "</span>";
    });
    pills.innerHTML = html;
  }

  function apply(st) {
    lastState = st || {};
    renderPills(lastState.ready);
    var q = (searchEl.value || "").trim().toLowerCase();
    var hist = Array.isArray(lastState.history) ? lastState.history.slice().reverse() : [];
    var html = "";
    hist.forEach(function (h) {
      if (!h) return;
      var ch = h.channel === "peer" ? "peer" : "me";
      var src = h.src != null ? h.src : (h.zh || "");
      var tgt = h.tgt != null ? h.tgt : (h.en || "");
      if (q && (src + " " + tgt).toLowerCase().indexOf(q) < 0) return;
      html += '<div class="bubble ' + ch + '">' +
        '<div class="meta"><span>' + (ch === "peer" ? "对方" : "我") + "</span></div>" +
        '<div class="src">' + esc(src) + "</div>" +
        (tgt ? '<div class="tgt">' + esc(tgt) + "</div>" : "") +
        "</div>";
    });
    var partials = lastState.partials || {};
    ["peer", "me"].forEach(function (ch) {
      var p = partials[ch];
      if (!p || !p.text) return;
      html += '<div class="bubble ' + ch + ' live">' +
        '<div class="meta"><span>' + (ch === "peer" ? "对方 · 正在说" : "我 · 正在说") + "</span></div>" +
        '<div class="src">' + esc(p.text) + "</div>" +
        (p.draft_tgt ? '<div class="draft">' + esc(p.draft_tgt) + "</div>" : "") +
        "</div>";
    });
    feed.innerHTML = html;
    if (!paused) feed.scrollTop = feed.scrollHeight;
  }

  btnPause.onclick = function () {
    paused = !paused;
    btnPause.classList.toggle("active", paused);
    btnPause.textContent = paused ? "继续滚动" : "暂停滚动";
  };
  searchEl.oninput = function () {
    var q = (searchEl.value || "").trim().toLowerCase();
    if (!q) { if (lastState) apply(lastState); return; }
    fetch("/api/history", { cache: "no-store" }).then(function (r) { return r.json(); }).then(function (d) {
      var rows = (d.entries || []).filter(function (h) {
        return ((h.src || h.zh || "") + " " + (h.tgt || h.en || "")).toLowerCase().indexOf(q) >= 0;
      });
      var html = rows.map(function (h) {
        var ch = h.channel === "peer" ? "peer" : "me";
        return '<div class="bubble ' + ch + '"><div class="meta"><span>' +
          (ch === "peer" ? "对方" : "我") + '</span></div><div class="src">' +
          esc(h.src || h.zh || "") + '</div><div class="tgt">' + esc(h.tgt || h.en || "") + '</div></div>';
      }).join("");
      feed.innerHTML = html || '<div style="color:#8b95a5;">未找到匹配字幕</div>';
    }).catch(function () {});
  };
  document.getElementById("btnExport").onclick = function () {
    fetch("/api/history", { cache: "no-store" }).then(function (r) { return r.json(); }).then(function (d) {
      var items = d.entries || [];
      var lines = items.map(function (h) {
        var who = h.channel === "peer" ? "[对方]" : "[我]";
        return who + " " + (h.src || h.zh || "") + "\n  " + (h.tgt || h.en || "");
      });
      var blob = new Blob([lines.join("\n\n")], { type: "text/plain;charset=utf-8" });
      var a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = "babellive-transcript.txt";
      a.click();
    }).catch(function () {});
  };

  function toggleDrawer(id, onOpen) {
    var el = document.getElementById(id);
    var other = id === "drawerGlossary" ? "drawerCopilot" : "drawerGlossary";
    document.getElementById(other).classList.remove("open");
    var open = el.classList.toggle("open");
    if (open && onOpen) onOpen();
  }
  function loadGlossary() {
    fetch("/api/glossary").then(function (r) { return r.json(); }).then(function (d) {
      var list = document.getElementById("gList");
      var items = d.entries || [];
      if (!items.length) { list.textContent = "暂无术语。"; return; }
      list.innerHTML = items.map(function (it) {
        return '<div class="term-item"><span>' + esc(it.src) + " → " + esc(it.tgt) +
          '</span><button class="btn" data-del="' + esc(it.src) + '">删</button></div>';
      }).join("");
      list.querySelectorAll("button[data-del]").forEach(function (b) {
        b.onclick = function () {
          fetch("/api/glossary?src=" + encodeURIComponent(b.getAttribute("data-del")), { method: "DELETE" })
            .then(loadGlossary);
        };
      });
    }).catch(function () {});
  }
  document.getElementById("btnGlossary").onclick = function () { toggleDrawer("drawerGlossary", loadGlossary); };
  document.getElementById("btnCopilot").onclick = function () { toggleDrawer("drawerCopilot"); };
  document.getElementById("gAdd").onclick = function () {
    var src = document.getElementById("gSrc").value.trim();
    var tgt = document.getElementById("gTgt").value.trim();
    if (!src || !tgt) return;
    fetch("/api/glossary", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ src: src, tgt: tgt })
    }).then(function () {
      document.getElementById("gSrc").value = "";
      document.getElementById("gTgt").value = "";
      loadGlossary();
    });
  };
  document.getElementById("cSummary").onclick = function () {
    var out = document.getElementById("cOut");
    out.textContent = "正在总结…";
    fetch("/api/copilot/summary", { method: "POST" }).then(function (r) { return r.json(); })
      .then(function (d) {
        var pts = (d.key_points || []).map(function (x) { return "• " + x; }).join("\n");
        out.textContent = (d.summary || "暂无内容") + (pts ? "\n\n要点：\n" + pts : "");
      }).catch(function () { out.textContent = "Copilot 不可用"; });
  };
  document.getElementById("cReplies").onclick = function () {
    var out = document.getElementById("cOut");
    out.textContent = "正在生成回复建议…";
    fetch("/api/copilot/replies", { method: "POST" }).then(function (r) { return r.json(); })
      .then(function (d) {
        var rs = d.replies || [];
        if (!rs.length) { out.textContent = "暂无建议"; return; }
        out.innerHTML = rs.map(function (r, idx) {
          return '<div style="margin-bottom:8px;"><b>' + esc(r.style || "reply") + '</b> ' +
            '<button class="btn" data-speak="' + idx + '" style="padding:1px 6px;font-size:11px;">播报</button><br/>' +
            esc(r.text || "") + "</div>";
        }).join("");
        out.querySelectorAll("button[data-speak]").forEach(function (b) {
          b.onclick = function () {
            var item = rs[Number(b.getAttribute("data-speak"))];
            if (!item || !item.text) return;
            fetch("/api/copilot/speak", {
              method: "POST", headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ text: item.text, lang: "en" })
            });
          };
        });
      }).catch(function () { out.textContent = "Copilot 不可用"; });
  };

  function startPoll() {
    connState = "loading";
    setInterval(function () {
      fetch("/state", { cache: "no-store" })
        .then(function (r) { return r.json(); })
        .then(apply)
        .catch(function () {});
    }, 300);
  }

  if (window.EventSource) {
    var es = new EventSource("/events");
    es.onopen = function () { connState = "ready"; if (lastState) renderPills(lastState.ready); };
    es.onmessage = function (ev) {
      connState = "ready";
      try { apply(JSON.parse(ev.data || "{}")); } catch (e) {}
    };
    es.onerror = function () {
      connState = "error";
      if (lastState) renderPills(lastState.ready);
    };
  } else {
    startPoll();
  }
  fetch("/state", { cache: "no-store" }).then(function (r) { return r.json(); }).then(apply).catch(function () {});
})();
</script>
</body>
</html>
"""


class _Handler(BaseHTTPRequestHandler):
    state_path: Path = DEFAULT_SUBTITLE_PATH
    subtitle_writer: Any = None
    event_bus: Any = None
    glossary_store: Any = None
    copilot: Any = None
    speak_cb: Any = None

    def log_message(self, fmt: str, *args) -> None:  # noqa: A003
        return

    def _send_json(self, obj: Any, status: int = 200) -> None:
        raw = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)
        body = raw.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return {}
        raw = self.rfile.read(length).decode("utf-8", errors="replace")
        return json.loads(raw) if raw.strip() else {}

    def _current_state_raw(self) -> str:
        sw = self.subtitle_writer
        if sw is not None and hasattr(sw, "get_snapshot_json"):
            return sw.get_snapshot_json()
        try:
            return self.state_path.read_text(encoding="utf-8")
        except OSError:
            return json.dumps(
                {
                    "ts": 0,
                    "state": "idle",
                    "partial_zh": "",
                    "last": None,
                    "history": [],
                    "partials": {},
                    "ready": {},
                },
                ensure_ascii=False,
            )

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        route = parsed.path
        if route in ("/", "/index.html"):
            body = _HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
            return
        if route == "/state":
            self._send_json(self._current_state_raw())
            return
        if route == "/events":
            self._serve_sse()
            return
        if route == "/api/devices":
            try:
                from app.audio_io import list_loopback_devices, list_output_devices

                outputs = [
                    {"index": idx, "name": name, "channels": ch}
                    for idx, name, ch in list_output_devices()
                ]
                loopbacks = list_loopback_devices()
            except Exception as exc:  # noqa: BLE001
                self._send_json({"error": str(exc)}, status=500)
                return
            self._send_json({"outputs": outputs, "loopbacks": loopbacks})
            return
        if route == "/api/glossary":
            gs = self.glossary_store
            entries = gs.list_entries() if gs is not None else []
            self._send_json({"entries": entries})
            return
        if route == "/api/history":
            sw = self.subtitle_writer
            entries = sw.get_full_history() if (sw is not None and hasattr(sw, "get_full_history")) else []
            self._send_json({"entries": entries})
            return
        self.send_error(404)

    def do_POST(self) -> None:  # noqa: N802
        route = urlparse(self.path).path
        if route == "/api/glossary":
            gs = self.glossary_store
            if gs is None:
                self._send_json({"error": "glossary unavailable"}, status=503)
                return
            body = self._read_json_body()
            src = str(body.get("src") or "").strip()
            tgt = str(body.get("tgt") or "").strip()
            note = str(body.get("note") or "").strip()
            lang = str(body.get("lang") or "any").strip()
            if not src or not tgt:
                self._send_json({"error": "src and tgt required"}, status=400)
                return
            entry = gs.add(src, tgt, note=note, lang=lang)
            self._send_json({"ok": True, "entry": entry})
            return
        if route == "/api/copilot/summary":
            cp = self.copilot
            if cp is None:
                self._send_json({"summary": "Copilot 未启用", "key_points": [], "open_questions": []})
                return
            body = self._read_json_body()
            window_sec = float(body.get("window_sec") or 120.0)
            self._send_json(cp.summarize_recent(window_sec=window_sec))
            return
        if route == "/api/copilot/replies":
            cp = self.copilot
            if cp is None:
                self._send_json({"replies": []})
                return
            body = self._read_json_body()
            n = int(body.get("n") or 3)
            self._send_json(cp.suggest_replies(n=n))
            return
        if route == "/api/copilot/speak":
            cb = self.speak_cb
            body = self._read_json_body()
            text = str(body.get("text") or "").strip()
            lang = str(body.get("lang") or "en").strip()
            if not text or not callable(cb):
                self._send_json({"ok": False}, status=400)
                return
            cb(text, lang)
            self._send_json({"ok": True})
            return
        self.send_error(404)

    def do_DELETE(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/api/glossary":
            gs = self.glossary_store
            if gs is None:
                self._send_json({"error": "glossary unavailable"}, status=503)
                return
            qs = parse_qs(parsed.query)
            src = (qs.get("src") or [""])[0].strip()
            if not src:
                self._send_json({"error": "src required"}, status=400)
                return
            removed = gs.remove(src)
            self._send_json({"ok": removed})
            return
        self.send_error(404)

    def _serve_sse(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "keep-alive")
        self.end_headers()

        sw = self.subtitle_writer
        last_ver = -1
        last_raw = ""
        try:
            while True:
                if sw is not None and getattr(sw, "_closed", False):
                    return
                if sw is not None and hasattr(sw, "wait_for_update"):
                    ver, raw = sw.wait_for_update(last_ver, timeout=15.0)
                    if getattr(sw, "_closed", False):
                        return
                    if ver != last_ver:
                        last_ver = ver
                        self.wfile.write(f"data: {raw}\n\n".encode("utf-8"))
                        self.wfile.flush()
                    else:
                        self.wfile.write(b": ping\n\n")
                        self.wfile.flush()
                else:
                    raw = self._current_state_raw()
                    if raw != last_raw:
                        last_raw = raw
                        self.wfile.write(f"data: {raw}\n\n".encode("utf-8"))
                        self.wfile.flush()
                    else:
                        self.wfile.write(b": ping\n\n")
                        self.wfile.flush()
                    time.sleep(0.15)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            return


class _BabelLiveHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def make_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    state_path: Path | None = None,
    *,
    subtitle_writer: Any = None,
    event_bus: Any = None,
    glossary_store: Any = None,
    copilot: Any = None,
    speak_cb: Any = None,
) -> ThreadingHTTPServer:
    cls = type(
        "_BoundHandler",
        (_Handler,),
        {
            "state_path": Path(state_path) if state_path else DEFAULT_SUBTITLE_PATH,
            "subtitle_writer": subtitle_writer,
            "event_bus": event_bus,
            "glossary_store": glossary_store,
            "copilot": copilot,
            "speak_cb": speak_cb,
        },
    )
    return _BabelLiveHTTPServer((host, port), cls)


def serve_in_thread(
    host: str = "127.0.0.1",
    port: int = 8765,
    state_path: Path | None = None,
    *,
    subtitle_writer: Any = None,
    event_bus: Any = None,
    glossary_store: Any = None,
    copilot: Any = None,
    speak_cb: Any = None,
) -> tuple[ThreadingHTTPServer, threading.Thread]:
    httpd = make_server(
        host,
        port,
        state_path,
        subtitle_writer=subtitle_writer,
        event_bus=event_bus,
        glossary_store=glossary_store,
        copilot=copilot,
        speak_cb=speak_cb,
    )
    t = threading.Thread(target=httpd.serve_forever, name="subtitle-http", daemon=True)
    t.start()
    actual_port = httpd.server_address[1]
    print(f"[subtitle-http] http://{host}:{actual_port}/  state={state_path or DEFAULT_SUBTITLE_PATH}")
    return httpd, t


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="本机双语字幕页")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--state", type=str, default=str(DEFAULT_SUBTITLE_PATH))
    args = ap.parse_args(argv)
    httpd = make_server(args.host, args.port, Path(args.state))
    print(f"[subtitle-http] http://{args.host}:{args.port}/")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n退出")
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
