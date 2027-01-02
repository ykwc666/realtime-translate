"""本机双语双通道字幕与会议控制服务（标准库 ThreadingHTTPServer，零外部依赖）。

  GET  /                              双人对话气泡 UI（SSE 实时推流 + CAM++ 多人彩标改名 + LA-2 防闪烁 + 搜索/多格式导出 + 术语/Copilot/会后复盘抽屉）
  GET  /events                        Server-Sent Events 实时推送（<5ms）
  GET  /state                         当前字幕状态 JSON（直读内存快照）
  GET  /api/devices                   枚举麦克风 / WASAPI 环回 / 播放设备
  GET  /api/history                   完整会话历史（最多 5000 条）
  GET  /api/glossary                  列出术语表
  POST /api/glossary                  新增/更新术语
  DELETE /api/glossary                删除术语
  POST /api/glossary/apply-suggestions 一键采纳候选术语飞轮入库
  POST /api/speakers/rename           实时重命名说话人（Peer-1 → Alex，同步追溯历史与 Copilot 记忆）
  POST /api/agent/ask                 跨会议深度问答（Tool-Calling Agent）
  POST /api/copilot/summary           总结最近 2 分钟对话
  POST /api/copilot/replies           生成 3 条英文回复建议
  POST /api/copilot/speak             可选 TTS 播报选中的回复
  POST /api/session/summary           一键生成当前会话纪要、决策、行动项与候选术语
"""
from __future__ import annotations

import argparse
import json
import math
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

_LOCALHOST_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_MAX_JSON_BODY_BYTES = 1_048_576


class _BadRequestError(Exception):
    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status = status


def _is_localhost_host_header(host: str | None) -> bool:
    if not host:
        return False
    raw = host.strip().lower()
    if not raw:
        return False
    if raw.startswith("["):
        end = raw.find("]")
        if end < 0:
            return False
        hostname = raw[1:end]
        rest = raw[end + 1 :]
        if rest and (not rest.startswith(":") or not rest[1:].isdigit()):
            return False
        return hostname == "::1"
    if ":" in raw:
        parts = raw.split(":")
        if len(parts) != 2 or not parts[1].isdigit():
            return False
        hostname = parts[0]
    else:
        hostname = raw
    return hostname in ("127.0.0.1", "localhost")


def _is_localhost_origin(origin: str | None) -> bool:
    if not origin:
        return True
    try:
        parsed = urlparse(origin.strip())
    except Exception:  # noqa: BLE001
        return False
    return (parsed.hostname or "").lower() in _LOCALHOST_HOSTS


def _parse_int(
    val: Any,
    default: int,
    *,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int:
    if val is None or val == "":
        out = default
    elif isinstance(val, bool):
        raise _BadRequestError("invalid integer parameter")
    else:
        try:
            out = int(val)
        except (TypeError, ValueError) as exc:
            raise _BadRequestError("invalid integer parameter") from exc
    if min_val is not None:
        out = max(min_val, out)
    if max_val is not None:
        out = min(max_val, out)
    return out


def _parse_float(
    val: Any,
    default: float,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
) -> float:
    if val is None or val == "":
        out = default
    elif isinstance(val, bool):
        raise _BadRequestError("invalid float parameter")
    else:
        try:
            out = float(val)
        except (TypeError, ValueError) as exc:
            raise _BadRequestError("invalid float parameter") from exc
    if not math.isfinite(out):
        raise _BadRequestError("non-finite float parameter")
    if min_val is not None:
        out = max(min_val, out)
    if max_val is not None:
        out = min(max_val, out)
    return out

_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>BabelLive — 实时双语对话与会议副驾驶</title>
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
    gap: 10px; padding: 8px 14px;
    background: var(--surface);
    border-bottom: 1px solid #242b38;
    font-size: 12px;
    flex-shrink: 0;
    flex-wrap: wrap;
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
  .vu-wrap { display: inline-flex; align-items: center; gap: 4px; padding: 2px 8px; border-radius: 999px; background: #1c222e; color: var(--muted); }
  .vu-bar { width: 32px; height: 6px; border-radius: 3px; background: #0d1117; overflow: hidden; }
  .vu-fill { height: 100%; width: 0%; background: var(--ok); transition: width 120ms linear; }
  .tools { display: flex; gap: 6px; align-items: center; flex-wrap: wrap; }
  .tools input, .tools select {
    background: #0f131a; border: 1px solid #2c3444; border-radius: 6px;
    color: #e5e7eb; padding: 4px 8px; font-size: 12px;
  }
  .tools input { width: 132px; }
  .btn {
    background: #232a36; border: 1px solid #30394b; border-radius: 6px;
    color: #e5e7eb; padding: 4px 9px; font-size: 12px; cursor: pointer;
  }
  .btn:hover { background: #2c3545; }
  .btn.active { border-color: var(--accent); color: var(--accent); }
  .main { display: flex; flex: 1; min-height: 0; }
  .feed {
    flex: 1; overflow-y: auto; padding: 18px 22px 24px;
    display: flex; flex-direction: column; gap: 12px;
  }
  .bubble {
    max-width: 80%; padding: 10px 14px; border-radius: 14px;
    display: flex; flex-direction: column; gap: 4px;
    line-height: 1.45;
    border: 1px solid transparent;
    user-select: text;
  }
  .bubble.me { align-self: flex-end; background: var(--me-bg); border-bottom-right-radius: 4px; }
  .bubble.peer { align-self: flex-start; background: var(--peer-bg); border-bottom-left-radius: 4px; }
  .bubble.live { border-style: dashed; border-color: #3a465c; opacity: 0.94; }
  .meta { font-size: 11px; color: var(--muted); display: flex; gap: 8px; align-items: center; }
  .spk-badge {
    padding: 1px 7px; border-radius: 999px; font-weight: 600; cursor: pointer;
    background: rgba(79, 163, 255, 0.16); color: #93c5fd; border: 1px solid rgba(79, 163, 255, 0.35);
  }
  .spk-badge.c1 { background: rgba(52, 211, 153, 0.15); color: #6ee7b7; border-color: rgba(52, 211, 153, 0.35); }
  .spk-badge.c2 { background: rgba(251, 191, 36, 0.15); color: #fcd34d; border-color: rgba(251, 191, 36, 0.35); }
  .spk-badge.c3 { background: rgba(167, 139, 250, 0.15); color: #c4b5fd; border-color: rgba(167, 139, 250, 0.35); }
  .refine-tag { font-size: 10px; padding: 1px 6px; border-radius: 999px; background: rgba(251,191,36,0.14); color: #fcd34d; }
  .refine-tag.done { background: rgba(52,211,153,0.12); color: #6ee7b7; }
  .src { font-size: clamp(17px, 2.0vw, 25px); font-weight: 600; word-break: break-word; }
  .tgt { font-size: clamp(15px, 1.8vw, 22px); color: #dbeafe; word-break: break-word; }
  .live .src { color: #b6c0cf; font-weight: 500; }
  .draft { font-size: clamp(14px, 1.6vw, 20px); }
  .tgt-committed { color: #f8fafc; font-weight: 500; }
  .tgt-provisional { font-style: italic; color: #93c5fd; opacity: 0.72; }
  .drawer {
    width: 340px; background: var(--surface); border-left: 1px solid #242b38;
    padding: 12px; overflow-y: auto; display: none; flex-direction: column; gap: 10px;
    font-size: 13px;
  }
  .drawer.open { display: flex; }
  .drawer h3 { margin: 0 0 4px; font-size: 14px; }
  .card { background: #0f131a; border: 1px solid #252d3c; border-radius: 8px; padding: 9px; }
  .row-form { display: flex; flex-direction: column; gap: 6px; }
  .row-form input, .row-form select {
    background: #141922; border: 1px solid #2c3444; border-radius: 6px;
    color: #f3f4f6; padding: 5px 8px; font-size: 12px;
  }
  .term-item {
    display: flex; justify-content: space-between; align-items: center; gap: 6px;
    padding: 5px 0; border-bottom: 1px solid #1f2633; font-size: 12px;
  }
  .badge-llm { font-size: 11px; padding: 1px 6px; border-radius: 999px; background: #1e293b; color: #93c5fd; }
  .reply-box { padding: 7px 8px; border-radius: 6px; background: #141a24; border: 1px solid #243044; margin-bottom: 8px; }
</style>
</head>
<body>
<div class="layout">
  <div class="topbar">
    <div class="pills" id="pills">
      <span class="pill"><span class="dot"></span>连接中</span>
    </div>
    <div class="tools">
      <input id="search" placeholder="搜索字幕…" />
      <button class="btn" id="btnPause">暂停滚动</button>
      <select id="exportFmt" title="导出格式">
        <option value="md">导出 .md</option>
        <option value="srt">导出 .srt</option>
        <option value="txt">导出 .txt</option>
      </select>
      <button class="btn" id="btnExport">下载</button>
      <button class="btn" id="btnGlossary">术语表</button>
      <button class="btn" id="btnCopilot">Copilot</button>
      <button class="btn" id="btnAgent">🤖 Agent <span id="agentBadge" style="display:none;margin-left:3px;padding:0 5px;border-radius:999px;background:#1e3a5f;color:#93c5fd;font-size:11px;">0</span></button>
      <button class="btn" id="btnStudio">会后纪要</button>
    </div>
  </div>
  <div class="main">
    <div class="feed" id="feed"></div>
    <div class="drawer" id="drawerGlossary">
      <h3>动态术语表（即时生效）</h3>
      <div class="card row-form">
        <input id="gSrc" placeholder="原词（如 延迟 / KV-Cache）" />
        <input id="gTgt" placeholder="译词（如 latency / KV缓存）" />
        <div style="display:flex;gap:6px;">
          <select id="gLang" style="flex:1;">
            <option value="any">中英双向</option>
            <option value="zh">仅中→英</option>
            <option value="en">仅英→中</option>
          </select>
          <input id="gNote" placeholder="备注（可选）" style="flex:1;" />
        </div>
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
    <div class="drawer" id="drawerAgent">
      <div style="display:flex;justify-content:space-between;align-items:center;">
        <h3>🤖 主动式会议 Agent</h3>
        <button class="btn" id="aRefresh" style="padding:2px 7px;font-size:11px;">刷新</button>
      </div>
      <div class="card row-form">
        <div style="font-size:12px;font-weight:600;">🧠 跨会议深度问答 (Tool-Calling Agent)</div>
        <div style="display:flex;gap:6px;">
          <input id="aAskQuery" placeholder="问历史会议/待办/决策（多步工具推理）" style="flex:1;" />
          <button class="btn active" id="aAskBtn">提问</button>
        </div>
        <div id="aAskOut" style="font-size:12px;color:#cbd5e1;white-space:pre-wrap;line-height:1.45;"></div>
      </div>
      <div class="card row-form">
        <div style="font-size:12px;font-weight:600;">🔍 跨会议语义检索 (SQLite + ONNX)</div>
        <div style="display:flex;gap:6px;">
          <input id="aRagQuery" placeholder="搜历史会议（支持同义/跨语言）" style="flex:1;" />
          <button class="btn active" id="aRagBtn">检索</button>
        </div>
        <div id="aRagManual" style="font-size:12px;color:#cbd5e1;"></div>
      </div>
      <div class="card">
        <div style="font-size:12px;font-weight:600;margin-bottom:6px;">✅ 按人头行动项</div>
        <div id="aActions" style="font-size:12px;color:#9ca3af;">暂无行动项</div>
      </div>
      <div class="card">
        <div style="font-size:12px;font-weight:600;margin-bottom:6px;">📚 主动召回历史引用</div>
        <div id="aCitations" style="font-size:12px;color:#9ca3af;">对话提及“上周/上次”时自动召回</div>
      </div>
      <div class="card">
        <div style="font-size:12px;font-weight:600;margin-bottom:6px;">✨ HITL 术语挖词审核</div>
        <div id="aTerms" style="font-size:12px;color:#9ca3af;">暂无待审核术语</div>
      </div>
      <div class="card">
        <div style="font-size:12px;font-weight:600;margin-bottom:6px;">📌 实时决议 &amp; 待答问题</div>
        <div id="aDecisions" style="font-size:12px;color:#9ca3af;">暂无记录</div>
      </div>
    </div>
    <div class="drawer" id="drawerStudio">
      <h3>会后纪要 &amp; 术语飞轮</h3>
      <button class="btn active" id="sGenerate">✨ 一键生成当前会话纪要与候选术语</button>
      <div id="sOut" class="card" style="white-space:pre-wrap;line-height:1.5;">点击上方按钮，自动汇总决议、按人头归属的待办与新术语建议。</div>
      <div id="sTerms" class="card" style="display:none;"></div>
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
  var lastRenderKey = "";
  var connState = "loading";

  function esc(s) {
    return String(s == null ? "" : s)
      .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }

  function fmtTime(ts) {
    if (!ts) return "";
    var d = new Date(Number(ts) * 1000);
    return d.toTimeString().slice(0, 8);
  }

  function spkColorClass(spk) {
    if (!spk) return "";
    var hash = 0;
    for (var i = 0; i < spk.length; i++) hash = (hash * 31 + spk.charCodeAt(i)) % 4;
    return hash === 0 ? "" : "c" + hash;
  }

  function renderPills(ready, tel) {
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
    tel = tel || {};
    if (tel.mic_rms != null || tel.peer_rms != null) {
      var mPct = Math.min(100, Math.round((Number(tel.mic_rms || 0) / 0.12) * 100));
      var pPct = Math.min(100, Math.round((Number(tel.peer_rms || 0) / 0.12) * 100));
      html += '<span class="vu-wrap">🎤<span class="vu-bar"><span class="vu-fill" style="width:' + mPct + '%"></span></span></span>';
      html += '<span class="vu-wrap">🔊<span class="vu-bar"><span class="vu-fill" style="width:' + pPct + '%"></span></span></span>';
    }
    if (tel.denoise_mode && tel.denoise_mode !== "off") {
      html += '<span class="pill ' + (tel.denoise_active ? "ready" : "") + '"><span class="dot"></span>GTCRN:' + (tel.denoise_active ? "降噪中" : "待命") + "</span>";
    }
    if (tel.speaker_count) {
      html += '<span class="pill ready"><span class="dot"></span>CAM++:' + esc(tel.speaker_count) + "人</span>";
    }
    pills.innerHTML = html;
  }

  function buildBubbleHtml(h) {
    var ch = h.channel === "peer" ? "peer" : "me";
    var src = h.src != null ? h.src : (h.zh || "");
    var tgt = h.tgt != null ? h.tgt : (h.en || "");
    var spk = ch === "peer" ? (h.speaker || "对方") : "我";
    var spkRaw = h.speaker_raw || h.speaker || "Peer";
    var metaHtml = ch === "peer"
      ? '<span class="spk-badge ' + spkColorClass(spk) + '" data-rename="' + esc(spkRaw) + '" title="点击重命名说话人">' + esc(spk) + "</span>"
      : '<span>我</span>';
    if (h.t) metaHtml += '<span>' + esc(fmtTime(h.t)) + '</span>';
    if (h.provisional === true) {
      metaHtml += '<span class="refine-tag">⚡ 精修中…</span>';
    } else if (h.provisional === false && h.utt_id) {
      metaHtml += '<span class="refine-tag done">✨ 已精修</span>';
    }
    return '<div class="bubble ' + ch + '">' +
      '<div class="meta">' + metaHtml + "</div>" +
      '<div class="src">' + esc(src) + "</div>" +
      (tgt ? '<div class="tgt">' + esc(tgt) + "</div>" : "") +
      "</div>";
  }

  function bindSpeakerRename() {
    feed.querySelectorAll(".spk-badge[data-rename]").forEach(function (el) {
      el.onclick = function () {
        var oldId = el.getAttribute("data-rename") || "";
        var curLabel = el.textContent || oldId;
        var nextName = window.prompt("将说话人 " + oldId + " 重命名为（例如 Alex / 张工）：", curLabel);
        if (!nextName || !nextName.trim()) return;
        fetch("/api/speakers/rename", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ id: oldId, name: nextName.trim() })
        }).catch(function () {});
      };
    });
  }

  function apply(st) {
    lastState = st || {};
    renderPills(lastState.ready, lastState.telemetry);
    // 搜索框非空时冻结实时覆盖，保护搜索结果不被 SSE 冲掉
    var q = (searchEl.value || "").trim().toLowerCase();
    if (q) return;
    // 用户正在字幕区内拖选文本时跳过本次重绘（抽屉内选字不阻塞主字幕）
    var selObj = window.getSelection ? window.getSelection() : null;
    var sel = selObj ? String(selObj) : "";
    if (sel && selObj && selObj.anchorNode && feed.contains(selObj.anchorNode)) return;

    var hist = Array.isArray(lastState.history) ? lastState.history.slice().reverse() : [];
    var partials = lastState.partials || {};
    var key = JSON.stringify([hist, partials]);
    if (key === lastRenderKey) return;
    lastRenderKey = key;

    var html = "";
    hist.forEach(function (h) {
      if (!h) return;
      html += buildBubbleHtml(h);
    });
    ["peer", "me"].forEach(function (ch) {
      var p = partials[ch];
      if (!p || !p.text) return;
      var draftHtml = "";
      if (p.committed_tgt || p.provisional_tgt) {
        draftHtml = '<div class="draft">' +
          (p.committed_tgt ? '<span class="tgt-committed">' + esc(p.committed_tgt) + "</span> " : "") +
          (p.provisional_tgt ? '<span class="tgt-provisional">' + esc(p.provisional_tgt) + "</span>" : "") +
          "</div>";
      } else if (p.draft_tgt) {
        draftHtml = '<div class="draft"><span class="tgt-provisional">' + esc(p.draft_tgt) + "</span></div>";
      }
      html += '<div class="bubble ' + ch + ' live">' +
        '<div class="meta"><span>' + (ch === "peer" ? "对方 · 正在说" : "我 · 正在说") + "</span></div>" +
        '<div class="src">' + esc(p.text) + "</div>" +
        draftHtml +
        "</div>";
    });
    feed.innerHTML = html;
    bindSpeakerRename();
    if (!paused) feed.scrollTop = feed.scrollHeight;
  }

  btnPause.onclick = function () {
    paused = !paused;
    btnPause.classList.toggle("active", paused);
    btnPause.textContent = paused ? "继续滚动" : "暂停滚动";
  };
  searchEl.oninput = function () {
    var q = (searchEl.value || "").trim().toLowerCase();
    if (!q) { lastRenderKey = ""; if (lastState) apply(lastState); return; }
    fetch("/api/history", { cache: "no-store" }).then(function (r) { return r.json(); }).then(function (d) {
      var rows = (d.entries || []).filter(function (h) {
        return ((h.src || h.zh || "") + " " + (h.tgt || h.en || "") + " " + (h.speaker || "")).toLowerCase().indexOf(q) >= 0;
      });
      feed.innerHTML = rows.map(buildBubbleHtml).join("") || '<div style="color:#8b95a5;">未找到匹配字幕</div>';
      bindSpeakerRename();
    }).catch(function () {});
  };
  document.getElementById("btnExport").onclick = function () {
    var fmt = document.getElementById("exportFmt").value || "md";
    fetch("/api/history", { cache: "no-store" }).then(function (r) { return r.json(); }).then(function (d) {
      var items = d.entries || [];
      var content = "";
      var ext = fmt;
      if (fmt === "md") {
        content = "# BabelLive 双语会议记录\n\n" + items.map(function (h) {
          var who = h.channel === "peer" ? (h.speaker || "对方") : "我";
          return "- **[" + who + "]** `" + fmtTime(h.t) + "` " + (h.src || h.zh || "") + "\n  > " + (h.tgt || h.en || "");
        }).join("\n\n");
      } else if (fmt === "srt") {
        var t0 = items.length ? Number(items[0].t || 0) : 0;
        function srtTs(sec) {
          sec = Math.max(0, sec);
          var hh = String(Math.floor(sec / 3600)).padStart(2, "0");
          var mm = String(Math.floor((sec % 3600) / 60)).padStart(2, "0");
          var ss = String(Math.floor(sec % 60)).padStart(2, "0");
          var ms = String(Math.floor((sec % 1) * 1000)).padStart(3, "0");
          return hh + ":" + mm + ":" + ss + "," + ms;
        }
        content = items.map(function (h, i) {
          var start = Math.max(0, Number(h.t || t0) - t0);
          var who = h.channel === "peer" ? (h.speaker || "对方") : "我";
          return (i + 1) + "\n" + srtTs(start) + " --> " + srtTs(start + 3.0) + "\n[" + who + "] " + (h.src || h.zh || "") + "\n" + (h.tgt || h.en || "");
        }).join("\n\n");
      } else {
        content = items.map(function (h) {
          var who = h.channel === "peer" ? ("[" + (h.speaker || "对方") + "]") : "[我]";
          return fmtTime(h.t) + " " + who + " " + (h.src || h.zh || "") + "\n  " + (h.tgt || h.en || "");
        }).join("\n\n");
      }
      var blob = new Blob([content], { type: "text/plain;charset=utf-8" });
      var url = URL.createObjectURL(blob);
      var a = document.createElement("a");
      a.href = url;
      a.download = "babellive-transcript." + ext;
      a.click();
      setTimeout(function () { URL.revokeObjectURL(url); }, 2000);
    }).catch(function () {});
  };

  function toggleDrawer(id, onOpen) {
    ["drawerGlossary", "drawerCopilot", "drawerAgent", "drawerStudio"].forEach(function (d) {
      if (d !== id) document.getElementById(d).classList.remove("open");
    });
    var el = document.getElementById(id);
    var open = el.classList.toggle("open");
    if (open && onOpen) onOpen();
  }
  var agentPollInFlight = false;
  var agentSeen = { actions: 0, decisions: 0, citations: 0 };
  function isAgentDrawerOpen() {
    var d = document.getElementById("drawerAgent");
    return Boolean(d && d.classList.contains("open"));
  }
  function renderAgentState(st) {
    st = st || {};
    var acts = st.action_items || [];
    var cits = st.rag_citations || [];
    var terms = st.pending_terms || [];
    var decs = st.decisions || [];
    var oqs = st.open_questions || [];
    var openDrawer = isAgentDrawerOpen();
    if (openDrawer) {
      agentSeen.actions = acts.length;
      agentSeen.decisions = decs.length;
      agentSeen.citations = cits.length;
    }
    var unreadNew = Math.max(0, acts.length - agentSeen.actions) +
      Math.max(0, decs.length - agentSeen.decisions) +
      Math.max(0, cits.length - agentSeen.citations);
    var badge = document.getElementById("agentBadge");
    var openCnt = acts.filter(function (a) { return a.status !== "done"; }).length + terms.length;
    var badgeCnt = openDrawer ? openCnt : Math.max(openCnt, unreadNew);
    if (badge) {
      badge.textContent = String(badgeCnt);
      badge.style.display = badgeCnt > 0 ? "inline-block" : "none";
      if (!openDrawer && unreadNew > 0) {
        badge.style.background = "#1d4ed8";
        badge.style.color = "#ffffff";
      } else {
        badge.style.background = "#1e3a5f";
        badge.style.color = "#93c5fd";
      }
    }
    var aBox = document.getElementById("aActions");
    if (aBox) {
      if (!acts.length) {
        aBox.innerHTML = '<span style="color:#8b95a5;">暂无行动项</span>';
      } else {
        aBox.innerHTML = acts.map(function (a) {
          var done = a.status === "done";
          return '<div class="term-item" style="align-items:flex-start;">' +
            '<input type="checkbox" data-aid="' + esc(a.id) + '"' + (done ? " checked" : "") + ' style="margin-top:3px;"/>' +
            '<div style="flex:1;' + (done ? "text-decoration:line-through;opacity:0.55;" : "") + '">' +
            '<div><span class="spk-badge">' + esc(a.owner || "Peer") + '</span>' +
            (a.deadline ? ' <span style="color:#fcd34d;">⏰' + esc(a.deadline) + '</span>' : '') + '</div>' +
            '<div style="margin-top:3px;color:#e5e7eb;">' + esc(a.task || "") + '</div>' +
            (a.evidence_utt_id ? '<div style="font-size:11px;color:#8b95a5;">溯源 #' + esc(a.evidence_utt_id) + '</div>' : '') +
            '</div></div>';
        }).join("");
        aBox.querySelectorAll("input[data-aid]").forEach(function (ck) {
          ck.onchange = function () {
            var aid = Number(ck.getAttribute("data-aid"));
            var nextSt = ck.checked ? "done" : "open";
            fetch("/api/agent/actions/toggle", {
              method: "POST", headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ id: aid, status: nextSt })
            }).then(loadAgentState);
          };
        });
      }
    }
    var cBox = document.getElementById("aCitations");
    if (cBox) {
      if (!cits.length) {
        cBox.innerHTML = '<span style="color:#8b95a5;">对话提及“上周/上次”时自动召回</span>';
      } else {
        cBox.innerHTML = cits.slice(0, 6).map(function (c) {
          return '<div class="reply-box" style="font-size:12px;">' +
            '<div style="color:#93c5fd;font-weight:600;margin-bottom:3px;">' + esc(c.citation || "") + '</div>' +
            '<div style="color:#e5e7eb;">' + esc(c.src || "") + '</div>' +
            (c.tgt ? '<div style="color:#9ca3af;">' + esc(c.tgt) + '</div>' : '') +
            '</div>';
        }).join("");
      }
    }
    var tBox = document.getElementById("aTerms");
    if (tBox) {
      if (!terms.length) {
        tBox.innerHTML = '<span style="color:#8b95a5;">暂无待审核术语</span>';
      } else {
        tBox.innerHTML = terms.map(function (t, i) {
          return '<div class="term-item" style="flex-direction:column;align-items:stretch;gap:4px;">' +
            '<div style="display:flex;justify-content:space-between;"><b>' + esc(t.src) + '</b><span style="color:#8b95a5;">conf ' + esc(t.confidence || "") + '</span></div>' +
            '<div style="display:flex;gap:4px;">' +
            '<input data-ttgt="' + i + '" value="' + esc(t.tgt || t.src) + '" style="flex:1;background:#141922;border:1px solid #2c3444;border-radius:4px;color:#f3f4f6;padding:2px 6px;font-size:12px;"/>' +
            '<button class="btn active" data-tapp="' + i + '" style="padding:2px 6px;font-size:11px;">采纳</button>' +
            '<button class="btn" data-tdis="' + esc(t.src) + '" style="padding:2px 6px;font-size:11px;">忽略</button>' +
            '</div></div>';
        }).join("");
        tBox.querySelectorAll("button[data-tapp]").forEach(function (b) {
          b.onclick = function () {
            var idx = Number(b.getAttribute("data-tapp"));
            var term = terms[idx];
            var inp = tBox.querySelector('input[data-ttgt="' + idx + '"]');
            fetch("/api/agent/terms/approve", {
              method: "POST", headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ src: term.src, tgt: inp ? inp.value.trim() : term.tgt })
            }).then(loadAgentState);
          };
        });
        tBox.querySelectorAll("button[data-tdis]").forEach(function (b) {
          b.onclick = function () {
            fetch("/api/agent/terms/dismiss", {
              method: "POST", headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ src: b.getAttribute("data-tdis") })
            }).then(loadAgentState);
          };
        });
      }
    }
    var dBox = document.getElementById("aDecisions");
    if (dBox) {
      var rows = [];
      decs.slice(0, 5).forEach(function (x) { rows.push("<div>📌 [" + esc(x.owner || "") + "] " + esc(x.summary || "") + "</div>"); });
      oqs.slice(0, 5).forEach(function (x) { rows.push('<div style="color:#fcd34d;">❓ [' + esc(x.asked_by || "") + "] " + esc(x.question || "") + "</div>"); });
      dBox.innerHTML = rows.length ? rows.join("") : '<span style="color:#8b95a5;">暂无记录</span>';
    }
  }
  function loadAgentState() {
    if (agentPollInFlight) return;
    agentPollInFlight = true;
    fetch("/api/agent/state", { cache: "no-store" })
      .then(function (r) { return r.json(); })
      .then(renderAgentState)
      .catch(function () {})
      .finally(function () { agentPollInFlight = false; });
  }
  function runAgentAsk() {
    var qEl = document.getElementById("aAskQuery");
    var out = document.getElementById("aAskOut");
    var q = qEl ? qEl.value.trim() : "";
    if (!q || !out) return;
    out.textContent = "🧠 Agent 正在多步检索与推理…";
    fetch("/api/agent/ask", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: q, max_steps: 3 })
    }).then(function (r) { return r.json(); }).then(function (d) {
      if (d.error && !d.answer) { out.textContent = "问答失败：" + d.error; return; }
      var tag = d.used_llm ? "🧠 本地 LLM Agent" : "⚡ 离线工具链";
      var ms = d.elapsed_ms != null ? " · " + Math.round(Number(d.elapsed_ms)) + "ms" : "";
      var cits = d.citations || [];
      var trace = d.trace || [];
      var citHtml = cits.length
        ? '<div style="margin-top:6px;font-size:11px;color:#6ee7b7;"><b>📚 引用：</b>' +
          cits.map(function (c) {
            var label = typeof c === "string" ? c : (c.citation || c.src || "");
            return '<div style="color:#d1fae5;">' + esc(label) + "</div>";
          }).join("") + "</div>"
        : "";
      var traceHtml = trace.length
        ? '<details style="margin-top:6px;border-top:1px solid #243044;padding-top:5px;">' +
          '<summary style="cursor:pointer;color:#93c5fd;font-size:11px;">Agent 执行轨迹（' + trace.length + " 步 · Thought → Tool Call → Observation）</summary>" +
          trace.map(function (step, idx) {
            var sNo = step.step != null ? step.step : (idx + 1);
            var thought = step.thought || "";
            var tool = step.tool || step.action || "";
            var tArgs = step.args != null ? (typeof step.args === "string" ? step.args : JSON.stringify(step.args)) : "";
            var obs = step.observation || "";
            return '<div class="reply-box" style="margin-top:5px;font-size:11px;">' +
              '<div style="color:#fcd34d;font-weight:600;">Step ' + esc(sNo) + "</div>" +
              (thought ? '<div><b>Thought:</b> ' + esc(thought) + "</div>" : "") +
              (tool ? '<div style="color:#93c5fd;"><b>Tool Call:</b> ' + esc(tool) + (tArgs ? "(" + esc(tArgs) + ")" : "") + "</div>" : "") +
              (obs ? '<div style="color:#a7f3d0;"><b>Observation:</b> ' + esc(obs) + "</div>" : "") +
              "</div>";
          }).join("") + "</details>"
        : "";
      out.innerHTML = '<div style="margin-bottom:5px;"><span class="badge-llm">' + tag + esc(ms) + "</span></div>" +
        '<div style="color:#f3f4f6;">' + esc(d.answer || "暂无回答") + "</div>" +
        citHtml + traceHtml;
    }).catch(function () { out.textContent = "深度问答服务不可用"; });
  }
  function runManualRag() {
    var qEl = document.getElementById("aRagQuery");
    var out = document.getElementById("aRagManual");
    var q = qEl ? qEl.value.trim() : "";
    if (!q || !out) return;
    out.textContent = "检索中…";
    fetch("/api/agent/rag", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query: q, top_k: 4 })
    }).then(function (r) { return r.json(); }).then(function (d) {
      var hits = d.hits || [];
      if (!hits.length) { out.textContent = "未命中历史会议记录。"; return; }
      out.innerHTML = hits.map(function (h) {
        return '<div class="reply-box" style="margin-top:6px;">' +
          '<div style="color:#93c5fd;font-weight:600;">' + esc(h.citation) + ' <span style="color:#8b95a5;font-weight:400;">(' + esc(h.score) + ')</span></div>' +
          '<div>' + esc(h.src) + '</div>' +
          (h.tgt ? '<div style="color:#9ca3af;">' + esc(h.tgt) + '</div>' : '') +
          '</div>';
      }).join("");
    }).catch(function () { out.textContent = "检索失败"; });
  }
  function loadGlossary() {
    fetch("/api/glossary").then(function (r) { return r.json(); }).then(function (d) {
      var list = document.getElementById("gList");
      var items = d.entries || [];
      if (!items.length) { list.textContent = "暂无术语。"; return; }
      list.innerHTML = items.map(function (it) {
        return '<div class="term-item"><span><b>' + esc(it.src) + "</b> → " + esc(it.tgt) +
          (it.note ? ' <span style="color:#8b95a5;">(' + esc(it.note) + ")</span>" : "") +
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
  document.getElementById("btnAgent").onclick = function () { toggleDrawer("drawerAgent", loadAgentState); };
  document.getElementById("btnStudio").onclick = function () { toggleDrawer("drawerStudio"); };
  document.getElementById("aRefresh").onclick = loadAgentState;
  document.getElementById("aAskBtn").onclick = runAgentAsk;
  document.getElementById("aAskQuery").addEventListener("keydown", function (e) { if (e.key === "Enter") runAgentAsk(); });
  document.getElementById("aRagBtn").onclick = runManualRag;
  document.getElementById("aRagQuery").addEventListener("keydown", function (e) { if (e.key === "Enter") runManualRag(); });
  // 主动式后台轮询（抽屉关闭时每 4s 轻拉状态刷新未读角标，带并发防重入保护）
  loadAgentState();
  setInterval(function () {
    loadAgentState();
  }, 4000);
  document.getElementById("gAdd").onclick = function () {
    var src = document.getElementById("gSrc").value.trim();
    var tgt = document.getElementById("gTgt").value.trim();
    var lang = document.getElementById("gLang").value || "any";
    var note = document.getElementById("gNote").value.trim();
    if (!src || !tgt) return;
    fetch("/api/glossary", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ src: src, tgt: tgt, lang: lang, note: note })
    }).then(function () {
      document.getElementById("gSrc").value = "";
      document.getElementById("gTgt").value = "";
      document.getElementById("gNote").value = "";
      loadGlossary();
    });
  };
  document.getElementById("cSummary").onclick = function () {
    var out = document.getElementById("cOut");
    out.textContent = "正在总结…";
    fetch("/api/copilot/summary", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: "{}"
    }).then(function (r) { return r.json(); })
      .then(function (d) {
        var tag = d.used_llm ? "🧠 本地 LLM" : "⚡ 离线抽取回退";
        var pts = (d.key_points || []).map(function (x) { return "• " + x; }).join("\n");
        var oqs = (d.open_questions || []).map(function (x) { return "? " + x; }).join("\n");
        out.innerHTML = '<div style="margin-bottom:6px;"><span class="badge-llm">' + tag + '</span></div>' +
          esc(d.summary || "暂无内容") +
          (pts ? "\n\n<b>核心要点：</b>\n" + esc(pts) : "") +
          (oqs ? "\n\n<b>待确认问题：</b>\n" + esc(oqs) : "");
      }).catch(function () { out.textContent = "Copilot 不可用"; });
  };
  document.getElementById("cReplies").onclick = function () {
    var out = document.getElementById("cOut");
    out.textContent = "正在生成回复建议…";
    fetch("/api/copilot/replies", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: "{}"
    }).then(function (r) { return r.json(); })
      .then(function (d) {
        var rs = d.replies || [];
        if (!rs.length) { out.textContent = "暂无建议"; return; }
        var tag = d.used_llm ? "🧠 本地 LLM" : "⚡ 离线模板回退";
        var cits = d.rag_citations || [];
        var citHtml = cits.length
          ? '<div style="margin-bottom:8px;padding:6px 8px;border-radius:6px;background:rgba(52,211,153,0.10);border:1px solid rgba(52,211,153,0.30);font-size:11px;color:#6ee7b7;">' +
            '<b>📚 已引用跨会议记忆：</b>' +
            cits.map(function (c) { return '<div style="margin-top:2px;color:#d1fae5;">' + esc(c.citation) + ' ' + esc((c.src || c.tgt || "").slice(0, 80)) + '</div>'; }).join("") +
            '</div>'
          : "";
        out.innerHTML = '<div style="margin-bottom:8px;"><span class="badge-llm">' + tag + '</span></div>' + citHtml +
          rs.map(function (r, idx) {
            return '<div class="reply-box"><div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;">' +
              '<b>' + esc(r.style || "reply") + '</b>' +
              '<span style="display:flex;gap:4px;">' +
              '<button class="btn" data-copy="' + idx + '" style="padding:1px 6px;font-size:11px;">复制</button>' +
              '<button class="btn" data-speak="' + idx + '" style="padding:1px 6px;font-size:11px;">播报</button>' +
              '</span></div>' + esc(r.text || "") + "</div>";
          }).join("");
        out.querySelectorAll("button[data-copy]").forEach(function (b) {
          b.onclick = function () {
            var item = rs[Number(b.getAttribute("data-copy"))];
            if (!item || !item.text) return;
            if (navigator.clipboard) navigator.clipboard.writeText(item.text);
            b.textContent = "已复制";
            setTimeout(function () { b.textContent = "复制"; }, 1200);
          };
        });
        out.querySelectorAll("button[data-speak]").forEach(function (b) {
          b.onclick = function () {
            var item = rs[Number(b.getAttribute("data-speak"))];
            if (!item || !item.text) return;
            b.textContent = "播报中…";
            fetch("/api/copilot/speak", {
              method: "POST", headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ text: item.text, lang: "en" })
            }).finally(function () { setTimeout(function () { b.textContent = "播报"; }, 800); });
          };
        });
      }).catch(function () { out.textContent = "Copilot 不可用"; });
  };
  document.getElementById("sGenerate").onclick = function () {
    var out = document.getElementById("sOut");
    var termsBox = document.getElementById("sTerms");
    out.textContent = "正在汇总会话纪要与候选术语…";
    termsBox.style.display = "none";
    fetch("/api/session/summary", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: "{}"
    }).then(function (r) { return r.json(); })
      .then(function (d) {
        var decs = (d.decisions || []).map(function (x) { return "• " + x; }).join("\n");
        var acts = (d.actions || []).map(function (x) { return "☐ " + x; }).join("\n");
        out.textContent = "【会议摘要】\n" + (d.summary || "暂无内容") +
          (decs ? "\n\n【关键决议】\n" + decs : "") +
          (acts ? "\n\n【行动项】\n" + acts : "");
        var cands = d.glossary_suggestions || [];
        if (cands.length) {
          termsBox.style.display = "block";
          termsBox.innerHTML = '<div style="font-weight:600;margin-bottom:6px;">✨ 术语飞轮待审核 (' + cands.length + ')</div>' +
            cands.map(function (c, i) {
              return '<label class="term-item"><input type="checkbox" checked data-ti="' + i + '"/>' +
                '<span style="flex:1;">' + esc(c.src) + ' → ' + esc(c.tgt) + '</span></label>';
            }).join("") +
            '<button class="btn active" id="sApplyTerms" style="width:100%;margin-top:8px;">一键采纳入库</button>';
          document.getElementById("sApplyTerms").onclick = function () {
            var chosen = [];
            termsBox.querySelectorAll("input[data-ti]:checked").forEach(function (ck) {
              var item = cands[Number(ck.getAttribute("data-ti"))];
              if (item) chosen.push(item);
            });
            fetch("/api/glossary/apply-suggestions", {
              method: "POST", headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ terms: chosen })
            }).then(function (r) { return r.json(); }).then(function (res) {
              termsBox.innerHTML = '<div style="color:#6ee7b7;">✅ 已成功入库 ' + esc(res.added || 0) + ' 条术语，下一句翻译立即生效！</div>';
            });
          };
        }
      }).catch(function () { out.textContent = "纪要生成失败"; });
  };

  var pollTimer = null;
  var sseFailCount = 0;
  function startPoll() {
    if (pollTimer) return;
    connState = "loading";
    pollTimer = setInterval(function () {
      fetch("/state", { cache: "no-store" })
        .then(function (r) { return r.json(); })
        .then(apply)
        .catch(function () {});
    }, 300);
  }
  function stopPoll() {
    if (pollTimer) {
      clearInterval(pollTimer);
      pollTimer = null;
    }
  }

  if (window.EventSource) {
    var es = new EventSource("/events");
    es.onopen = function () {
      sseFailCount = 0;
      stopPoll();
      connState = "ready";
      if (lastState) renderPills(lastState.ready, lastState.telemetry);
    };
    es.onmessage = function (ev) {
      sseFailCount = 0;
      connState = "ready";
      try { apply(JSON.parse(ev.data || "{}")); } catch (e) {}
    };
    es.onerror = function () {
      sseFailCount += 1;
      connState = "error";
      if (lastState) renderPills(lastState.ready, lastState.telemetry);
      if (es.readyState === EventSource.CLOSED || sseFailCount >= 2) {
        startPoll();
      }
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
    memory: Any = None
    memory_store: Any = None
    agent: Any = None
    speak_cb: Any = None
    speaker_tracker_getter: Any = None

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

    def _check_localhost_security(self, method: str) -> bool:
        """校验 Host 白名单（防 DNS 重绑定）及 POST/DELETE Origin + Content-Type（防跨站 CSRF）。"""
        host = self.headers.get("Host")
        if not _is_localhost_host_header(host):
            self._send_json({"error": "forbidden host"}, status=403)
            return False
        if method in ("POST", "DELETE"):
            origin = self.headers.get("Origin")
            if origin is not None:
                if not _is_localhost_origin(origin):
                    self._send_json({"error": "forbidden origin"}, status=403)
                    return False
                if method == "POST":
                    ctype = (self.headers.get("Content-Type") or "").lower()
                    if "application/json" not in ctype:
                        self._send_json({"error": "application/json required"}, status=403)
                        return False
        return True

    def _read_json_body(self) -> dict[str, Any]:
        raw_len = self.headers.get("Content-Length")
        if raw_len is None or not str(raw_len).strip():
            return {}
        try:
            length = int(raw_len)
        except (TypeError, ValueError) as exc:
            raise _BadRequestError("invalid Content-Length", status=400) from exc
        if length < 0:
            raise _BadRequestError("invalid Content-Length", status=400)
        if length == 0:
            return {}
        if length > _MAX_JSON_BODY_BYTES:
            raise _BadRequestError("request body too large (max 1MB)", status=413)
        raw = self.rfile.read(length).decode("utf-8", errors="replace")
        if not raw.strip():
            return {}
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise _BadRequestError(f"malformed JSON: {exc.msg}", status=400) from exc
        if not isinstance(parsed, dict):
            raise _BadRequestError("JSON body must be an object", status=400)
        return parsed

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
                    "speakers": {},
                    "telemetry": {},
                },
                ensure_ascii=False,
            )

    def do_GET(self) -> None:  # noqa: N802
        if not self._check_localhost_security("GET"):
            return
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
        if route == "/api/agent/state":
            ag = self.agent
            if ag is None:
                self._send_json(
                    {
                        "session_id": "live",
                        "decisions": [],
                        "action_items": [],
                        "open_questions": [],
                        "pending_terms": [],
                        "rag_citations": [],
                        "trigger_log": [],
                    }
                )
                return
            self._send_json(ag.snapshot())
            return
        self.send_error(404)

    def do_POST(self) -> None:  # noqa: N802
        if not self._check_localhost_security("POST"):
            return
        try:
            self._handle_post()
        except _BadRequestError as exc:
            self._send_json({"error": exc.message}, status=exc.status)

    def _handle_post(self) -> None:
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
        if route == "/api/glossary/apply-suggestions":
            gs = self.glossary_store
            if gs is None:
                self._send_json({"error": "glossary unavailable"}, status=503)
                return
            body = self._read_json_body()
            terms = body.get("terms") if isinstance(body.get("terms"), list) else []
            added = 0
            for item in terms:
                if not isinstance(item, dict):
                    continue
                src = str(item.get("src") or "").strip()
                tgt = str(item.get("tgt") or src).strip()
                note = str(item.get("note") or "flywheel").strip()
                if src and tgt:
                    gs.add(src, tgt, note=note)
                    added += 1
            self._send_json({"ok": True, "added": added})
            return
        if route == "/api/speakers/rename":
            body = self._read_json_body()
            old_id = str(body.get("id") or "").strip()
            new_name = str(body.get("name") or "").strip()
            if not old_id or not new_name:
                self._send_json({"error": "id and name required"}, status=400)
                return
            sw = self.subtitle_writer
            if sw is not None and hasattr(sw, "rename_speaker"):
                sw.rename_speaker(old_id, new_name)
            mem = self.memory
            mem_updated = 0
            if mem is not None and hasattr(mem, "rename_speaker"):
                mem_updated = mem.rename_speaker(old_id, new_name)
            ag = self.agent
            if ag is not None and hasattr(ag, "rename_speaker"):
                try:
                    ag.rename_speaker(old_id, new_name)
                except Exception:  # noqa: BLE001
                    pass
            ms = self.memory_store
            vp = None
            getter = self.speaker_tracker_getter
            if callable(getter):
                try:
                    trk = getter()
                    if trk is not None and hasattr(trk, "rename"):
                        vp = trk.rename(old_id, new_name)
                except Exception:  # noqa: BLE001
                    vp = None
            session_id = getattr(ag, "session_id", None) if ag is not None else None
            if ms is not None and hasattr(ms, "rename_speaker"):
                try:
                    ms.rename_speaker(
                        old_id, new_name, session_id=session_id, voiceprint=vp
                    )
                except TypeError:
                    try:
                        ms.rename_speaker(old_id, new_name, voiceprint=vp)
                    except TypeError:
                        ms.rename_speaker(old_id, new_name)
            self._send_json(
                {
                    "ok": True,
                    "id": old_id,
                    "name": new_name,
                    "memory_updated": mem_updated,
                    "voiceprint_saved": vp is not None,
                }
            )
            return
        if route == "/api/agent/ask":
            ag = self.agent
            body = self._read_json_body()
            question = str(body.get("question") or "").strip()
            max_steps = _parse_int(body.get("max_steps"), 3, min_val=1, max_val=5)
            if not question:
                self._send_json({"error": "question required"}, status=400)
                return
            if ag is None or not hasattr(ag, "ask_agent"):
                self._send_json(
                    {
                        "error": "agent ask unavailable",
                        "answer": "",
                        "citations": [],
                        "trace": [],
                        "used_llm": False,
                        "elapsed_ms": 0.0,
                    },
                    status=503,
                )
                return
            llm_client = getattr(self.copilot, "llm", None)
            try:
                res = ag.ask_agent(
                    question, llm_client=llm_client, max_steps=max_steps
                )
            except TypeError:
                res = ag.ask_agent(question, llm_client=llm_client)
            if not isinstance(res, dict):
                res = {
                    "answer": str(res or ""),
                    "citations": [],
                    "trace": [],
                    "used_llm": False,
                    "elapsed_ms": 0.0,
                }
            self._send_json(res)
            return
        if route == "/api/agent/rag":
            ms = self.memory_store
            body = self._read_json_body()
            query = str(body.get("query") or "").strip()
            speaker = str(body.get("speaker") or "").strip() or None
            top_k = _parse_int(body.get("top_k"), 5, min_val=1, max_val=50)
            if ms is None or not query:
                self._send_json({"hits": []})
                return
            hits = ms.search_hybrid(query, speaker=speaker, top_k=top_k)
            self._send_json(
                {
                    "hits": [
                        {
                            "session_id": h.session_id,
                            "utt_id": h.utt_id,
                            "speaker": h.speaker,
                            "src": h.src,
                            "tgt": h.tgt,
                            "score": h.score,
                            "citation": h.citation,
                        }
                        for h in hits
                    ]
                }
            )
            return
        if route == "/api/agent/terms/approve":
            ag = self.agent
            body = self._read_json_body()
            src = str(body.get("src") or "").strip()
            tgt = str(body.get("tgt") or "").strip() or None
            if ag is None or not src:
                self._send_json({"ok": False}, status=400)
                return
            self._send_json({"ok": bool(ag.approve_term(src, tgt=tgt))})
            return
        if route == "/api/agent/terms/dismiss":
            ag = self.agent
            body = self._read_json_body()
            src = str(body.get("src") or "").strip()
            if ag is None or not src:
                self._send_json({"ok": False}, status=400)
                return
            self._send_json({"ok": bool(ag.dismiss_term(src))})
            return
        if route == "/api/agent/actions/toggle":
            ag = self.agent
            body = self._read_json_body()
            aid = _parse_int(body.get("id"), 0)
            st = str(body.get("status") or "done").strip()
            if ag is None or aid <= 0:
                self._send_json({"ok": False}, status=400)
                return
            self._send_json({"ok": bool(ag.toggle_action(aid, status=st))})
            return
        if route == "/api/session/summary":
            from app.meeting_copilot import extract_candidate_terms

            sw = self.subtitle_writer
            hist = sw.get_full_history() if (sw is not None and hasattr(sw, "get_full_history")) else []
            cp = self.copilot
            gs = self.glossary_store
            ag = self.agent
            known = {e.get("src", "") for e in (gs.list_entries() if gs is not None else [])}
            texts = [f"{h.get('src') or h.get('zh') or ''} {h.get('tgt') or h.get('en') or ''}" for h in hist]
            cands = extract_candidate_terms(texts, known_keys=known, max_items=15)

            # 优先合入主动式 Agent 沉淀的真实按人头行动项与决议，修复原先将 open_questions 误放进 actions 的错位
            ag_snap = ag.snapshot() if ag is not None else {}
            ag_decisions = [
                f"[{d.get('owner') or 'Peer'}] {d.get('summary') or ''}".strip()
                for d in (ag_snap.get("decisions") or [])
                if d.get("summary")
            ]
            ag_actions = [
                f"[{a.get('owner') or 'Peer'}] {a.get('task') or ''}"
                + (f"（截止：{a.get('deadline')}）" if a.get("deadline") else "")
                for a in (ag_snap.get("action_items") or [])
                if a.get("task") and a.get("status") != "dismissed"
            ]
            if cp is not None:
                try:
                    res = cp.summarize_recent(window_sec=3600.0, extra_turns=hist)
                except TypeError:
                    res = cp.summarize_recent(window_sec=3600.0)
                decisions_out = ag_decisions or (res.get("key_points") or [])
                actions_out = ag_actions
                open_qs = res.get("open_questions") or []
                self._send_json(
                    {
                        "summary": res.get("summary") or "暂无内容",
                        "decisions": decisions_out,
                        "actions": actions_out,
                        "open_questions": open_qs,
                        "used_llm": bool(res.get("used_llm", False)),
                        "glossary_suggestions": cands,
                    }
                )
            else:
                self._send_json(
                    {
                        "summary": f"本次会话共记录 {len(hist)} 条双语对话。",
                        "decisions": ag_decisions,
                        "actions": ag_actions,
                        "open_questions": [],
                        "used_llm": False,
                        "glossary_suggestions": cands,
                    }
                )
            return
        if route == "/api/copilot/summary":
            cp = self.copilot
            if cp is None:
                self._send_json({"summary": "Copilot 未启用", "key_points": [], "open_questions": []})
                return
            body = self._read_json_body()
            window_sec = _parse_float(body.get("window_sec"), 120.0, min_val=1.0, max_val=86400.0)
            self._send_json(cp.summarize_recent(window_sec=window_sec))
            return
        if route == "/api/copilot/replies":
            cp = self.copilot
            if cp is None:
                self._send_json({"replies": []})
                return
            body = self._read_json_body()
            n = _parse_int(body.get("n"), 3, min_val=1, max_val=10)
            self._send_json(cp.suggest_replies(n=n))
            return
        if route == "/api/copilot/speak":
            cb = self.speak_cb
            body = self._read_json_body()
            text = str(body.get("text") or "").strip()
            lang = str(body.get("lang") or "en").strip().lower()
            if not text or len(text) > 400 or lang not in ("en", "zh") or not callable(cb):
                self._send_json({"ok": False, "error": "invalid text or lang"}, status=400)
                return
            cb(text, lang)
            self._send_json({"ok": True})
            return
        self.send_error(404)

    def do_DELETE(self) -> None:  # noqa: N802
        if not self._check_localhost_security("DELETE"):
            return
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
    allow_reuse_address = sys.platform != "win32"


def make_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    state_path: Path | None = None,
    *,
    subtitle_writer: Any = None,
    event_bus: Any = None,
    glossary_store: Any = None,
    copilot: Any = None,
    memory: Any = None,
    memory_store: Any = None,
    agent: Any = None,
    speak_cb: Any = None,
    speaker_tracker_getter: Any = None,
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
            "memory": memory,
            "memory_store": memory_store,
            "agent": agent,
            "speak_cb": staticmethod(speak_cb) if callable(speak_cb) else None,
            "speaker_tracker_getter": (
                staticmethod(speaker_tracker_getter) if callable(speaker_tracker_getter) else None
            ),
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
    memory: Any = None,
    memory_store: Any = None,
    agent: Any = None,
    speak_cb: Any = None,
    speaker_tracker_getter: Any = None,
) -> tuple[ThreadingHTTPServer, threading.Thread]:
    httpd = make_server(
        host,
        port,
        state_path,
        subtitle_writer=subtitle_writer,
        event_bus=event_bus,
        glossary_store=glossary_store,
        copilot=copilot,
        memory=memory,
        memory_store=memory_store,
        agent=agent,
        speak_cb=speak_cb,
        speaker_tracker_getter=speaker_tracker_getter,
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
