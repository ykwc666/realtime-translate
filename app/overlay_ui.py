"""BabelLive 桌面置顶透明悬浮字幕窗（原生 tkinter + Win32 全局热键鼠标穿透，零额外依赖）。

特性：
- 绕过系统代理直连本机 SSE /events（修复开 Clash/代理时卡在“连接中”）
- Win32 全局热键 Ctrl+Shift+T 随时切换/解锁鼠标穿透（彻底消除锁死风险）
- 动态 wraplength 自动换行 + 独立可关闭 Copilot 卡片（展示摘要或全部 3 条回复）
"""
from __future__ import annotations

import json
import sys
import threading
import urllib.request
from dataclasses import dataclass, field
from typing import Any

# 本机回环专用 opener：绝不走 Windows 系统代理
_LOCAL_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _local_open(req_or_url: str | urllib.request.Request, timeout: float = 10.0):
    return _LOCAL_OPENER.open(req_or_url, timeout=timeout)


@dataclass
class OverlayViewModel:
    opacity: float = 0.90
    font_size: int = 16
    click_through: bool = False
    controls_open: bool = False
    me_text: str = ""
    me_sub: str = ""
    peer_text: str = ""
    peer_sub: str = ""
    copilot_title: str = ""
    copilot_text: str = ""
    live_channel: str = ""
    status_line: str = "就绪"
    ready: dict[str, str] = field(default_factory=dict)

    def set_opacity(self, value: float) -> float:
        self.opacity = max(0.25, min(1.0, float(value)))
        return self.opacity

    def set_font_size(self, value: int) -> int:
        self.font_size = max(12, min(42, int(value)))
        return self.font_size

    def toggle_click_through(self) -> bool:
        self.click_through = not self.click_through
        return self.click_through

    def apply_state(self, state: dict[str, Any] | None) -> None:
        st = state or {}
        if isinstance(st.get("ready"), dict):
            self.ready = dict(st["ready"])
            ok = sum(1 for v in self.ready.values() if v == "ready")
            self.status_line = f"{ok}/{len(self.ready)} 模块就绪" if self.ready else "就绪"

        partials = st.get("partials") if isinstance(st.get("partials"), dict) else {}
        me_p = partials.get("me") or {}
        peer_p = partials.get("peer") or {}

        if peer_p.get("text"):
            self.peer_text = str(peer_p["text"])
            self.peer_sub = str(peer_p.get("draft_tgt") or "")
            self.live_channel = "peer"
        if me_p.get("text"):
            self.me_text = str(me_p["text"])
            self.me_sub = str(me_p.get("draft_tgt") or "")
            self.live_channel = "me"

        last = st.get("last")
        if isinstance(last, dict):
            ch = str(last.get("channel") or "me")
            src = str(last.get("src") if last.get("src") is not None else (last.get("zh") or ""))
            tgt = str(last.get("tgt") if last.get("tgt") is not None else (last.get("en") or ""))
            if ch == "peer" and not peer_p.get("text"):
                spk = str(last.get("speaker") or "").strip()
                self.peer_text = f"[{spk}] {src}" if spk and src else src
                self.peer_sub = tgt
            elif ch != "peer" and not me_p.get("text"):
                self.me_text = src
                self.me_sub = tgt
            if not me_p.get("text") and not peer_p.get("text"):
                self.live_channel = ""

    @staticmethod
    def build_device_payload(outputs: list[dict[str, Any]], loopbacks: list[str]) -> dict[str, Any]:
        return {
            "outputs": [str(o.get("name") or o) for o in outputs],
            "loopbacks": [str(x) for x in loopbacks],
        }


def _get_win32_user32():
    """返回已显式声明 64 位安全 argtypes/restype 的 user32 句柄。"""
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    user32.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.GetWindowLongW.restype = ctypes.c_long
    user32.SetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_long]
    user32.SetWindowLongW.restype = ctypes.c_long
    user32.RegisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int, wintypes.UINT, wintypes.UINT]
    user32.RegisterHotKey.restype = wintypes.BOOL
    user32.UnregisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.UnregisterHotKey.restype = wintypes.BOOL
    user32.PeekMessageW.argtypes = [
        ctypes.POINTER(wintypes.MSG),
        wintypes.HWND,
        wintypes.UINT,
        wintypes.UINT,
        wintypes.UINT,
    ]
    user32.PeekMessageW.restype = wintypes.BOOL
    return user32


def _set_win32_click_through(hwnd: int, enabled: bool) -> bool:
    if sys.platform != "win32":
        return False
    try:
        GWL_EXSTYLE = -20
        WS_EX_LAYERED = 0x00080000
        WS_EX_TRANSPARENT = 0x00000020
        user32 = _get_win32_user32()
        if user32 is None:
            return False
        style = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
        new_style = (style | WS_EX_LAYERED | WS_EX_TRANSPARENT) if enabled else (style & ~WS_EX_TRANSPARENT)
        user32.SetWindowLongW(hwnd, GWL_EXSTYLE, new_style)
        return True
    except Exception:  # noqa: BLE001
        return False


class OverlayApp:
    """BabelLive 原生置顶透明悬浮字幕条，默认直连 http://127.0.0.1:8765/events。"""

    def __init__(self, server_url: str = "http://127.0.0.1:8765") -> None:
        self.server_url = server_url.rstrip("/")
        self.vm = OverlayViewModel()
        self._vm_lock = threading.Lock()
        self._stop = threading.Event()
        self._drag_x = 0
        self._drag_y = 0

    def run(self) -> None:
        import tkinter as tk

        root = tk.Tk()
        root.title("BabelLive Overlay")
        root.overrideredirect(True)
        root.attributes("-topmost", True)
        root.attributes("-alpha", self.vm.opacity)
        root.configure(bg="#0e1218")
        sw = root.winfo_screenwidth()
        sh = root.winfo_screenheight()
        w, h = min(920, int(sw * 0.74)), 220
        wrap_w = max(320, w - 36)
        root.geometry(f"{w}x{h}+{(sw - w) // 2}+{sh - h - 72}")

        header = tk.Frame(root, bg="#161c26", height=26)
        header.pack(fill="x")
        lbl_status = tk.Label(
            header,
            text="BabelLive · 连接中",
            fg="#9ca3af",
            bg="#161c26",
            font=("Microsoft YaHei", 9),
        )
        lbl_status.pack(side="left", padx=8)

        def _safe_after(ms: int, fn) -> None:  # noqa: ANN001
            if self._stop.is_set():
                return
            try:
                root.after(ms, fn)
            except tk.TclError:
                pass

        def _on_close() -> None:
            self._stop.set()
            try:
                root.destroy()
            except tk.TclError:
                pass

        root.protocol("WM_DELETE_WINDOW", _on_close)

        hotkey_ok = False

        def _toggle_ct() -> None:
            if not hotkey_ok:
                lbl_status.config(text="BabelLive · 热键不可用，已禁用穿透以防锁死")
                return
            with self._vm_lock:
                on = self.vm.toggle_click_through()
                status_line = self.vm.status_line
            _set_win32_click_through(root.winfo_id(), on)
            btn_ct.config(text="穿透:开(Ctrl+Shift+T解锁)" if on else "穿透:关")
            lbl_status.config(
                text=f"BabelLive · {'穿透中 (Ctrl+Shift+T 解锁)' if on else status_line}"
            )

        def _hide_copilot() -> None:
            copilot_frame.pack_forget()
            cur_x = root.winfo_x()
            cur_y = max(0, min(root.winfo_y(), max(0, sh - h - 40)))
            root.geometry(f"{w}x{h}+{cur_x}+{cur_y}")

        # 独立 Copilot 浮层卡片（绝不覆写对方字幕，打开时自动增高窗口防遮挡）
        copilot_frame = tk.Frame(root, bg="#182233", bd=1, relief="solid")
        cp_head = tk.Frame(copilot_frame, bg="#182233")
        cp_head.pack(fill="x", padx=6, pady=(4, 0))
        lbl_cp_title = tk.Label(
            cp_head, text="Copilot", fg="#93c5fd", bg="#182233", font=("Microsoft YaHei", 9, "bold")
        )
        lbl_cp_title.pack(side="left")
        tk.Button(
            cp_head,
            text="关闭",
            command=_hide_copilot,
            bg="#182233",
            fg="#9ca3af",
            bd=0,
            font=("Microsoft YaHei", 8),
        ).pack(side="right")
        cp_body = tk.Frame(copilot_frame, bg="#182233")
        cp_body.pack(fill="x", padx=8, pady=(2, 6))

        def _speak_text(text_to_say: str) -> None:
            def _w() -> None:
                try:
                    req = urllib.request.Request(
                        f"{self.server_url}/api/copilot/speak",
                        method="POST",
                        data=json.dumps({"text": text_to_say, "lang": "en"}).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                    )
                    with _local_open(req, timeout=8.0):
                        pass
                except Exception:  # noqa: BLE001
                    pass

            threading.Thread(target=_w, daemon=True).start()

        def _copy_text(text_to_copy: str) -> None:
            try:
                root.clipboard_clear()
                root.clipboard_append(text_to_copy)
                lbl_status.config(text="BabelLive · 已复制回复到剪贴板")
            except Exception:  # noqa: BLE001
                pass

        def _show_copilot(title: str, body_txt: str = "", replies: list[dict[str, Any]] | None = None) -> None:
            with self._vm_lock:
                self.vm.copilot_title = title
                self.vm.copilot_text = body_txt
            lbl_cp_title.config(text=title)
            for child in cp_body.winfo_children():
                child.destroy()
            if replies:
                for r in replies[:3]:
                    rtxt = str(r.get("text") or "").strip()
                    style = str(r.get("style") or "reply")
                    row = tk.Frame(cp_body, bg="#182233")
                    row.pack(fill="x", pady=2)
                    tk.Label(
                        row,
                        text=f"[{style}] {rtxt}",
                        fg="#e5e7eb",
                        bg="#182233",
                        anchor="w",
                        justify="left",
                        wraplength=max(240, wrap_w - 130),
                        font=("Microsoft YaHei", 9),
                    ).pack(side="left", fill="x", expand=True)
                    tk.Button(
                        row,
                        text="播报",
                        command=lambda t=rtxt: _speak_text(t),
                        bg="#233148",
                        fg="#93c5fd",
                        bd=0,
                        padx=5,
                        font=("Microsoft YaHei", 8),
                    ).pack(side="right", padx=2)
                    tk.Button(
                        row,
                        text="复制",
                        command=lambda t=rtxt: _copy_text(t),
                        bg="#233148",
                        fg="#a7f3d0",
                        bd=0,
                        padx=5,
                        font=("Microsoft YaHei", 8),
                    ).pack(side="right", padx=2)
            else:
                tk.Label(
                    cp_body,
                    text=body_txt,
                    fg="#e5e7eb",
                    bg="#182233",
                    anchor="w",
                    justify="left",
                    wraplength=wrap_w - 20,
                    font=("Microsoft YaHei", 10),
                ).pack(fill="x")
            copilot_frame.pack(fill="x", padx=12, pady=(4, 0), before=body)
            expanded_h = min(h + 135, max(h, sh - 80))
            cur_x = root.winfo_x()
            cur_y = max(0, min(root.winfo_y(), max(0, sh - expanded_h - 40)))
            root.geometry(f"{w}x{expanded_h}+{cur_x}+{cur_y}")

        def _post_copilot(ep: str) -> None:
            def _worker() -> None:
                try:
                    req = urllib.request.Request(
                        f"{self.server_url}{ep}",
                        method="POST",
                        data=b"{}",
                        headers={"Content-Type": "application/json"},
                    )
                    with _local_open(req, timeout=25.0) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                    mode_tag = "🧠本地LLM" if data.get("used_llm") else "⚡离线回退"
                    if "summary" in data:
                        title = f"BabelLive · 2 分钟摘要 ({mode_tag})"
                        parts = [str(data.get("summary") or "暂无内容")]
                        oqs = data.get("open_questions") or []
                        if oqs:
                            parts.append("待确认: " + "；".join(str(x) for x in oqs[:3]))
                        txt = "\n".join(parts)
                        _safe_after(0, lambda ti=title, t=txt: _show_copilot(ti, body_txt=t))
                    else:
                        title = f"BabelLive · 3 条英文回复建议 ({mode_tag})"
                        rs = data.get("replies") or []
                        if rs:
                            _safe_after(0, lambda ti=title, items=rs: _show_copilot(ti, replies=items))
                        else:
                            _safe_after(0, lambda ti=title: _show_copilot(ti, body_txt="暂无建议"))
                except Exception as exc:  # noqa: BLE001
                    _safe_after(0, lambda e=exc: lbl_status.config(text=f"BabelLive · Copilot失败: {e}"))

            threading.Thread(target=_worker, daemon=True).start()

        def _open_web() -> None:
            import webbrowser

            webbrowser.open(self.server_url)

        def _cycle_opacity() -> None:
            with self._vm_lock:
                nxt = 0.72 if self.vm.opacity > 0.85 else (0.98 if self.vm.opacity < 0.80 else 0.90)
                alpha = self.vm.set_opacity(nxt)
            root.attributes("-alpha", alpha)

        tk.Button(header, text="×", command=_on_close, bg="#161c26", fg="#f87171", bd=0).pack(
            side="right", padx=6
        )
        tk.Button(
            header, text="↗网页", command=_open_web, bg="#161c26", fg="#a7f3d0", bd=0
        ).pack(side="right", padx=4)
        tk.Button(
            header, text="透明", command=_cycle_opacity, bg="#161c26", fg="#d1d5db", bd=0
        ).pack(side="right", padx=4)
        tk.Button(
            header,
            text="3回复",
            command=lambda: _post_copilot("/api/copilot/replies"),
            bg="#161c26",
            fg="#93c5fd",
            bd=0,
        ).pack(side="right", padx=4)
        tk.Button(
            header,
            text="总结2m",
            command=lambda: _post_copilot("/api/copilot/summary"),
            bg="#161c26",
            fg="#93c5fd",
            bd=0,
        ).pack(side="right", padx=4)
        btn_ct = tk.Button(header, text="穿透:关", command=_toggle_ct, bg="#161c26", fg="#d1d5db", bd=0)
        btn_ct.pack(side="right", padx=4)

        def _start_drag(ev) -> None:
            self._drag_x = ev.x
            self._drag_y = ev.y

        def _do_drag(ev) -> None:
            root.geometry(f"+{root.winfo_x() + ev.x - self._drag_x}+{root.winfo_y() + ev.y - self._drag_y}")

        header.bind("<ButtonPress-1>", _start_drag)
        header.bind("<B1-Motion>", _do_drag)
        lbl_status.bind("<ButtonPress-1>", _start_drag)
        lbl_status.bind("<B1-Motion>", _do_drag)

        body = tk.Frame(root, bg="#0e1218")
        body.pack(fill="both", expand=True, padx=14, pady=6)
        lbl_peer = tk.Label(
            body,
            text="",
            fg="#e5e7eb",
            bg="#0e1218",
            anchor="w",
            justify="left",
            wraplength=wrap_w,
            font=("Microsoft YaHei", 13, "bold"),
        )
        lbl_peer.pack(fill="x")
        lbl_peer_sub = tk.Label(
            body,
            text="",
            fg="#93c5fd",
            bg="#0e1218",
            anchor="w",
            justify="left",
            wraplength=wrap_w,
            font=("Microsoft YaHei", 11),
        )
        lbl_peer_sub.pack(fill="x")
        lbl_me = tk.Label(
            body,
            text="",
            fg="#ffffff",
            bg="#0e1218",
            anchor="e",
            justify="right",
            wraplength=wrap_w,
            font=("Microsoft YaHei", 13, "bold"),
        )
        lbl_me.pack(fill="x", pady=(6, 0))
        lbl_me_sub = tk.Label(
            body,
            text="",
            fg="#a7f3d0",
            bg="#0e1218",
            anchor="e",
            justify="right",
            wraplength=wrap_w,
            font=("Microsoft YaHei", 11),
        )
        lbl_me_sub.pack(fill="x")

        def _refresh_ui() -> None:
            if self._stop.is_set():
                return
            with self._vm_lock:
                ct = self.vm.click_through
                status_line = self.vm.status_line
                peer_text = self.vm.peer_text
                peer_sub = self.vm.peer_sub
                me_text = self.vm.me_text
                me_sub = self.vm.me_sub
            if not ct:
                lbl_status.config(text=f"BabelLive · {status_line}")
            if peer_text:
                # 若已自带 CAM++ 说话人标签（如 [Peer-1] 或 [Alex]），不再重复拼 [对方]
                pt = peer_text if peer_text.startswith("[") else f"[对方] {peer_text}"
            else:
                pt = ""
            lbl_peer.config(text=pt)
            lbl_peer_sub.config(text=peer_sub)
            lbl_me.config(text=f"[我] {me_text}" if me_text else "")
            lbl_me_sub.config(text=me_sub)

        # 注册 Win32 全局热键 Ctrl+Shift+T 解锁/切换穿透（轮询 PeekMessageW，绝不阻塞 Tk）
        user32_ref = None
        if sys.platform == "win32":
            try:
                import ctypes
                from ctypes import wintypes

                user32_ref = _get_win32_user32()
                if user32_ref is not None:
                    MOD_CONTROL = 0x0002
                    MOD_SHIFT = 0x0004
                    WM_HOTKEY = 0x0312
                    PM_REMOVE = 0x0001
                    hotkey_ok = bool(user32_ref.RegisterHotKey(None, 1, MOD_CONTROL | MOD_SHIFT, ord("T")))
                    msg = wintypes.MSG()

                    def _poll_hotkey() -> None:
                        if self._stop.is_set():
                            return
                        while user32_ref.PeekMessageW(
                            ctypes.byref(msg), None, WM_HOTKEY, WM_HOTKEY, PM_REMOVE
                        ):
                            if msg.message == WM_HOTKEY and msg.wParam == 1:
                                _toggle_ct()
                        _safe_after(120, _poll_hotkey)

                    if hotkey_ok:
                        _safe_after(120, _poll_hotkey)
            except Exception:  # noqa: BLE001
                hotkey_ok = False

        if not hotkey_ok:
            # 热键注册失败时禁用鼠标穿透，并悬停提示，彻底杜绝用户被锁死无法点回窗口
            btn_ct.config(state="disabled", text="穿透:不可用", fg="#6b7280")
            tooltip_win: list[Any] = [None]

            def _show_ct_tip(ev) -> None:  # noqa: ANN001
                lbl_status.config(text="BabelLive · 热键 Ctrl+Shift+T 注册失败，已禁用穿透以防锁死")
                try:
                    if tooltip_win[0] is not None:
                        return
                    tip = tk.Toplevel(root)
                    tip.overrideredirect(True)
                    tip.attributes("-topmost", True)
                    tip.geometry(f"+{ev.x_root + 8}+{ev.y_root + 18}")
                    tk.Label(
                        tip,
                        text="全局热键 Ctrl+Shift+T 不可用，已禁用鼠标穿透以防窗口锁死",
                        bg="#1f2937",
                        fg="#fcd34d",
                        padx=6,
                        pady=3,
                        font=("Microsoft YaHei", 8),
                    ).pack()
                    tooltip_win[0] = tip
                except tk.TclError:
                    pass

            def _hide_ct_tip(_ev) -> None:  # noqa: ANN001
                tip = tooltip_win[0]
                tooltip_win[0] = None
                if tip is not None:
                    try:
                        tip.destroy()
                    except tk.TclError:
                        pass
                _refresh_ui()

            btn_ct.bind("<Enter>", _show_ct_tip)
            btn_ct.bind("<Leave>", _hide_ct_tip)

        def _listen_sse() -> None:
            while not self._stop.is_set():
                try:
                    with _local_open(f"{self.server_url}/events", timeout=20.0) as resp:
                        for raw in resp:
                            if self._stop.is_set():
                                return
                            line = raw.decode("utf-8", errors="replace").strip()
                            if not line.startswith("data: "):
                                continue
                            data = json.loads(line[6:])
                            with self._vm_lock:
                                self.vm.apply_state(data)
                            _safe_after(0, _refresh_ui)
                except Exception:  # noqa: BLE001
                    if self._stop.wait(timeout=1.0):
                        return

        threading.Thread(target=_listen_sse, name="overlay-sse", daemon=True).start()
        try:
            root.mainloop()
        finally:
            self._stop.set()
            if hotkey_ok and user32_ref is not None:
                try:
                    user32_ref.UnregisterHotKey(None, 1)
                except Exception:  # noqa: BLE001
                    pass


def start_overlay_in_thread(server_url: str = "http://127.0.0.1:8765") -> threading.Thread:
    app = OverlayApp(server_url=server_url)
    t = threading.Thread(target=app.run, name="overlay-ui", daemon=True)
    t.start()
    return t
