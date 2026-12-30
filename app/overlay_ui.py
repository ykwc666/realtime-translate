"""桌面置顶透明悬浮字幕窗（原生 tkinter + Win32 鼠标穿透，零额外依赖）。

- OverlayViewModel: 纯无头视图模型，100% 可单测
- OverlayApp: 置顶半透明无边框拖动窗，订阅本地 SSE /events 或内存快照
"""
from __future__ import annotations

import json
import sys
import threading
import urllib.request
from dataclasses import dataclass, field
from typing import Any


@dataclass
class OverlayViewModel:
    opacity: float = 0.88
    font_size: int = 18
    click_through: bool = False
    controls_open: bool = False
    me_text: str = ""
    me_sub: str = ""
    peer_text: str = ""
    peer_sub: str = ""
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
                self.peer_text = src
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


def _set_win32_click_through(hwnd: int, enabled: bool) -> bool:
    if sys.platform != "win32":
        return False
    try:
        import ctypes

        GWL_EXSTYLE = -20
        WS_EX_LAYERED = 0x00080000
        WS_EX_TRANSPARENT = 0x00000020
        user32 = ctypes.windll.user32
        style = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
        if enabled:
            new_style = style | WS_EX_LAYERED | WS_EX_TRANSPARENT
        else:
            new_style = style & ~WS_EX_TRANSPARENT
        user32.SetWindowLongW(hwnd, GWL_EXSTYLE, new_style)
        return True
    except Exception:  # noqa: BLE001
        return False


class OverlayApp:
    """原生置顶透明悬浮字幕条，默认连接 http://127.0.0.1:8765/events。"""

    def __init__(self, server_url: str = "http://127.0.0.1:8765") -> None:
        self.server_url = server_url.rstrip("/")
        self.vm = OverlayViewModel()
        self._stop = threading.Event()
        self._drag_x = 0
        self._drag_y = 0

    def run(self) -> None:
        import tkinter as tk

        root = tk.Tk()
        root.title("realtime-translate overlay")
        root.overrideredirect(True)
        root.attributes("-topmost", True)
        root.attributes("-alpha", self.vm.opacity)
        root.configure(bg="#0e1218")
        sw = root.winfo_screenwidth()
        sh = root.winfo_screenheight()
        w, h = min(900, int(sw * 0.72)), 148
        root.geometry(f"{w}x{h}+{(sw - w) // 2}+{sh - h - 72}")

        header = tk.Frame(root, bg="#161c26", height=24)
        header.pack(fill="x")
        lbl_status = tk.Label(
            header, text="realtime-translate · 连接中", fg="#9ca3af", bg="#161c26", font=("Microsoft YaHei", 9)
        )
        lbl_status.pack(side="left", padx=8)

        def _toggle_ct() -> None:
            on = self.vm.toggle_click_through()
            _set_win32_click_through(root.winfo_id(), on)
            btn_ct.config(text="穿透:开" if on else "穿透:关")

        def _post_copilot(ep: str) -> None:
            def _worker() -> None:
                try:
                    req = urllib.request.Request(f"{self.server_url}{ep}", method="POST", data=b"{}", headers={"Content-Type": "application/json"})
                    with urllib.request.urlopen(req, timeout=8.0) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                    if "summary" in data:
                        txt = str(data.get("summary") or "")
                    else:
                        rs = data.get("replies") or []
                        txt = rs[0]["text"] if rs else "暂无建议"
                    root.after(0, lambda t=txt: lbl_peer_sub.config(text=t))
                except Exception as exc:  # noqa: BLE001
                    root.after(0, lambda e=exc: lbl_status.config(text=f"Copilot失败: {e}"))

            threading.Thread(target=_worker, daemon=True).start()

        btn_quit = tk.Button(header, text="×", command=root.destroy, bg="#161c26", fg="#f87171", bd=0)
        btn_quit.pack(side="right", padx=6)
        btn_rep = tk.Button(header, text="3回复", command=lambda: _post_copilot("/api/copilot/replies"), bg="#161c26", fg="#93c5fd", bd=0)
        btn_rep.pack(side="right", padx=4)
        btn_sum = tk.Button(header, text="总结2m", command=lambda: _post_copilot("/api/copilot/summary"), bg="#161c26", fg="#93c5fd", bd=0)
        btn_sum.pack(side="right", padx=4)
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
        lbl_peer = tk.Label(body, text="", fg="#e5e7eb", bg="#0e1218", anchor="w", justify="left", font=("Microsoft YaHei", 14, "bold"))
        lbl_peer.pack(fill="x")
        lbl_peer_sub = tk.Label(body, text="", fg="#93c5fd", bg="#0e1218", anchor="w", justify="left", font=("Microsoft YaHei", 12))
        lbl_peer_sub.pack(fill="x")
        lbl_me = tk.Label(body, text="", fg="#ffffff", bg="#0e1218", anchor="e", justify="right", font=("Microsoft YaHei", 14, "bold"))
        lbl_me.pack(fill="x", pady=(6, 0))
        lbl_me_sub = tk.Label(body, text="", fg="#a7f3d0", bg="#0e1218", anchor="e", justify="right", font=("Microsoft YaHei", 12))
        lbl_me_sub.pack(fill="x")

        def _refresh_ui() -> None:
            lbl_status.config(text=f"realtime-translate · {self.vm.status_line}")
            lbl_peer.config(text=f"[对方] {self.vm.peer_text}" if self.vm.peer_text else "")
            lbl_peer_sub.config(text=self.vm.peer_sub)
            lbl_me.config(text=f"[我] {self.vm.me_text}" if self.vm.me_text else "")
            lbl_me_sub.config(text=self.vm.me_sub)

        def _listen_sse() -> None:
            while not self._stop.is_set():
                try:
                    with urllib.request.urlopen(f"{self.server_url}/events", timeout=20.0) as resp:
                        for raw in resp:
                            if self._stop.is_set():
                                return
                            line = raw.decode("utf-8", errors="replace").strip()
                            if not line.startswith("data: "):
                                continue
                            data = json.loads(line[6:])
                            self.vm.apply_state(data)
                            root.after(0, _refresh_ui)
                except Exception:  # noqa: BLE001
                    if self._stop.wait(timeout=1.0):
                        return

        threading.Thread(target=_listen_sse, name="overlay-sse", daemon=True).start()
        try:
            root.mainloop()
        finally:
            self._stop.set()


def start_overlay_in_thread(server_url: str = "http://127.0.0.1:8765") -> threading.Thread:
    app = OverlayApp(server_url=server_url)
    t = threading.Thread(target=app.run, name="overlay-ui", daemon=True)
    t.start()
    return t
