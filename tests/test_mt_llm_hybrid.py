"""Dual-tier LLM + hybrid translator: streaming, context, glossary, fallback & API."""
from __future__ import annotations

import json
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from app.context_memory import DialogueMemory
from app.glossary import GlossaryStore
from app.mt_llm import LlmMtConfig, LlmTranslator
from app.translate import Translator
from scripts.subtitle_server import serve_in_thread


class _FakeSseLlmHandler(BaseHTTPRequestHandler):
    last_payload: dict | None = None
    mode: str = "ok"

    def log_message(self, fmt: str, *args) -> None:  # noqa: A003
        return

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        type(self).last_payload = body
        if type(self).mode == "error":
            self.send_response(500)
            self.end_headers()
            self.wfile.write(b"server error")
            return
        if body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for tok in ["The ", "tail latency ", "is 300ms."]:
                chunk = {"choices": [{"delta": {"content": tok}}]}
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        resp = {"choices": [{"message": {"content": "The tail latency is 300ms."}}]}
        self.wfile.write(json.dumps(resp).encode("utf-8"))


def _start_fake_llm() -> tuple[ThreadingHTTPServer, int]:
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _FakeSseLlmHandler)
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, port


def test_hybrid_emits_draft_streams_llm_and_bypasses_canned(tmp_path: Path, monkeypatch) -> None:
    httpd, port = _start_fake_llm()
    _FakeSseLlmHandler.mode = "ok"
    try:
        mem = DialogueMemory(max_turns=5)
        mem.add_turn(channel="peer", src_lang="en", tgt_lang="zh", src="What about latency?", tgt="延迟怎么样？")
        gs = GlossaryStore(tmp_path / "g.json")
        gs.add("尾延迟", "tail latency", lang="zh-en")

        llm = LlmTranslator(LlmMtConfig(base_url=f"http://127.0.0.1:{port}/v1", model="mock", timeout_sec=2.0))
        tr = Translator(lazy_init=True, engine="hybrid", memory=mem, glossary=gs, llm_client=llm)
        # Mock CT2 draft so test doesn't load real weights
        monkeypatch.setattr(tr, "_translate_ct2_or_tf", lambda text, src, tgt: ("FAST_DRAFT", "FAST_DRAFT", False))

        drafts: list[str] = []
        tokens: list[str] = []
        res = tr.translate(
            "天气怎么样",  # 若走 mt_postedit 会被强行改成 "How's the weather?"；LLM 路径必须绕过
            src_lang="zh",
            channel="me",
            on_draft=drafts.append,
            on_token=tokens.append,
        )
        assert drafts == ["FAST_DRAFT"]
        assert "".join(tokens) == "The tail latency is 300ms."
        assert res.text == "The tail latency is 300ms."
        assert res.engine == "hybrid"
        assert res.fallback_used is False

        all_prompt = "\n".join(m["content"] for m in _FakeSseLlmHandler.last_payload["messages"])
        sys_prompt = _FakeSseLlmHandler.last_payload["messages"][0]["content"]
        # KV-Cache 固定前缀：system 不得包含动态上下文
        assert "What about latency?" not in sys_prompt
        assert "What about latency?" in all_prompt
        assert len(mem) == 2
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_llm_error_gracefully_falls_back_to_ct2(tmp_path: Path, monkeypatch) -> None:
    httpd, port = _start_fake_llm()
    _FakeSseLlmHandler.mode = "error"
    try:
        llm = LlmTranslator(LlmMtConfig(base_url=f"http://127.0.0.1:{port}/v1", model="mock", timeout_sec=1.0))
        tr = Translator(lazy_init=True, engine="hybrid", llm_client=llm)
        monkeypatch.setattr(tr, "_translate_ct2_or_tf", lambda text, src, tgt: ("CT2_SAFE", "CT2_SAFE", False))

        res = tr.translate("你好世界", src_lang="zh")
        assert res.text == "CT2_SAFE"
        assert res.engine == "ct2"
        assert res.fallback_used is True
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_glossary_http_api_crud(tmp_path: Path) -> None:
    gs = GlossaryStore(tmp_path / "api_g.json")
    httpd, _t = serve_in_thread(host="127.0.0.1", port=0, state_path=tmp_path / "s.json", glossary_store=gs)
    port = httpd.server_address[1]
    base = f"http://127.0.0.1:{port}/api/glossary"
    try:
        req = urllib.request.Request(
            base,
            data=json.dumps({"src": "网关", "tgt": "API gateway"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=2.0) as resp:
            assert json.loads(resp.read().decode("utf-8"))["ok"] is True

        with urllib.request.urlopen(base, timeout=2.0) as resp:
            entries = json.loads(resp.read().decode("utf-8"))["entries"]
        assert len(entries) == 1 and entries[0]["tgt"] == "API gateway"

        del_req = urllib.request.Request(f"{base}?src=%E7%BD%91%E5%85%B3", method="DELETE")
        with urllib.request.urlopen(del_req, timeout=2.0) as resp:
            assert json.loads(resp.read().decode("utf-8"))["ok"] is True
        assert gs.list_entries() == []
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_think_tag_stripped_and_smart_route(monkeypatch) -> None:
    from app import config as cfg
    from app.mt_llm import _clean_llm_output

    assert _clean_llm_output("<think>Let me translate carefully.</think>Hello there.") == "Hello there."
    assert _clean_llm_output('"<think>x</think>Good morning."') == "Good morning."

    monkeypatch.setattr(cfg, "MT_SMART_ROUTE_SIMPLE", True)
    tr = Translator(lazy_init=True, engine="llm")
    monkeypatch.setattr(tr, "_translate_ct2_or_tf", lambda text, src, tgt: ("FAST_OK", "FAST_OK", False))
    r = tr.translate("好的谢谢", src_lang="zh", record_memory=False)
    assert r.text == "FAST_OK" and r.engine == "ct2" and r.fallback_used is False


def test_hy_mt_official_prompt_template() -> None:
    from app.context_memory import Turn
    from app.mt_llm import build_translation_messages

    msgs = build_translation_messages(
        "等网关压测完再说",
        "zh",
        "en",
        context_turns=[Turn(channel="peer", src_lang="en", tgt_lang="zh", src="Ready?", tgt="准备好了吗？")],
        glossary_entries=[{"src": "网关", "tgt": "API gateway"}, {"src": "压测", "tgt": "load testing"}],
        model_name="HY-MT1.5-1.8B-Q4_K_M.gguf",
    )
    assert len(msgs) == 1 and msgs[0]["role"] == "user"
    content = msgs[0]["content"]
    assert "网关 翻译成 API gateway" in content
    assert "参考上面的信息，把下面的文本翻译成英语" in content
    assert "等网关压测完再说" in content


