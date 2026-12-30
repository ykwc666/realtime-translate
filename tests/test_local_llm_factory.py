"""create_llm_translator selection rules (no real GGUF loaded)."""
from __future__ import annotations

from pathlib import Path

from app import config
from app.mt_llm import LlmTranslator, LocalLlamaTranslator, create_llm_translator


def test_factory_prefers_env_http_over_local_gguf(tmp_path: Path, monkeypatch) -> None:
    fake_gguf = tmp_path / "model.gguf"
    fake_gguf.write_bytes(b"GGUF")
    fake_exe = tmp_path / "llama-server.exe"
    fake_exe.write_bytes(b"MZ")
    monkeypatch.setattr(config, "MT_LLM_BACKEND", "auto")
    monkeypatch.setattr(config, "MT_LOCAL_GGUF_PATH", fake_gguf)
    monkeypatch.setattr(config, "MT_LOCAL_LLAMA_SERVER", fake_exe)
    monkeypatch.delenv("RT_LLM_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)

    # 无 env URL + 本地 GGUF 与 server 均存在 -> LocalLlamaTranslator
    inst = create_llm_translator()
    assert isinstance(inst, LocalLlamaTranslator)
    assert inst.model_path == fake_gguf
    assert inst.server_exe == fake_exe

    # 显式 RT_LLM_BASE_URL -> 切回 HTTP LlmTranslator
    monkeypatch.setenv("RT_LLM_BASE_URL", "https://api.example.com/v1")
    inst_http = create_llm_translator()
    assert isinstance(inst_http, LlmTranslator)
    assert inst_http.cfg.base_url == "https://api.example.com/v1"


def test_factory_falls_back_to_http_when_gguf_missing(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(config, "MT_LLM_BACKEND", "auto")
    monkeypatch.setattr(config, "MT_LOCAL_GGUF_PATH", tmp_path / "missing.gguf")
    monkeypatch.setattr(config, "MT_LOCAL_LLAMA_SERVER", tmp_path / "missing.exe")
    monkeypatch.delenv("RT_LLM_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)

    inst = create_llm_translator()
    assert isinstance(inst, LlmTranslator)
