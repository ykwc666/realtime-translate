"""可插拔上下文感知 LLM 翻译器（OpenAI-compatible SSE + 可选 llama_cpp）。

单次 Prompt 联合完成：
1. 基于近期对话上下文自动修正 ASR 同音误识；
2. 严格遵循动态术语表（Glossary）；
3. 输出自然口语译文，支持 token 级流式回调直接推屏。
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Any, Callable

import requests

from . import config
from .context_memory import Turn


class LlmError(RuntimeError):
    """LLM 翻译层基类异常。"""


class LlmUnavailableError(LlmError):
    """服务端不可达或 HTTP 错误。"""


class LlmTimeoutError(LlmError):
    """请求超时（触发上层无感降级回 CT2）。"""


@dataclass
class LlmMtConfig:
    base_url: str = "http://127.0.0.1:11434/v1"
    api_key: str = "local"
    model: str = "qwen2.5:1.5b"
    timeout_sec: float = 2.5
    temperature: float = 0.1

    @classmethod
    def from_env_and_config(cls) -> "LlmMtConfig":
        base_url = (
            os.environ.get("RT_LLM_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or str(getattr(config, "MT_LLM_BASE_URL", "http://127.0.0.1:11434/v1"))
        ).rstrip("/")
        api_key = (
            os.environ.get("RT_LLM_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or str(getattr(config, "MT_LLM_API_KEY", "local"))
        )
        model = (
            os.environ.get("RT_LLM_MODEL")
            or str(getattr(config, "MT_LLM_MODEL", "qwen2.5:1.5b"))
        )
        timeout_sec = float(getattr(config, "MT_LLM_TIMEOUT_SEC", 2.5) or 2.5)
        return cls(
            base_url=base_url,
            api_key=api_key,
            model=model,
            timeout_sec=timeout_sec,
        )


@dataclass
class LlmTranslateResult:
    text: str
    ms: float
    model: str
    prompt_messages: list[dict[str, str]]


def _clean_llm_output(text: str) -> str:
    s = (text or "").strip()
    if len(s) >= 2 and ((s[0] == '"' and s[-1] == '"') or (s[0] == "'" and s[-1] == "'")):
        s = s[1:-1].strip()
    return s


def build_translation_messages(
    text: str,
    src_lang: str,
    tgt_lang: str,
    *,
    context_turns: list[Turn] | None = None,
    glossary_entries: list[dict[str, str]] | None = None,
) -> list[dict[str, str]]:
    src_name = "Chinese" if src_lang == "zh" else "English"
    tgt_name = "English" if tgt_lang == "en" else "Chinese"
    sys_parts = [
        f"You are a real-time spoken {src_name}-to-{tgt_name} interpreter.",
        "Implicitly fix obvious ASR homophone or recognition errors using the conversation context.",
        "Preserve meaning, tone, pronouns, and terminology consistently.",
        f"Output ONLY the natural spoken {tgt_name} translation, with no explanations, quotes, or prefixes.",
    ]
    if glossary_entries:
        g_lines = [f"- {e['src']} => {e['tgt']}" for e in glossary_entries]
        sys_parts.append("Mandatory glossary:\n" + "\n".join(g_lines))
    if context_turns:
        c_lines = [f"[{t.role_label()}] {t.src} -> {t.tgt}" for t in context_turns]
        sys_parts.append("Recent conversation context:\n" + "\n".join(c_lines))
    return [
        {"role": "system", "content": "\n\n".join(sys_parts)},
        {"role": "user", "content": text},
    ]


class LlmTranslator:
    """OpenAI-compatible /chat/completions 流式翻译客户端。"""

    def __init__(self, cfg: LlmMtConfig | None = None) -> None:
        self.cfg = cfg or LlmMtConfig.from_env_and_config()
        self._session = requests.Session()

    def _endpoint(self) -> str:
        base = self.cfg.base_url.rstrip("/")
        if base.endswith("/chat/completions"):
            return base
        return f"{base}/chat/completions"

    def _headers(self) -> dict[str, str]:
        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.cfg.api_key}",
        }

    def chat_text(
        self,
        messages: list[dict[str, str]],
        *,
        stream: bool = False,
        on_token: Callable[[str], None] | None = None,
        max_tokens: int = 256,
        temperature: float | None = None,
        timeout_sec: float | None = None,
    ) -> str:
        payload: dict[str, Any] = {
            "model": self.cfg.model,
            "messages": messages,
            "temperature": self.cfg.temperature if temperature is None else float(temperature),
            "max_tokens": int(max_tokens),
            "stream": bool(stream),
        }
        to = self.cfg.timeout_sec if timeout_sec is None else float(timeout_sec)
        try:
            resp = self._session.post(
                self._endpoint(),
                headers=self._headers(),
                json=payload,
                timeout=to,
                stream=bool(stream),
            )
        except requests.Timeout as exc:
            raise LlmTimeoutError(f"LLM 请求超时 ({to}s): {exc}") from exc
        except requests.RequestException as exc:
            raise LlmUnavailableError(f"LLM 服务不可达: {exc}") from exc

        if resp.status_code >= 400:
            raise LlmUnavailableError(
                f"LLM HTTP {resp.status_code}: {resp.text[:200]}"
            )

        if not stream:
            try:
                data = resp.json()
                return str(data["choices"][0]["message"]["content"] or "")
            except (ValueError, KeyError, IndexError, TypeError) as exc:
                raise LlmUnavailableError(f"LLM 响应解析失败: {exc}") from exc

        chunks: list[str] = []
        try:
            for raw_line in resp.iter_lines(decode_unicode=True):
                if not raw_line:
                    continue
                line = raw_line.strip()
                if not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    break
                try:
                    ev = json.loads(body)
                except ValueError:
                    continue
                choices = ev.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                tok = delta.get("content")
                if not tok:
                    continue
                chunks.append(tok)
                if callable(on_token):
                    try:
                        on_token(tok)
                    except Exception:  # noqa: BLE001
                        pass
        except requests.Timeout as exc:
            raise LlmTimeoutError(f"LLM 流式读取超时: {exc}") from exc
        except requests.RequestException as exc:
            raise LlmUnavailableError(f"LLM 流式连接中断: {exc}") from exc
        finally:
            resp.close()
        return "".join(chunks)

    def translate(
        self,
        text: str,
        src_lang: str,
        tgt_lang: str,
        *,
        context_turns: list[Turn] | None = None,
        glossary_entries: list[dict[str, str]] | None = None,
        on_token: Callable[[str], None] | None = None,
    ) -> LlmTranslateResult:
        t0 = time.perf_counter()
        messages = build_translation_messages(
            text,
            src_lang,
            tgt_lang,
            context_turns=context_turns,
            glossary_entries=glossary_entries,
        )
        raw = self.chat_text(
            messages,
            stream=on_token is not None,
            on_token=on_token,
            max_tokens=192,
        )
        cleaned = _clean_llm_output(raw)
        ms = (time.perf_counter() - t0) * 1000.0
        return LlmTranslateResult(
            text=cleaned,
            ms=ms,
            model=self.cfg.model,
            prompt_messages=messages,
        )
