"""可插拔上下文感知 LLM 翻译器（OpenAI-compatible SSE + 可选 llama_cpp）。

单次 Prompt 联合完成：
1. 基于近期对话上下文自动修正 ASR 同音误识；
2. 严格遵循动态术语表（Glossary）；
3. 输出自然口语译文，支持 token 级流式回调直接推屏。
"""
from __future__ import annotations

import atexit
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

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
    disable_thinking: bool = False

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


_THINK_BLOCK_RE = re.compile(r"<think>[\s\S]*?</think>", re.I)


def _clean_llm_output(text: str) -> str:
    s = _THINK_BLOCK_RE.sub("", text or "").strip()
    if "<think>" in s:
        s = s.split("<think>", 1)[0].strip()
    if len(s) >= 2 and ((s[0] == '"' and s[-1] == '"') or (s[0] == "'" and s[-1] == "'")):
        s = s[1:-1].strip()
    return s


# 100% 静态固定前缀，让 llama-server --cache-reuse 最大化命中 KV-Cache
_STATIC_INTERPRETER_SYSTEM_PROMPT = (
    "Real-time ZH<->EN spoken interpreter. "
    "Fix obvious ASR homophone errors using context, strictly obey glossary terms, "
    "and output ONLY the natural spoken translation without quotes or notes."
)


def is_hy_mt_model(model_name: str) -> bool:
    low = (model_name or "").lower()
    return "hy-mt" in low or "hunyuan-mt" in low


_MAX_CONTEXT_TURN_CHARS = 140
_MAX_CONTEXT_TOTAL_CHARS = 650


def _cap_context_turns(
    context_turns: list[Turn] | None,
    *,
    max_turns: int = 5,
    max_turn_chars: int = _MAX_CONTEXT_TURN_CHARS,
    max_total_chars: int = _MAX_CONTEXT_TOTAL_CHARS,
) -> list[tuple[str, str, str]]:
    """裁剪上下文防止单条长独白塞爆本地 CPU prefill（优先保留最近几轮）。"""
    if not context_turns:
        return []
    kept: list[tuple[str, str, str]] = []
    total = 0
    for t in reversed(list(context_turns)[-max_turns:]):
        s = (t.src or "").strip()
        g = (t.tgt or "").strip()
        if len(s) > max_turn_chars:
            s = s[:max_turn_chars].rstrip() + "…"
        if len(g) > max_turn_chars:
            g = g[:max_turn_chars].rstrip() + "…"
        cost = len(s) + len(g) + 12
        if kept and total + cost > max_total_chars:
            break
        kept.append((t.role_label(), s, g))
        total += cost
    kept.reverse()
    return kept


def build_translation_messages(
    text: str,
    src_lang: str,
    tgt_lang: str,
    *,
    context_turns: list[Turn] | None = None,
    glossary_entries: list[dict[str, str]] | None = None,
    model_name: str = "",
) -> list[dict[str, str]]:
    capped_ctx = _cap_context_turns(context_turns)
    if is_hy_mt_model(model_name):
        # 腾讯 HY-MT1.5 官方无 system_prompt 模板（术语干预 + 上下文翻译）
        tgt_zh = "英语" if tgt_lang == "en" else "中文"
        parts: list[str] = []
        if glossary_entries:
            g_lines = [f"{e['src']} 翻译成 {e['tgt']}" for e in glossary_entries]
            parts.append("参考下面的翻译：\n" + "\n".join(g_lines))
        if capped_ctx:
            c_lines = [f"{s} -> {g}" for _role, s, g in capped_ctx]
            parts.append("\n".join(c_lines))
            parts.append(
                f"参考上面的信息，把下面的文本翻译成{tgt_zh}，注意不需要翻译上文，也不要额外解释：\n{text}"
            )
        else:
            parts.append(
                f"将以下文本翻译为{tgt_zh}，注意只需要输出翻译后的结果，不要额外解释：\n\n{text}"
            )
        return [{"role": "user", "content": "\n\n".join(parts)}]

    tgt_name = "English" if tgt_lang == "en" else "Chinese"
    user_parts: list[str] = []
    if glossary_entries:
        g_lines = [f"{e['src']}=>{e['tgt']}" for e in glossary_entries]
        user_parts.append("Glossary: " + "; ".join(g_lines))
    if capped_ctx:
        c_lines = [f"[{role}] {s} -> {g}" for role, s, g in capped_ctx]
        user_parts.append("Context:\n" + "\n".join(c_lines))
    user_parts.append(f"Translate to {tgt_name}:\n{text}")
    return [
        {"role": "system", "content": _STATIC_INTERPRETER_SYSTEM_PROMPT},
        {"role": "user", "content": "\n\n".join(user_parts)},
    ]


class LlmTranslator:
    """OpenAI-compatible /chat/completions 流式翻译客户端。"""

    def __init__(self, cfg: LlmMtConfig | None = None) -> None:
        self.cfg = cfg or LlmMtConfig.from_env_and_config()
        self._session = requests.Session()
        host = (urlparse(self.cfg.base_url).hostname or "").lower()
        if host in ("127.0.0.1", "localhost", "::1"):
            # 防止 Windows 系统代理劫持本地回环请求
            self._session.trust_env = False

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
        if self.cfg.disable_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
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
            # llama-server SSE 常不带 charset=utf-8，requests 默认会按 ISO-8859-1 解码导致中文乱码；
            # 这里强制按原始字节 + UTF-8 解码。
            for raw_bytes in resp.iter_lines(decode_unicode=False):
                if not raw_bytes:
                    continue
                line = raw_bytes.decode("utf-8", errors="replace").strip()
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
            model_name=self.cfg.model,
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


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class LocalLlamaTranslator:
    """托管本地 llama-server.exe sidecar（官方 multi-ISA AVX2 CPU + KV-cache 复用）。"""

    def __init__(
        self,
        model_path: Path | str | None = None,
        *,
        server_exe: Path | str | None = None,
        n_ctx: int | None = None,
        n_threads: int | None = None,
        temperature: float = 0.1,
    ) -> None:
        self.model_path = Path(
            model_path
            if model_path is not None
            else getattr(
                config,
                "MT_LOCAL_GGUF_PATH",
                config.MODELS_DIR / "llm" / "qwen2.5-1.5b-instruct-q4_k_m.gguf",
            )
        )
        self.server_exe = Path(
            server_exe
            if server_exe is not None
            else getattr(
                config,
                "MT_LOCAL_LLAMA_SERVER",
                config.MODELS_DIR / "llm" / "bin" / "llama-server.exe",
            )
        )
        self.n_ctx = int(n_ctx if n_ctx is not None else getattr(config, "MT_LLM_N_CTX", 2048))
        self.n_threads = int(
            n_threads if n_threads is not None else getattr(config, "MT_LLM_THREADS", 6)
        )
        self.temperature = float(temperature)
        self._proc: subprocess.Popen | None = None
        self._client: LlmTranslator | None = None
        self._port: int | None = None
        self._load_lock = threading.Lock()
        self._req_lock = threading.Lock()
        self._ready = threading.Event()
        self._load_error: Exception | None = None
        atexit.register(self.close)

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        self._client = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3.0)
            except Exception:  # noqa: BLE001
                try:
                    proc.kill()
                except Exception:  # noqa: BLE001
                    pass

    def _ensure_loaded(self) -> LlmTranslator:
        if self._client is not None and self._proc is not None and self._proc.poll() is None:
            return self._client
        with self._load_lock:
            if self._client is not None and self._proc is not None and self._proc.poll() is None:
                return self._client
            if not self.model_path.is_file():
                err = LlmUnavailableError(f"缺少本地 GGUF 模型: {self.model_path}")
                self._load_error = err
                self._ready.set()
                raise err
            if not self.server_exe.is_file():
                err = LlmUnavailableError(
                    f"缺少 llama-server.exe: {self.server_exe}（请运行 scripts/download_local_llm.py）"
                )
                self._load_error = err
                self._ready.set()
                raise err

            t0 = time.perf_counter()
            port = _pick_free_port()
            is_qwen3 = "qwen3" in self.model_path.name.lower()
            cmd = [
                str(self.server_exe),
                "-m",
                str(self.model_path),
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "-t",
                str(self.n_threads),
                "-c",
                str(self.n_ctx),
                "--cache-reuse",
                "256",
            ]
            if is_qwen3:
                cmd.extend(["--reasoning", "off", "--reasoning-budget", "0"])
            kwargs: dict[str, Any] = {
                "stdout": subprocess.DEVNULL,
                "stderr": subprocess.DEVNULL,
                "cwd": str(self.server_exe.parent),
            }
            if sys.platform == "win32":
                kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            try:
                print(
                    f"[load] 启动本地 llama-server ({self.model_path.name}, threads={self.n_threads}, port={port})…",
                    flush=True,
                )
                proc = subprocess.Popen(cmd, **kwargs)
                self._proc = proc
                self._port = port
                health_sess = requests.Session()
                health_sess.trust_env = False
                health_url = f"http://127.0.0.1:{port}/health"
                deadline = time.perf_counter() + 30.0
                while time.perf_counter() < deadline:
                    if proc.poll() is not None:
                        raise LlmUnavailableError(
                            f"llama-server 启动后意外退出 (returncode={proc.returncode})"
                        )
                    try:
                        r = health_sess.get(health_url, timeout=1.0)
                        if r.status_code == 200:
                            break
                    except requests.RequestException:
                        pass
                    time.sleep(0.2)
                else:
                    raise LlmTimeoutError("llama-server 30s 内未就绪")

                local_timeout = float(getattr(config, "MT_LLM_LOCAL_TIMEOUT_SEC", 10.0) or 10.0)
                self._client = LlmTranslator(
                    LlmMtConfig(
                        base_url=f"http://127.0.0.1:{port}/v1",
                        api_key="local",
                        model=self.model_path.name,
                        timeout_sec=local_timeout,
                        temperature=self.temperature,
                        disable_thinking=is_qwen3,
                    )
                )
                self._load_error = None
                self._ready.set()
                print(
                    f"[load] 本地 LLM sidecar 就绪 {(time.perf_counter() - t0):.1f}s (http://127.0.0.1:{port})",
                    flush=True,
                )
                return self._client
            except Exception as exc:  # noqa: BLE001
                self.close()
                err = exc if isinstance(exc, LlmError) else LlmUnavailableError(f"本地 LLM 启动失败: {exc}")
                self._load_error = err
                self._ready.set()
                raise err from exc

    def start_async_load(
        self,
        on_status: Callable[[str, float | None, str], None] | None = None,
    ) -> None:
        if self._client is not None and self._proc is not None and self._proc.poll() is None:
            if on_status:
                on_status("ready", 0.0, "already loaded")
            return

        def _bg() -> None:
            t0 = time.perf_counter()
            if on_status:
                on_status("loading", None, self.model_path.name)
            try:
                self._ensure_loaded()
                if on_status:
                    on_status("ready", (time.perf_counter() - t0) * 1000.0, "")
            except Exception as exc:  # noqa: BLE001
                if on_status:
                    on_status("error", (time.perf_counter() - t0) * 1000.0, str(exc))

        threading.Thread(target=_bg, name="local-llm-loader", daemon=True).start()

    def wait_ready(self, timeout: float = 60.0) -> bool:
        if self._client is not None:
            return True
        ok = self._ready.wait(timeout=timeout)
        if not ok:
            return False
        if self._load_error is not None:
            raise self._load_error
        return self._client is not None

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
        with self._req_lock:
            client = self._ensure_loaded()
            return client.chat_text(
                messages,
                stream=stream,
                on_token=on_token,
                max_tokens=max_tokens,
                temperature=temperature,
                timeout_sec=timeout_sec,
            )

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
        with self._req_lock:
            client = self._ensure_loaded()
            return client.translate(
                text,
                src_lang,
                tgt_lang,
                context_turns=context_turns,
                glossary_entries=glossary_entries,
                on_token=on_token,
            )


def create_llm_translator(
    cfg: LlmMtConfig | None = None,
) -> LlmTranslator | LocalLlamaTranslator:
    """按优先级选择 LLM 后端：
    1) 显式环境变量 RT_LLM_BASE_URL / OPENAI_BASE_URL 或 MT_LLM_BACKEND='http' -> HTTP OpenAI-compatible
    2) MT_LLM_BACKEND in ('auto','local') 且本地 GGUF 与 llama-server.exe 均存在 -> LocalLlamaTranslator
    3) 其他 -> HTTP LlmTranslator
    """
    backend = str(getattr(config, "MT_LLM_BACKEND", "auto") or "auto").strip().lower()
    env_url = (
        os.environ.get("RT_LLM_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or ""
    ).strip()
    if env_url or backend == "http":
        return LlmTranslator(cfg)
    gguf = Path(
        getattr(
            config,
            "MT_LOCAL_GGUF_PATH",
            config.MODELS_DIR / "llm" / "qwen2.5-1.5b-instruct-q4_k_m.gguf",
        )
    )
    server_exe = Path(
        getattr(
            config,
            "MT_LOCAL_LLAMA_SERVER",
            config.MODELS_DIR / "llm" / "bin" / "llama-server.exe",
        )
    )
    if backend in ("auto", "local") and gguf.is_file() and server_exe.is_file():
        return LocalLlamaTranslator(gguf, server_exe=server_exe)
    return LlmTranslator(cfg)


def create_copilot_llm_translator(
    cfg: LlmMtConfig | None = None,
) -> LlmTranslator | LocalLlamaTranslator | None:
    """专职 Copilot / 会后纪要的 LLM 客户端（HY-MT 不做 JSON 摘要，优先选 Qwen3.5 通用小模型）。"""
    env_url = (
        os.environ.get("RT_LLM_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or ""
    ).strip()
    if env_url:
        return LlmTranslator(cfg)
    copilot_gguf = Path(
        getattr(
            config,
            "COPILOT_LOCAL_GGUF_PATH",
            config.MODELS_DIR / "llm" / "Qwen3.5-0.8B-Q4_K_M.gguf",
        )
    )
    server_exe = Path(
        getattr(
            config,
            "MT_LOCAL_LLAMA_SERVER",
            config.MODELS_DIR / "llm" / "bin" / "llama-server.exe",
        )
    )
    if copilot_gguf.is_file() and server_exe.is_file():
        return LocalLlamaTranslator(copilot_gguf, server_exe=server_exe)
    return None
