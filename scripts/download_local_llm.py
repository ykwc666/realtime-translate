"""下载本地量化 LLM GGUF 及官方 llama-server.exe（win-cpu-x64）。

支持模型：
  --model qwen3.5-0.8b   (unsloth/Qwen3.5-0.8B-GGUF)
  --model qwen3.5-2b     (unsloth/Qwen3.5-2B-GGUF)
  --model qwen2.5-1.5b   (Qwen/Qwen2.5-1.5B-Instruct-GGUF)
  --model all            下载全部
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
import zipfile
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
TARGET_DIR = ROOT / "models" / "llm"
BIN_DIR = TARGET_DIR / "bin"
SERVER_EXE = BIN_DIR / "llama-server.exe"

LLAMA_CPP_ZIP_URL = (
    "https://github.com/ggml-org/llama.cpp/releases/download/b13810/"
    "llama-b13810-bin-win-cpu-x64.zip"
)

MODELS: dict[str, dict] = {
    "qwen3.5-0.8b": {
        "filename": "Qwen3.5-0.8B-Q4_K_M.gguf",
        "min_bytes": 350 * 1024 * 1024,
        "sources": [
            (
                "ModelScope-direct",
                "https://modelscope.cn/models/unsloth/Qwen3.5-0.8B-GGUF/resolve/master/Qwen3.5-0.8B-Q4_K_M.gguf",
                False,
            ),
            (
                "HuggingFace-default",
                "https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/resolve/main/Qwen3.5-0.8B-Q4_K_M.gguf",
                True,
            ),
        ],
    },
    "qwen3.5-2b": {
        "filename": "Qwen3.5-2B-Q4_K_M.gguf",
        "min_bytes": 900 * 1024 * 1024,
        "sources": [
            (
                "ModelScope-direct",
                "https://modelscope.cn/models/unsloth/Qwen3.5-2B-GGUF/resolve/master/Qwen3.5-2B-Q4_K_M.gguf",
                False,
            ),
            (
                "HuggingFace-default",
                "https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/Qwen3.5-2B-Q4_K_M.gguf",
                True,
            ),
        ],
    },
    "hy-mt1.5-1.8b": {
        "filename": "HY-MT1.5-1.8B-Q4_K_M.gguf",
        "min_bytes": 900 * 1024 * 1024,
        "sources": [
            (
                "ModelScope-direct",
                "https://modelscope.cn/models/Tencent-Hunyuan/HY-MT1.5-1.8B-GGUF/resolve/master/HY-MT1.5-1.8B-Q4_K_M.gguf",
                False,
            ),
            (
                "HuggingFace-default",
                "https://huggingface.co/tencent/HY-MT1.5-1.8B-GGUF/resolve/main/HY-MT1.5-1.8B-Q4_K_M.gguf",
                True,
            ),
        ],
    },
    "qwen2.5-1.5b": {
        "filename": "qwen2.5-1.5b-instruct-q4_k_m.gguf",
        "min_bytes": 900 * 1024 * 1024,
        "sources": [
            (
                "ModelScope-direct",
                "https://modelscope.cn/models/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/master/qwen2.5-1.5b-instruct-q4_k_m.gguf",
                False,
            ),
            (
                "HuggingFace-default",
                "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf",
                True,
            ),
        ],
    },
}


def _is_valid_gguf(path: Path, min_bytes: int) -> bool:
    if not path.is_file() or path.stat().st_size < min_bytes:
        return False
    try:
        with path.open("rb") as f:
            return f.read(4) == b"GGUF"
    except OSError:
        return False


def _download_file(name: str, url: str, trust_env: bool, dst: Path, min_bytes: int, *, expect_gguf: bool = False) -> bool:
    part = dst.with_suffix(dst.suffix + ".part")
    sess = requests.Session()
    sess.trust_env = trust_env
    print(f"[download] 尝试源 {name}: {url}", flush=True)
    t0 = time.perf_counter()
    try:
        with sess.get(url, stream=True, timeout=(15, 60), allow_redirects=True) as resp:
            if resp.status_code != 200:
                print(f"[download] {name} HTTP {resp.status_code}", flush=True)
                return False
            total = int(resp.headers.get("Content-Length") or 0)
            got = 0
            last_log = 0.0
            with part.open("wb") as f:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if not chunk:
                        continue
                    f.write(chunk)
                    got += len(chunk)
                    now = time.perf_counter()
                    if now - last_log >= 3.0 or (total and got >= total):
                        pct = (got / total * 100.0) if total else 0.0
                        mb = got / (1024 * 1024)
                        spd = mb / max(0.01, now - t0)
                        total_mb = total / (1024 * 1024)
                        print(
                            f"[download] {name} -> {dst.name}: {mb:.1f}/{total_mb:.1f} MB ({pct:.1f}%) {spd:.1f} MB/s",
                            flush=True,
                        )
                        last_log = now
        if expect_gguf:
            if not _is_valid_gguf(part, min_bytes):
                print(f"[download] {name} 校验失败（非有效 GGUF 或体积不足）", flush=True)
                return False
        elif part.stat().st_size < min_bytes:
            print(f"[download] {name} 文件过小 ({part.stat().st_size} bytes)", flush=True)
            return False
        part.replace(dst)
        print(
            f"[download] 完成 {dst} ({dst.stat().st_size / (1024 * 1024):.1f} MB) 用时 {time.perf_counter() - t0:.1f}s",
            flush=True,
        )
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"[download] {name} 失败: {exc}", flush=True)
        return False


def ensure_llama_server() -> bool:
    if SERVER_EXE.is_file():
        print(f"[download] 已存在 {SERVER_EXE}，跳过下载", flush=True)
        return True
    BIN_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = TARGET_DIR / "llama-bin-win-cpu-x64.zip"
    if not _download_file("GitHub-llama.cpp", LLAMA_CPP_ZIP_URL, True, zip_path, 5 * 1024 * 1024):
        return False
    print(f"[extract] 解压到 {BIN_DIR} …", flush=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(BIN_DIR)
    if not SERVER_EXE.is_file():
        found = list(BIN_DIR.rglob("llama-server.exe"))
        if found:
            src_dir = found[0].parent
            for item in src_dir.iterdir():
                dst = BIN_DIR / item.name
                if not dst.exists():
                    shutil.move(str(item), str(dst))
    try:
        zip_path.unlink(missing_ok=True)
    except OSError:
        pass
    ok = SERVER_EXE.is_file()
    print(f"[extract] llama-server.exe ready={ok}: {SERVER_EXE}", flush=True)
    return ok


def ensure_model(key: str) -> bool:
    meta = MODELS[key]
    dst = TARGET_DIR / meta["filename"]
    min_b = int(meta["min_bytes"])
    if _is_valid_gguf(dst, min_b):
        print(
            f"[download] 已存在有效 GGUF {dst} ({dst.stat().st_size / (1024 * 1024):.1f} MB)，跳过",
            flush=True,
        )
        return True
    for name, url, trust_env in meta["sources"]:
        if _download_file(name, url, trust_env, dst, min_b, expect_gguf=True):
            return True
    return False


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="下载本地 LLM GGUF 与 llama-server.exe")
    ap.add_argument(
        "--model",
        choices=[*MODELS.keys(), "all"],
        default="hy-mt1.5-1.8b",
        help="要下载的模型（默认 hy-mt1.5-1.8b）",
    )
    args = ap.parse_args(argv)
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    ok_bin = ensure_llama_server()
    keys = list(MODELS.keys()) if args.model == "all" else [args.model]
    ok_all = ok_bin
    for k in keys:
        if not ensure_model(k):
            ok_all = False
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
