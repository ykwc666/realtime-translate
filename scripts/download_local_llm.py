"""下载本地量化 LLM（Qwen2.5-1.5B-Instruct Q4_K_M GGUF）及官方 llama-server.exe（win-cpu-x64）。

模型优先走 ModelScope 直连；llama.cpp 二进制走 GitHub Releases（自动解包到 models/llm/bin/）。
"""
from __future__ import annotations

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
FILENAME = "qwen2.5-1.5b-instruct-q4_k_m.gguf"
TARGET_PATH = TARGET_DIR / FILENAME
MIN_VALID_BYTES = 900 * 1024 * 1024

LLAMA_CPP_ZIP_URL = (
    "https://github.com/ggml-org/llama.cpp/releases/download/b13810/"
    "llama-b13810-bin-win-cpu-x64.zip"
)

SOURCES = [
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
]


def _download_file(name: str, url: str, trust_env: bool, dst: Path, min_bytes: int) -> bool:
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
                            f"[download] {name}: {mb:.1f}/{total_mb:.1f} MB ({pct:.1f}%) {spd:.1f} MB/s",
                            flush=True,
                        )
                        last_log = now
        if part.stat().st_size < min_bytes:
            print(
                f"[download] {name} 文件过小 ({part.stat().st_size} bytes)，放弃",
                flush=True,
            )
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
    # 兼容 zip 内可能嵌套子目录的情况
    if not SERVER_EXE.is_file():
        found = list(BIN_DIR.rglob("llama-server.exe"))
        if found:
            src_dir = found[0].parent
            for item in src_dir.iterdir():
                dst = BIN_DIR / item.name
                if dst.exists():
                    continue
                shutil.move(str(item), str(dst))
    try:
        zip_path.unlink(missing_ok=True)
    except OSError:
        pass
    ok = SERVER_EXE.is_file()
    print(f"[extract] llama-server.exe ready={ok}: {SERVER_EXE}", flush=True)
    return ok


def main() -> int:
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    ok_model = TARGET_PATH.is_file() and TARGET_PATH.stat().st_size >= MIN_VALID_BYTES
    if ok_model:
        print(
            f"[download] 已存在 {TARGET_PATH} ({TARGET_PATH.stat().st_size / (1024 * 1024):.1f} MB)，跳过模型下载",
            flush=True,
        )
    else:
        for name, url, trust_env in SOURCES:
            if _download_file(name, url, trust_env, TARGET_PATH, MIN_VALID_BYTES):
                ok_model = True
                break
    ok_bin = ensure_llama_server()
    if not (ok_model and ok_bin):
        print(f"[download] 未全部就绪 model={ok_model} bin={ok_bin}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
