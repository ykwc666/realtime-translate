"""下载腾讯最新一代 Hy-MT3-1.8B-Q4_K_M.gguf（~1.35GB）到 models/llm/。"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "models" / "llm" / "Hy-MT3-1.8B-Q4_K_M.gguf"
URLS = [
    "https://hf-mirror.com/tencent/Hy-MT3-1.8B-GGUF/resolve/main/Hy-MT3-1.8B-Q4_K_M.gguf",
    "https://huggingface.co/tencent/Hy-MT3-1.8B-GGUF/resolve/main/Hy-MT3-1.8B-Q4_K_M.gguf",
]


def download() -> Path:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    if OUT_PATH.is_file() and OUT_PATH.stat().st_size > 1_000_000_000:
        print(f"[hy-mt3] 已存在: {OUT_PATH} ({OUT_PATH.stat().st_size / 1e6:.1f} MB)")
        return OUT_PATH
    tmp = OUT_PATH.with_suffix(".gguf.part")
    last_err: Exception | None = None
    for idx, url in enumerate(URLS):
        sess = requests.Session()
        sess.trust_env = idx > 0
        try:
            print(f"[hy-mt3] 下载中: {url}", flush=True)
            with sess.get(url, stream=True, timeout=60) as resp:
                resp.raise_for_status()
                total = int(resp.headers.get("content-length") or 0)
                got = 0
                last_pct = -1
                with tmp.open("wb") as f:
                    for chunk in resp.iter_content(chunk_size=1 << 20):
                        if chunk:
                            f.write(chunk)
                            got += len(chunk)
                            if total > 0:
                                pct = int(got * 100 / total)
                                if pct >= last_pct + 20:
                                    last_pct = pct
                                    print(f"[hy-mt3] {pct}% ({got/1e6:.0f}/{total/1e6:.0f} MB)", flush=True)
            if total and got < total:
                raise RuntimeError(f"incomplete: {got}/{total}")
            shutil.move(str(tmp), str(OUT_PATH))
            print(f"[hy-mt3] 完成: {OUT_PATH} ({OUT_PATH.stat().st_size / 1e6:.1f} MB)", flush=True)
            return OUT_PATH
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            print(f"[hy-mt3] 失败 ({url}): {exc}", flush=True)
            tmp.unlink(missing_ok=True)
    raise RuntimeError(f"无法下载 Hy-MT3-1.8B-Q4_K_M.gguf: {last_err}")


if __name__ == "__main__":
    try:
        download()
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
