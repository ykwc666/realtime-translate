"""下载 Pipecat Smart Turn v3.2 CPU INT8 ONNX 模型（~8MB）到 models/smart_turn.onnx。"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "models" / "smart_turn.onnx"
URLS = [
    "https://hf-mirror.com/pipecat-ai/smart-turn-v3/resolve/main/smart-turn-v3.2-cpu.onnx",
    "https://huggingface.co/pipecat-ai/smart-turn-v3/resolve/main/smart-turn-v3.2-cpu.onnx",
]


def download() -> Path:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    if OUT_PATH.is_file() and OUT_PATH.stat().st_size > 4_000_000:
        print(f"[smart-turn] 已存在: {OUT_PATH} ({OUT_PATH.stat().st_size / 1e6:.2f} MB)")
        return OUT_PATH

    tmp = OUT_PATH.with_suffix(".onnx.part")
    last_err: Exception | None = None
    for idx, url in enumerate(URLS):
        sess = requests.Session()
        # hf-mirror 直连不走系统代理，huggingface.co 沿用系统代理
        sess.trust_env = idx > 0
        try:
            print(f"[smart-turn] 下载中: {url}")
            with sess.get(url, stream=True, timeout=30) as resp:
                resp.raise_for_status()
                total = int(resp.headers.get("content-length") or 0)
                got = 0
                with tmp.open("wb") as f:
                    for chunk in resp.iter_content(chunk_size=1 << 17):
                        if chunk:
                            f.write(chunk)
                            got += len(chunk)
            if total and got < total:
                raise RuntimeError(f"incomplete download: {got}/{total}")
            shutil.move(str(tmp), str(OUT_PATH))
            print(f"[smart-turn] 完成: {OUT_PATH} ({OUT_PATH.stat().st_size / 1e6:.2f} MB)")
            return OUT_PATH
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            print(f"[smart-turn] 失败 ({url}): {exc}")
            if tmp.exists():
                tmp.unlink(missing_ok=True)
    raise RuntimeError(f"无法下载 smart-turn-v3.2-cpu.onnx: {last_err}")


if __name__ == "__main__":
    try:
        download()
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
