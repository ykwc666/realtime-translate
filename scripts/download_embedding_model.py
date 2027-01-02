"""下载多语种 INT8 ONNX Embedding 模型（Xenova/multilingual-e5-small，~118MB）到 models/embed/multilingual-e5-small/。"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "models" / "embed" / "multilingual-e5-small"

FILES = [
    (
        "model_quantized.onnx",
        50_000_000,
        [
            "https://hf-mirror.com/Xenova/multilingual-e5-small/resolve/main/onnx/model_quantized.onnx",
            "https://huggingface.co/Xenova/multilingual-e5-small/resolve/main/onnx/model_quantized.onnx",
        ],
    ),
    (
        "tokenizer.json",
        100_000,
        [
            "https://hf-mirror.com/Xenova/multilingual-e5-small/resolve/main/tokenizer.json",
            "https://huggingface.co/Xenova/multilingual-e5-small/resolve/main/tokenizer.json",
        ],
    ),
]


def _download_one(filename: str, min_bytes: int, urls: list[str]) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / filename
    if out_path.is_file() and out_path.stat().st_size >= min_bytes:
        print(f"[embed] 已存在: {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")
        return out_path

    tmp = out_path.with_suffix(out_path.suffix + ".part")
    last_err: Exception | None = None
    for idx, url in enumerate(urls):
        sess = requests.Session()
        # hf-mirror 直连不走系统代理，huggingface.co 沿用系统代理
        sess.trust_env = idx > 0
        try:
            print(f"[embed] 下载中: {url}")
            with sess.get(url, stream=True, timeout=60) as resp:
                resp.raise_for_status()
                total = int(resp.headers.get("content-length") or 0)
                got = 0
                with tmp.open("wb") as f:
                    for chunk in resp.iter_content(chunk_size=1 << 18):
                        if chunk:
                            f.write(chunk)
                            got += len(chunk)
            if total and got < total:
                raise RuntimeError(f"incomplete download: {got}/{total}")
            if got < min_bytes:
                raise RuntimeError(f"file too small: {got} < {min_bytes}")
            shutil.move(str(tmp), str(out_path))
            print(f"[embed] 完成: {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")
            return out_path
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            print(f"[embed] 失败 ({url}): {exc}")
            if tmp.exists():
                tmp.unlink(missing_ok=True)
    raise RuntimeError(f"无法下载 {filename}: {last_err}")


def download() -> Path:
    for filename, min_bytes, urls in FILES:
        _download_one(filename, min_bytes, urls)
    return OUT_DIR


if __name__ == "__main__":
    try:
        download()
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
