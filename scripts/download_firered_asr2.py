"""下载 FireRedASR2-CTC-zh_en-int8（~776MB，支持中文/方言/中英混说）到 models/sherpa-firered-asr2-ctc/。"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "models" / "sherpa-firered-asr2-ctc"
REPO = "csukuangfj2/sherpa-onnx-fire-red-asr2-ctc-zh_en-int8-2026-02-25"
FILES = [
    ("model.int8.onnx", 500_000_000),
    ("tokens.txt", 10_000),
]


def _download_one(fname: str, min_bytes: int) -> Path:
    dest = OUT_DIR / fname
    if dest.is_file() and dest.stat().st_size >= min_bytes:
        print(f"[firered2] 已存在: {dest} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    urls = [
        f"https://hf-mirror.com/{REPO}/resolve/main/{fname}",
        f"https://huggingface.co/{REPO}/resolve/main/{fname}",
    ]
    last_err: Exception | None = None
    for idx, url in enumerate(urls):
        sess = requests.Session()
        sess.trust_env = idx > 0
        try:
            print(f"[firered2] 下载中: {url}", flush=True)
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
                            if total > 10_000_000:
                                pct = int(got * 100 / total)
                                if pct >= last_pct + 25:
                                    last_pct = pct
                                    print(f"[firered2] {fname} {pct}% ({got/1e6:.0f}/{total/1e6:.0f} MB)", flush=True)
            if total and got < total:
                raise RuntimeError(f"incomplete: {got}/{total}")
            shutil.move(str(tmp), str(dest))
            print(f"[firered2] 完成: {dest} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
            return dest
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            print(f"[firered2] 失败 ({url}): {exc}", flush=True)
            tmp.unlink(missing_ok=True)
    raise RuntimeError(f"无法下载 {fname}: {last_err}")


def download() -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for fname, min_b in FILES:
        _download_one(fname, min_b)
    return OUT_DIR


if __name__ == "__main__":
    try:
        download()
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
