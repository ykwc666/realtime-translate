"""下载纯英文流式 Zipformer-EN int8 模型（sherpa-onnx 官方，仅需 4 个文件约 75MB）。

来源：csukuangfj/sherpa-onnx-streaming-zipformer-en-2023-06-26
优先走 HuggingFace（使用系统代理），失败自动回退 hf-mirror（直连）。
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "models" / "sherpa-zipformer-en-online"
REPO = "csukuangfj/sherpa-onnx-streaming-zipformer-en-2023-06-26"

FILES = [
    ("encoder-epoch-99-avg-1-chunk-16-left-128.int8.onnx", "encoder.int8.onnx", 50_000_000),
    ("decoder-epoch-99-avg-1-chunk-16-left-128.onnx", "decoder.onnx", 1_000_000),
    ("joiner-epoch-99-avg-1-chunk-16-left-128.int8.onnx", "joiner.int8.onnx", 100_000),
    ("tokens.txt", "tokens.txt", 1_000),
]


def _download_one(remote_name: str, local_name: str, min_bytes: int) -> None:
    dest = OUT / local_name
    if dest.is_file() and dest.stat().st_size >= min_bytes:
        print(f"[skip] {local_name} 已就绪 ({dest.stat().st_size / 1e6:.2f} MB)", flush=True)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")

    candidates = [
        (f"https://huggingface.co/{REPO}/resolve/main/{remote_name}", True),
        (f"https://hf-mirror.com/{REPO}/resolve/main/{remote_name}", False),
    ]
    last_err: Exception | None = None
    for url, trust_env in candidates:
        for attempt in range(2):
            sess = requests.Session()
            sess.trust_env = trust_env
            try:
                t0 = time.perf_counter()
                print(f"[get] {local_name} <- {url} (proxy={trust_env})", flush=True)
                with sess.get(url, stream=True, timeout=(15, 60)) as r:
                    r.raise_for_status()
                    done = 0
                    with tmp.open("wb") as f:
                        for chunk in r.iter_content(chunk_size=1024 * 1024):
                            if not chunk:
                                continue
                            f.write(chunk)
                            done += len(chunk)
                if done < min_bytes:
                    raise RuntimeError(f"文件过小: {done} < {min_bytes}")
                tmp.replace(dest)
                dt = max(0.01, time.perf_counter() - t0)
                print(
                    f"[ok] {local_name} {done / 1e6:.2f} MB ({done / 1e6 / dt:.2f} MB/s)",
                    flush=True,
                )
                return
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                print(f"[retry] {local_name} try={attempt+1} failed: {exc}", flush=True)
                time.sleep(1.0)
            finally:
                sess.close()
    raise RuntimeError(f"下载失败 {local_name}: {last_err}")


def main() -> int:
    for remote_name, local_name, min_bytes in FILES:
        _download_one(remote_name, local_name, min_bytes)
    print(f"\n全部就绪 → {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
