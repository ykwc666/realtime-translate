"""下载 NVIDIA Parakeet-TDT-0.6B-v2 int8 纯英文 2-Pass 定稿模型（sherpa-onnx 官方）。

来源：csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8
优先走 HuggingFace（使用系统代理），失败自动回退 hf-mirror（直连）。
"""
from __future__ import annotations

import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "models" / "sherpa-parakeet-tdt-en"
REPO = "csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8"

FILES = [
    ("encoder.int8.onnx", 100_000_000),
    ("decoder.int8.onnx", 1_000_000),
    ("joiner.int8.onnx", 500_000),
    ("tokens.txt", 1_000),
]


def _download_one(filename: str, min_bytes: int) -> None:
    dest = OUT / filename
    if dest.is_file() and dest.stat().st_size >= min_bytes:
        print(f"[skip] {filename} 已就绪 ({dest.stat().st_size / 1e6:.2f} MB)", flush=True)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")

    candidates = [
        (f"https://huggingface.co/{REPO}/resolve/main/{filename}", True),
        (f"https://hf-mirror.com/{REPO}/resolve/main/{filename}", False),
    ]
    last_err: Exception | None = None
    for url, trust_env in candidates:
        for attempt in range(2):
            sess = requests.Session()
            sess.trust_env = trust_env
            try:
                t0 = time.perf_counter()
                print(f"[get] {filename} <- {url} (proxy={trust_env})", flush=True)
                with sess.get(url, stream=True, timeout=(15, 120)) as r:
                    r.raise_for_status()
                    done = 0
                    last_log = t0
                    with tmp.open("wb") as f:
                        for chunk in r.iter_content(chunk_size=1024 * 1024):
                            if not chunk:
                                continue
                            f.write(chunk)
                            done += len(chunk)
                            now = time.perf_counter()
                            if now - last_log >= 3.0:
                                print(
                                    f"  ... {filename}: {done / 1e6:.1f} MB ({done / 1e6 / max(0.01, now - t0):.1f} MB/s)",
                                    flush=True,
                                )
                                last_log = now
                if done < min_bytes:
                    raise RuntimeError(f"文件过小: {done} < {min_bytes}")
                tmp.replace(dest)
                dt = max(0.01, time.perf_counter() - t0)
                print(
                    f"[ok] {filename} {done / 1e6:.2f} MB ({done / 1e6 / dt:.2f} MB/s)",
                    flush=True,
                )
                return
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                print(f"[retry] {filename} try={attempt+1} failed: {exc}", flush=True)
                time.sleep(1.0)
            finally:
                sess.close()
    raise RuntimeError(f"下载失败 {filename}: {last_err}")


def main() -> int:
    for filename, min_bytes in FILES:
        _download_one(filename, min_bytes)
    print(f"\n全部就绪 → {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
