"""下载 sherpa-onnx 官方预注元数据的 3D-Speaker CAM++ 中英双语声纹模型（~28MB ONNX）。"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "models" / "speaker" / "campplus_cn_en_common_200k.onnx"
URLS = [
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx",
    "https://ghfast.top/https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx",
]


def _has_sherpa_metadata(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size < 20_000_000:
        return False
    try:
        import onnxruntime as ort

        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        meta = sess.get_modelmeta().custom_metadata_map or {}
        return bool(meta.get("model_type") or meta.get("framework"))
    except Exception:  # noqa: BLE001
        return False


def download() -> Path:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    if _has_sherpa_metadata(OUT_PATH):
        print(f"[speaker-cam++] 已存在且含 sherpa 元数据: {OUT_PATH} ({OUT_PATH.stat().st_size / 1e6:.1f} MB)")
        return OUT_PATH
    tmp = OUT_PATH.with_suffix(".onnx.part")
    last_err: Exception | None = None
    for idx, url in enumerate(URLS):
        sess = requests.Session()
        sess.trust_env = idx == 0
        try:
            print(f"[speaker-cam++] 下载中: {url}", flush=True)
            with sess.get(url, stream=True, timeout=60, allow_redirects=True) as resp:
                resp.raise_for_status()
                total = int(resp.headers.get("content-length") or 0)
                got = 0
                with tmp.open("wb") as f:
                    for chunk in resp.iter_content(chunk_size=1 << 18):
                        if chunk:
                            f.write(chunk)
                            got += len(chunk)
            if total and got < total:
                raise RuntimeError(f"incomplete: {got}/{total}")
            shutil.move(str(tmp), str(OUT_PATH))
            if not _has_sherpa_metadata(OUT_PATH):
                raise RuntimeError("downloaded model lacks sherpa-onnx metadata")
            print(f"[speaker-cam++] 完成: {OUT_PATH} ({OUT_PATH.stat().st_size / 1e6:.1f} MB)", flush=True)
            return OUT_PATH
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            print(f"[speaker-cam++] 失败 ({url}): {exc}", flush=True)
            tmp.unlink(missing_ok=True)
    raise RuntimeError(f"无法下载 sherpa-onnx CAM++ 模型: {last_err}")


if __name__ == "__main__":
    try:
        download()
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
