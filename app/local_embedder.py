"""纯 CPU 轻量多语种 INT8 ONNX Embedding 引擎（零 PyTorch 运行时依赖）。

默认模型：Xenova/multilingual-e5-small (INT8 ONNX, ~118MB, 384 维, 支持中英及跨语言检索)
模型目录：models/embed/multilingual-e5-small/{model_quantized.onnx, tokenizer.json}

设计原则：
1. 严格遵守 8 核纯 CPU 线程预算（ORT intra_op=2, inter_op=1），不抢占音频/ASR 线程；
2. 零重依赖：仅使用 `tokenizers`（Rust）+ `onnxruntime` + `numpy`，不导入 torch / transformers；
3. 模型未下载时优雅降级返回 None，不影响原有 BM25 + N-gram 检索与全部单测。
"""
from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Sequence

import numpy as np

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from . import config

DEFAULT_EMBED_DIR = Path(config.ROOT) / "models" / "embed" / "multilingual-e5-small"
DEFAULT_EMBED_MODEL_FILE = "model_quantized.onnx"
DEFAULT_EMBED_TOKENIZER_FILE = "tokenizer.json"


def vec_to_blob(vec: np.ndarray) -> bytes:
    """将归一化后的 float32 向量压缩为 float16 字节串写入 SQLite BLOB（384d 仅 768 B）。"""
    arr = np.asarray(vec, dtype=np.float16).reshape(-1)
    return arr.tobytes()


def blob_to_vec(blob: bytes | memoryview) -> np.ndarray:
    """将 SQLite BLOB 还原为 float32 单位向量。"""
    return np.frombuffer(blob, dtype=np.float16).astype(np.float32)


class LocalOnnxEmbedder:
    """线程安全的本地 ONNX 多语种句向量编码器（支持 E5 query/passage 前缀）。"""

    def __init__(
        self,
        model_dir: Path | str = DEFAULT_EMBED_DIR,
        *,
        num_threads: int = 2,
        max_length: int = 256,
        query_prefix: str = "query: ",
        passage_prefix: str = "passage: ",
    ) -> None:
        self.model_dir = Path(model_dir)
        self.model_path = self.model_dir / DEFAULT_EMBED_MODEL_FILE
        self.tokenizer_path = self.model_dir / DEFAULT_EMBED_TOKENIZER_FILE
        if not self.model_path.is_file() or not self.tokenizer_path.is_file():
            raise FileNotFoundError(
                f"Embedding model files missing in {self.model_dir}: "
                f"need {DEFAULT_EMBED_MODEL_FILE} and {DEFAULT_EMBED_TOKENIZER_FILE}"
            )

        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self._query_prefix = query_prefix
        self._passage_prefix = passage_prefix
        self._max_length = int(max(32, max_length))
        self._lock = threading.Lock()

        tok = Tokenizer.from_file(str(self.tokenizer_path))
        tok.enable_truncation(max_length=self._max_length)
        pad_id = tok.token_to_id("<pad>")
        if pad_id is None:
            pad_id = tok.token_to_id("[PAD]")
        tok.enable_padding(pad_id=int(pad_id or 0), pad_token="<pad>" if tok.token_to_id("<pad>") is not None else "[PAD]")
        self._tokenizer = tok

        so = ort.SessionOptions()
        so.intra_op_num_threads = max(1, int(num_threads))
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self._session = ort.InferenceSession(
            str(self.model_path),
            sess_options=so,
            providers=["CPUExecutionProvider"],
        )
        self._input_names = {inp.name for inp in self._session.get_inputs()}
        out_shape = self._session.get_outputs()[0].shape
        self.dim = int(out_shape[-1]) if (out_shape and isinstance(out_shape[-1], int)) else 384

    def _encode_raw(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        with self._lock:
            encs = self._tokenizer.encode_batch(list(texts))
            input_ids = np.array([e.ids for e in encs], dtype=np.int64)
            attention_mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
            feeds: dict[str, np.ndarray] = {}
            if "input_ids" in self._input_names:
                feeds["input_ids"] = input_ids
            if "attention_mask" in self._input_names:
                feeds["attention_mask"] = attention_mask
            if "token_type_ids" in self._input_names:
                feeds["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)
            outputs = self._session.run(None, feeds)

        # Mean pooling with attention mask
        hidden = np.asarray(outputs[0], dtype=np.float32)  # (B, L, D)
        mask = attention_mask.astype(np.float32)[:, :, None]  # (B, L, 1)
        summed = (hidden * mask).sum(axis=1)
        counts = np.clip(mask.sum(axis=1), 1e-9, None)
        pooled = summed / counts
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        norms = np.clip(norms, 1e-12, None)
        return (pooled / norms).astype(np.float32)

    def encode_passage(self, text: str) -> np.ndarray:
        s = (text or "").strip()
        if not s:
            return np.zeros((self.dim,), dtype=np.float32)
        return self._encode_raw([f"{self._passage_prefix}{s}"])[0]

    def encode_query(self, text: str) -> np.ndarray:
        s = (text or "").strip()
        if not s:
            return np.zeros((self.dim,), dtype=np.float32)
        return self._encode_raw([f"{self._query_prefix}{s}"])[0]

    def encode_passages(self, texts: Sequence[str]) -> np.ndarray:
        prefixed = [f"{self._passage_prefix}{(t or '').strip()}" for t in texts]
        return self._encode_raw(prefixed)


_DEFAULT_LOCK = threading.Lock()
_DEFAULT_EMBEDDER: LocalOnnxEmbedder | None = None
_DEFAULT_CHECKED = False


def has_default_embedder_files(model_dir: Path | str = DEFAULT_EMBED_DIR) -> bool:
    d = Path(model_dir)
    return (d / DEFAULT_EMBED_MODEL_FILE).is_file() and (d / DEFAULT_EMBED_TOKENIZER_FILE).is_file()


def get_default_embedder() -> LocalOnnxEmbedder | None:
    """进程级懒加载单例：若本地已下载 ONNX Embedding 模型则返回实例，否则返回 None。"""
    global _DEFAULT_EMBEDDER, _DEFAULT_CHECKED
    if _DEFAULT_EMBEDDER is not None:
        return _DEFAULT_EMBEDDER
    if not has_default_embedder_files():
        _DEFAULT_CHECKED = True
        return None
    with _DEFAULT_LOCK:
        if _DEFAULT_EMBEDDER is not None:
            return _DEFAULT_EMBEDDER
        if not has_default_embedder_files():
            _DEFAULT_CHECKED = True
            return None
        _DEFAULT_CHECKED = True
        try:
            _DEFAULT_EMBEDDER = LocalOnnxEmbedder(DEFAULT_EMBED_DIR, num_threads=2)
        except Exception:  # noqa: BLE001
            _DEFAULT_EMBEDDER = None
        return _DEFAULT_EMBEDDER


def reset_default_embedder() -> None:
    """供测试重置默认单例。"""
    global _DEFAULT_EMBEDDER, _DEFAULT_CHECKED
    with _DEFAULT_LOCK:
        _DEFAULT_EMBEDDER = None
        _DEFAULT_CHECKED = False
