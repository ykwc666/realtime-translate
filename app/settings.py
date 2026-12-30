"""不可变 PipelineConfig 与 YAML 场景预设加载器。

与旧版 app/config.py 全局变量 100% 兼容：
- from_config_module() 读取当前 config 形成只读快照
- from_yaml() 读取 presets/*.yaml（支持预设短名如 call_low_latency）
- apply_to_config() 在进程启动时按需把预设应用回 app.config
"""
from __future__ import annotations

from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any

import yaml

from . import config

PRESETS_DIR = Path(config.ROOT) / "presets"


@dataclass(frozen=True)
class PipelineConfig:
    ASR_BACKEND: str = "sherpa_paraformer_online"
    ASR_FINAL_2PASS: bool = True
    ASR_2PASS_PARALLEL: bool = True
    ASR_2PASS_MERGE_MODE: str = "offline"
    ASR_THREADS_ONLINE: int = 3
    ASR_THREADS_OFFLINE: int = 2
    ASR_PUNCT_ENABLED: bool = True
    ASR_PUNCT_DISPLAY: bool = True

    VAD_BACKEND: str = "ten"
    VAD_TEN_THRESHOLD: float = 0.4
    VAD_SILENCE_SEC: float = 0.45
    VAD_SPEECH_RMS_MIN: float = 0.035
    VAD_MAX_UTT_SEC: float = 15.0

    MIC_DENOISE: bool = False
    MIC_AEC_ENABLED: bool = False
    TTS_MUTE_MIC: bool = False
    FINALIZE_WAIT_TTS: bool = False
    TTS_STREAM_PLAY: bool = True
    TTS_PERSISTENT_OUTPUT: bool = True

    PROGRESSIVE_BOOT: bool = True
    MT_BACKEND: str = "ct2"
    MT_ENGINE: str = "ct2"
    MT_THREADS: int = 4
    MT_TM_ENABLED: bool = True
    MT_DECODE_BEAM: int = 1
    MT_BEAM_MIN_SRC_CHARS: int = 20
    MT_DECODE_BEAM_LONG: int = 3
    MT_CONTEXT_TURNS: int = 5

    ENDPOINT_SEMANTIC_ENABLED: bool = False
    ENDPOINT_FAST_SILENCE_SEC: float = 0.25
    ENDPOINT_COMPLETION_WINDOW_SEC: float = 0.85
    ENDPOINT_COMPLETION_MAX_ROUNDS: int = 1
    STREAM_DRAFT_MT_ENABLED: bool = True

    @classmethod
    def from_config_module(cls, cfg: Any = config) -> "PipelineConfig":
        kwargs: dict[str, Any] = {}
        for f in fields(cls):
            if hasattr(cfg, f.name):
                kwargs[f.name] = getattr(cfg, f.name)
            else:
                kwargs[f.name] = f.default
        return cls(**kwargs)

    @classmethod
    def from_yaml(
        cls,
        preset: str | Path,
        base: "PipelineConfig | None" = None,
    ) -> "PipelineConfig":
        path = resolve_preset_path(preset)
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if not isinstance(raw, dict):
            raise ValueError(f"预设文件格式错误（需为映射）: {path}")
        valid_names = {f.name for f in fields(cls)}
        updates = {k: v for k, v in raw.items() if k in valid_names}
        base_cfg = base if base is not None else cls.from_config_module()
        return replace(base_cfg, **updates)

    def apply_to_config(self, cfg: Any = config) -> None:
        for f in fields(self):
            setattr(cfg, f.name, getattr(self, f.name))


def resolve_preset_path(preset: str | Path) -> Path:
    p = Path(preset)
    if p.is_file():
        return p
    name = str(preset).strip()
    for cand in (
        PRESETS_DIR / name,
        PRESETS_DIR / f"{name}.yaml",
        PRESETS_DIR / f"{name}.yml",
    ):
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"找不到场景预设: {preset}")


def list_presets() -> list[str]:
    if not PRESETS_DIR.is_dir():
        return []
    return sorted(
        p.stem for p in PRESETS_DIR.iterdir() if p.suffix in (".yaml", ".yml")
    )
