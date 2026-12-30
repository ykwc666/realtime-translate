"""PipelineConfig and YAML presets."""
from __future__ import annotations

from types import SimpleNamespace

from app.settings import PipelineConfig, list_presets


def test_list_presets_contains_defaults() -> None:
    presets = list_presets()
    assert "call_low_latency" in presets
    assert "meeting_high_acc" in presets


def test_from_yaml_and_apply_to_config() -> None:
    cfg = PipelineConfig.from_yaml("call_low_latency")
    assert cfg.ENDPOINT_SEMANTIC_ENABLED is True
    assert cfg.ENDPOINT_FAST_SILENCE_SEC == 0.25
    assert cfg.PROGRESSIVE_BOOT is True

    ns = SimpleNamespace()
    cfg.apply_to_config(ns)
    assert ns.ENDPOINT_SEMANTIC_ENABLED is True
    assert ns.MT_DECODE_BEAM == 1

    roundtrip = PipelineConfig.from_config_module(ns)
    assert roundtrip == cfg
