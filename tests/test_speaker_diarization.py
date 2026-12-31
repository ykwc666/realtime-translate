"""在线说话人分离（CAM++ ONNX + 在线余弦质心聚类）及 Copilot/字幕归属测试。"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from app.context_memory import DialogueMemory
from app.meeting_copilot import _turns_to_monolingual, _turns_to_transcript
from app.overlay_ui import OverlayViewModel
from app.speaker_id import OnlineSpeakerTracker
from app.subtitle import SubtitleWriter


def test_online_speaker_clustering_synthetic() -> None:
    tracker = OnlineSpeakerTracker(threshold=0.6, max_speakers=3, label_prefix="Peer")

    # 构造 3 个正交声纹方向
    e1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    e1_b = np.array([0.96, 0.15, 0.0, 0.0], dtype=np.float32)
    e2 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    e3 = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
    e4 = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)

    m1 = tracker.assign_embedding(e1)
    assert m1.speaker_id == "Peer-1" and m1.is_new

    m1b = tracker.assign_embedding(e1_b)
    assert m1b.speaker_id == "Peer-1" and not m1b.is_new and m1b.similarity > 0.9

    m2 = tracker.assign_embedding(e2)
    assert m2.speaker_id == "Peer-2" and m2.is_new

    m3 = tracker.assign_embedding(e3)
    assert m3.speaker_id == "Peer-3" and m3.is_new
    assert tracker.speaker_count == 3

    # 超过 max_speakers=3 时不再新增，归入已有质心
    m4 = tracker.assign_embedding(e4)
    assert m4.speaker_id in ("Peer-1", "Peer-2", "Peer-3")
    assert tracker.speaker_count == 3


def test_speaker_label_flows_to_memory_copilot_subtitle_and_overlay(tmp_path) -> None:
    mem = DialogueMemory(max_turns=6)
    mem.add_turn(
        channel="peer",
        src_lang="en",
        tgt_lang="zh",
        src="I will own the backend rollout.",
        tgt="我来负责后端上线。",
        speaker="Peer-1",
    )
    mem.add_turn(
        channel="peer",
        src_lang="en",
        tgt_lang="zh",
        src="And I will handle the frontend QA.",
        tgt="我来负责前端测试。",
        speaker="Peer-2",
    )
    mem.add_turn(
        channel="me",
        src_lang="zh",
        tgt_lang="en",
        src="好的，辛苦两位。",
        tgt="Sounds good, thanks both.",
    )

    tr_full = _turns_to_transcript(mem.recent(5))
    assert "[Peer-1]" in tr_full
    assert "[Peer-2]" in tr_full
    assert "[Me]" in tr_full

    tr_zh = _turns_to_monolingual(mem.recent(5), "zh")
    assert "[Peer-1] 我来负责后端上线。" in tr_zh
    assert "[Peer-2] 我来负责前端测试。" in tr_zh

    sw = SubtitleWriter(tmp_path / "sub.json", write_disk=False)
    try:
        sw.final_channel(
            "peer",
            "I will own the backend rollout.",
            "我来负责后端上线。",
            src_lang="en",
            tgt_lang="zh",
            speaker="Peer-1",
        )
        time.sleep(0.08)
        snap = json.loads(sw.get_snapshot_json())
        assert snap["last"]["speaker"] == "Peer-1"

        vm = OverlayViewModel()
        vm.apply_state(snap)
        assert vm.peer_text.startswith("[Peer-1] ")
    finally:
        sw.close()


def test_campplus_real_onnx_same_speaker_self_consistency() -> None:
    import soundfile as sf

    tracker = OnlineSpeakerTracker()
    if not tracker.has_model():
        return
    wavs = sorted(Path("data").rglob("*.wav"))
    sample = None
    for w in wavs:
        a, sr = sf.read(str(w), dtype="float32")
        if a.ndim > 1:
            a = a.mean(axis=1)
        if sr == 16000 and len(a) >= 16000 * 3:
            sample = a
            break
    if sample is None:
        return
    # 同一音频的前半段与后半段应匹配为同一说话人 Peer-1
    m1 = tracker.identify(sample[: len(sample) // 2])
    m2 = tracker.identify(sample[len(sample) // 2 :])
    assert m1 is not None and m2 is not None
    assert m1.speaker_id == "Peer-1"
    assert m2.speaker_id == "Peer-1"
    assert m2.ms < 500.0
