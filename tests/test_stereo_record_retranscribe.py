"""Dual-track duplex recording (O(N) separate wavs + legacy stereo) & diarized retranscribe."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf

from app.retranscribe import retranscribe_session
from app.session_record import SessionRecorder


class _StereoFakeAsr:
    def transcribe_offline_only(self, audio: np.ndarray):
        # 靠振幅区分合成的两路语音
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        if peak >= 0.6:
            return SimpleNamespace(text="How are you doing today.", ms=5.0)
        if peak >= 0.2:
            return SimpleNamespace(text="我今天挺好的。", ms=5.0)
        return SimpleNamespace(text="", ms=1.0)


class _StereoFakeMt:
    def translate(self, text: str, src_lang: str | None = None):
        if src_lang == "zh":
            return SimpleNamespace(text="I'm doing great today.", ms=1.0)
        return SimpleNamespace(text="你今天怎么样？", ms=1.0)


def test_dual_track_record_and_diarized_retranscribe(tmp_path: Path) -> None:
    sr = 16000
    sess = tmp_path / "duplex_sess"
    rec = SessionRecorder(session_dir=sess, mode="duplex", sample_rate=sr)
    me_seg1 = np.full(sr * 2, 0.35, dtype=np.float32) * np.sin(
        np.linspace(0, 200 * np.pi, sr * 2, dtype=np.float32)
    )
    silence = np.zeros(sr * 2, dtype=np.float32)
    peer_seg2 = np.full(sr * 2, 0.75, dtype=np.float32) * np.sin(
        np.linspace(0, 300 * np.pi, sr * 2, dtype=np.float32)
    )
    rec.write_chunk(me_seg1)
    rec.write_peer_chunk(silence)
    rec.write_chunk(silence)
    rec.write_peer_chunk(peer_seg2)
    rec.close()

    assert (sess / "mic_raw.wav").is_file()
    assert (sess / "peer_raw.wav").is_file()
    meta = json.loads((sess / "meta.json").read_text(encoding="utf-8"))
    assert meta["channels"] == 2
    assert meta["peer_wav"] == "peer_raw.wav"

    res = retranscribe_session(sess, asr=_StereoFakeAsr(), translator=_StereoFakeMt())
    assert res.report["diarization"] == "dual_track_wav"
    assert len(res.segments) >= 2
    assert res.segments[0].speaker == "我"
    assert res.segments[-1].speaker == "对方"

    md = (sess / "transcript.md").read_text(encoding="utf-8")
    srt = (sess / "transcript.srt").read_text(encoding="utf-8")
    assert "**[我]**" in md and "**[对方]**" in md
    assert "[我]" in srt and "[对方]" in srt


def test_legacy_stereo_wav_retranscribe_still_supported(tmp_path: Path) -> None:
    sr = 16000
    sess = tmp_path / "legacy_sess"
    sess.mkdir()
    me = np.concatenate(
        [
            np.full(sr * 2, 0.35, dtype=np.float32)
            * np.sin(np.linspace(0, 200 * np.pi, sr * 2, dtype=np.float32)),
            np.zeros(sr * 2, dtype=np.float32),
        ]
    )
    peer = np.concatenate(
        [
            np.zeros(sr * 2, dtype=np.float32),
            np.full(sr * 2, 0.75, dtype=np.float32)
            * np.sin(np.linspace(0, 300 * np.pi, sr * 2, dtype=np.float32)),
        ]
    )
    sf.write(str(sess / "duplex_raw.wav"), np.column_stack((me, peer)), sr, subtype="PCM_16")
    res = retranscribe_session(sess, asr=_StereoFakeAsr(), translator=_StereoFakeMt())
    assert res.report["diarization"] == "stereo_channel"
    assert res.segments[0].speaker == "我"
    assert res.segments[-1].speaker == "对方"
