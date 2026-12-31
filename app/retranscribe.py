"""会后重译：整段 wav → 能量分块 SenseVoice → MT → 双语稿。"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import config
from .asr_stream import StreamingAsr
from .audio_io import load_wav
from .punct import add_punctuation, punct_available
from .session_record import latest_session_dir
from .translate import Translator, detect_lang

# 句末（不含 ';'）；'.' 另走 _is_dot_sentence_end（数字/缩写保护）
_SENT_END_CHARS = frozenset("。？！?!")
_DOT_ABBREV = frozenset(
    {
        "mr",
        "mrs",
        "ms",
        "dr",
        "prof",
        "sr",
        "jr",
        "st",
        "vs",
        "etc",
        "approx",
        "dept",
        "gen",
        "gov",
        "lt",
        "col",
    }
)
_CHUNK_TARGET_SEC = 25.0
_CHUNK_SEARCH_SEC = 3.0
_ENERGY_WIN_SEC = 0.2
_SILENCE_DROP_RATIO = 0.95
_SILENCE_RMS = 0.008


@dataclass
class Segment:
    idx: int
    t0: float
    t1: float
    src: str
    tgt: str
    chunk_idx: int
    asr_ms: float
    mt_ms: float
    mt_path: str = "retranscribe"
    speaker: str = ""  # "" | "我" | "对方"


@dataclass
class RetranscribeResult:
    session_dir: Path
    segments: list[Segment] = field(default_factory=list)
    report: dict[str, Any] = field(default_factory=dict)


def resolve_session_dir(spec: str | Path) -> Path:
    s = str(spec).strip()
    if not s or s.lower() == "latest":
        latest = latest_session_dir()
        if latest is None:
            raise FileNotFoundError("data/sessions 下没有含 mic_raw.wav 的会话")
        return latest
    p = Path(s)
    if not p.is_absolute():
        # 允许 sessions 相对名或完整路径
        cand = Path(config.ROOT) / "data" / "sessions" / s
        if cand.is_dir():
            p = cand
    if not p.is_dir():
        raise FileNotFoundError(f"会话目录不存在: {p}")
    if not (p / "mic_raw.wav").exists() and not (p / "duplex_raw.wav").exists():
        raise FileNotFoundError(f"缺少 mic_raw.wav / duplex_raw.wav: {p}")
    return p


def _frame_energy(audio: np.ndarray, sr: int, win_sec: float = _ENERGY_WIN_SEC) -> np.ndarray:
    win = max(1, int(sr * win_sec))
    n = int(audio.size) // win
    if n <= 0:
        return np.zeros(0, dtype=np.float64)
    trimmed = audio[: n * win].reshape(n, win)
    return np.sqrt(np.mean(np.square(trimmed, dtype=np.float64), axis=1))


def split_chunks(
    audio: np.ndarray,
    sr: int = config.SAMPLE_RATE,
    target_sec: float = _CHUNK_TARGET_SEC,
    search_sec: float = _CHUNK_SEARCH_SEC,
) -> tuple[list[tuple[int, int]], int]:
    """返回 [(start, end), ...] 样本下标；以及丢弃的静音块数。"""
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if audio.size == 0:
        return [], 0
    target = int(target_sec * sr)
    search = int(search_sec * sr)
    win = max(1, int(_ENERGY_WIN_SEC * sr))
    chunks: list[tuple[int, int]] = []
    dropped = 0
    pos = 0
    n = int(audio.size)
    while pos < n:
        remain = n - pos
        if remain <= int(target * 1.2):
            end = n
        else:
            ideal = pos + target
            lo = max(pos + target // 2, ideal - search)
            hi = min(n - win, ideal + search)
            if hi <= lo:
                end = min(n, pos + target)
            else:
                # 在 [lo, hi] 找能量最低的 200ms 窗终点
                best_e = float("inf")
                best_end = ideal
                i = lo
                while i + win <= hi:
                    seg = audio[i : i + win]
                    e = float(np.sqrt(np.mean(np.square(seg, dtype=np.float64))))
                    if e < best_e:
                        best_e = e
                        best_end = i + win
                    i += win
                end = int(best_end)
        if end <= pos:
            end = min(n, pos + target)
        piece = audio[pos:end]
        rms = float(np.sqrt(np.mean(np.square(piece, dtype=np.float64)))) if piece.size else 0.0
        peak = float(np.max(np.abs(piece))) if piece.size else 0.0
        # 近全静音：帧静音占比高且峰值也极低（避免 AMI 弱电平整段被误丢）
        energies = _frame_energy(piece, sr)
        if energies.size:
            silent_ratio = float(np.mean(energies < _SILENCE_RMS))
        else:
            silent_ratio = 1.0
        is_silence = bool(
            piece.size
            and silent_ratio > _SILENCE_DROP_RATIO
            and peak < 0.02
            and rms < _SILENCE_RMS
        )
        if is_silence:
            dropped += 1
        else:
            chunks.append((pos, end))
        pos = end
    # 绝不因静音启发式交空结果：整段至少保留一刀给 SenseVoice
    if not chunks and audio.size:
        chunks = [(0, int(audio.size))]
        dropped = 0
    return chunks, dropped


def _is_contentful(text: str) -> bool:
    content = re.sub(r"[^\w\u4e00-\u9fff]+", "", text or "", flags=re.UNICODE)
    return len(content) >= 2


def _has_any_content(text: str) -> bool:
    """子句级：去标点后仍有 >=1 个字符（\\w 或汉字）。保留单字「对。」「嗯。」。"""
    content = re.sub(r"[^\w\u4e00-\u9fff]+", "", text or "", flags=re.UNICODE)
    return len(content) >= 1


def _latin_word_before(text: str, dot_i: int) -> str:
    j = dot_i - 1
    while j >= 0 and text[j].isalpha():
        j -= 1
    return text[j + 1 : dot_i]


def _is_dot_sentence_end(text: str, i: int) -> bool:
    """英文 '.'：排除 10.5 / a.m. / U.S. / Mr. Smith。"""
    if i < 0 or i >= len(text) or text[i] != ".":
        return False
    if (
        i > 0
        and i + 1 < len(text)
        and text[i - 1].isdigit()
        and text[i + 1].isdigit()
    ):
        return False
    word = _latin_word_before(text, i)
    if len(word) == 1:  # a.m. / U.S.
        return False
    if word.lower() in _DOT_ABBREV:  # Mr. Smith
        return False
    rest = text[i + 1 :]
    if not rest.strip():
        return True
    if re.match(r"\s+[A-Z]", rest):
        return True
    if re.match(r"\s+[\u4e00-\u9fff]", rest):
        return True
    return False


def _is_sentence_end_at(text: str, i: int) -> bool:
    if i < 0 or i >= len(text):
        return False
    ch = text[i]
    if ch in _SENT_END_CHARS:
        return True
    if ch == ".":
        return _is_dot_sentence_end(text, i)
    return False


def _tail_substantial(tail: str) -> bool:
    """切分触发：标点后内容 >=4 汉字或 >=3 英文词。"""
    t = re.sub(r"^[\s。？！?!.;]+", "", tail or "")
    if not t:
        return False
    cjk = len(re.findall(r"[\u4e00-\u9fff]", t))
    if cjk >= 4:
        return True
    words = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", t)
    return len(words) >= 3


def has_splitworthy_mid_end(text: str) -> bool:
    """存在不在串尾的句末标点，且其后内容足够长 → 值得拆。

    只看 ASR 原生文本；不调用标点模型。
    """
    t = text or ""
    n = len(t)
    for i in range(n - 1):
        if not _is_sentence_end_at(t, i):
            continue
        if _tail_substantial(t[i + 1 :]):
            return True
    return False


def _split_on_sentence_ends(t: str) -> list[str]:
    parts: list[str] = []
    start = 0
    i = 0
    n = len(t)
    while i < n:
        if _is_sentence_end_at(t, i):
            part = t[start : i + 1].strip()
            j = i + 1
            while j < n and t[j].isspace():
                j += 1
            if part and _has_any_content(part):
                parts.append(part)
            start = j
            i = j
            continue
        i += 1
    tail = t[start:].strip()
    if tail and _has_any_content(tail):
        parts.append(tail)
    elif tail and not parts:
        parts.append(tail)
    return parts


def split_sentences(text: str) -> list[str]:
    t = (text or "").strip()
    if not t:
        return []
    parts = _split_on_sentence_ends(t)
    if len(parts) >= 2:
        return parts
    # 已有真句末（含串尾 。）但只得一段 → 保持；假 '.'（10.5）也走这里
    if any(_is_sentence_end_at(t, i) for i in range(len(t))):
        return parts or ([t] if _is_contentful(t) else [])
    if "." in t:
        # 仅有受保护的 '.'，禁止再被拆，也不喂标点模型二次加工
        return [t] if _is_contentful(t) else []
    # 完全无句末：会后重译可补标点后再拆
    if punct_available():
        puncted, _ms = add_punctuation(t)
        t2 = (puncted or t).strip()
        parts2 = _split_on_sentence_ends(t2)
        return parts2 or ([t2] if _is_contentful(t2) else [])
    return [t] if _is_contentful(t) else []


def _alloc_timestamps(
    sentences: list[str], t0: float, t1: float
) -> list[tuple[float, float, str]]:
    if not sentences:
        return []
    weights = [max(1, len(re.sub(r"\s+", "", s))) for s in sentences]
    total = float(sum(weights)) or 1.0
    dur = max(0.0, t1 - t0)
    out: list[tuple[float, float, str]] = []
    cursor = t0
    for i, (s, w) in enumerate(zip(sentences, weights)):
        if i == len(sentences) - 1:
            end = t1
        else:
            end = cursor + dur * (w / total)
        out.append((cursor, end, s))
        cursor = end
    return out


def _alloc_timestamps_energy(
    sentences: list[str],
    audio_slice: np.ndarray,
    t0: float,
    t1: float,
    sr: int,
    *,
    search_sec: float = 0.6,
) -> tuple[list[tuple[float, float, str]], str]:
    """块内句界：在字符比例种子附近找能量谷；找不到则回退比例。

    返回 (stamped, mode)，mode ∈ {energy_split, approximate, energy_split+approximate}。
    """
    approx = _alloc_timestamps(sentences, t0, t1)
    if len(sentences) <= 1:
        return approx, "approximate"
    piece = np.asarray(audio_slice, dtype=np.float32).reshape(-1)
    energies = _frame_energy(piece, sr)
    if energies.size < 2:
        return approx, "approximate"

    frame_sec = float(_ENERGY_WIN_SEC)
    n_cuts = len(sentences) - 1
    cut_times: list[float] = []
    modes: list[str] = []
    prev = t0
    for i in range(n_cuts):
        seed = float(approx[i][1])
        remaining = n_cuts - i
        min_cut = prev + 0.05
        max_cut = t1 - 0.05 * remaining
        if max_cut <= min_cut:
            cut_times.append(min(max(seed, prev), t1))
            modes.append("approx")
            prev = cut_times[-1]
            continue
        lo = max(min_cut, seed - search_sec)
        hi = min(max_cut, seed + search_sec)
        lo_f = max(0, int((lo - t0) / frame_sec))
        hi_f = min(int(energies.size), int((hi - t0) / frame_sec) + 1)
        if hi_f <= lo_f + 1:
            cut = min(max(seed, min_cut), max_cut)
            cut_times.append(cut)
            modes.append("approx")
        else:
            region = energies[lo_f:hi_f]
            j = int(np.argmin(region))
            e = float(region[j])
            if e < _SILENCE_RMS * 2.0:
                cut = t0 + (lo_f + j + 0.5) * frame_sec
                cut = min(max(cut, min_cut), max_cut)
                cut_times.append(cut)
                modes.append("energy")
            else:
                cut = min(max(seed, min_cut), max_cut)
                cut_times.append(cut)
                modes.append("approx")
        prev = cut_times[-1]

    out: list[tuple[float, float, str]] = []
    cursor = t0
    for i, s in enumerate(sentences):
        end = cut_times[i] if i < len(cut_times) else t1
        if i == len(sentences) - 1:
            end = t1
        out.append((cursor, end, s))
        cursor = end

    if all(m == "energy" for m in modes):
        tag = "energy_split"
    elif any(m == "energy" for m in modes):
        tag = "energy_split+approximate"
    else:
        tag = "approximate"
    return out, tag


def _norm_cmp(text: str) -> str:
    return re.sub(r"[^\w\u4e00-\u9fff]+", "", (text or "").lower())


def compare_live(
    live_rows: list[dict], segments: list[Segment]
) -> dict[str, Any]:
    """粗对齐：会后句在实时稿中找不到近似 → live_missed；实时有、会后无 → 可另计。"""
    live_srcs = [_norm_cmp(r.get("src") or "") for r in live_rows]
    live_srcs = [s for s in live_srcs if s]
    post_srcs = [_norm_cmp(s.src) for s in segments if s.src.strip()]
    missed = 0
    for ps in post_srcs:
        if not ps:
            continue
        hit = False
        for ls in live_srcs:
            # 子串或较短一方覆盖 ≥0.6
            a, b = (ps, ls) if len(ps) <= len(ls) else (ls, ps)
            if not a:
                continue
            if a in b or (len(a) >= 4 and sum(1 for c in a if c in b) / len(a) >= 0.6):
                hit = True
                break
        if not hit:
            missed += 1
    wrong = 0
    for ls in live_srcs:
        if not ls:
            continue
        hit = False
        for ps in post_srcs:
            a, b = (ls, ps) if len(ls) <= len(ps) else (ps, ls)
            if a and (a in b or (len(a) >= 4 and sum(1 for c in a if c in b) / len(a) >= 0.6)):
                hit = True
                break
        if not hit:
            wrong += 1
    return {
        "live_utts": len(live_srcs),
        "post_segments": len(post_srcs),
        "live_missed": missed,
        "live_wrong": wrong,
    }


def _fmt_ts(sec: float) -> str:
    if sec < 0:
        sec = 0.0
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = sec % 60
    if h:
        return f"{h:02d}:{m:02d}:{s:06.3f}".replace(".", ",")
    return f"{m:02d}:{s:06.3f}".replace(".", ",")


_OUTPUT_NAMES = ("transcript.md", "transcript.srt", "transcript.jsonl", "report.json")


def _backup_previous_outputs(out_dir: Path) -> list[Path]:
    """重译会覆盖同名产物；覆盖前把旧稿改名留档，绝不静默丢数据。

    改名而不是复制：会话目录里 wav 才是原始数据，旧稿留在同一目录便于对照，
    `--post` 连跑多次也只增加几个 <name>.<时间戳>.bak。
    """
    stamp = time.strftime("%Y%m%d-%H%M%S")
    saved: list[Path] = []
    for name in _OUTPUT_NAMES:
        src = out_dir / name
        if not src.is_file():
            continue
        dst = src.with_name(f"{name}.{stamp}.bak")
        try:
            src.replace(dst)
        except OSError as exc:  # noqa: BLE001
            print(f"[post] 旧稿备份失败（继续覆盖）：{src} -> {exc}")
            continue
        saved.append(dst)
    if saved:
        print("[post] 旧稿已留档：" + "，".join(p.name for p in saved))
    return saved


def write_outputs(
    out_dir: Path,
    segments: list[Segment],
    report: dict[str, Any],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    _backup_previous_outputs(out_dir)
    has_speaker = any(bool(seg.speaker) for seg in segments)
    if has_speaker:
        md_lines = [
            "| t0–t1 | 说话人 | 原文 | 译文 |",
            "|---|---|---|---|",
        ]
        for seg in segments:
            who = f"**[{seg.speaker}]**" if seg.speaker else ""
            md_lines.append(
                f"| {seg.t0:.1f}–{seg.t1:.1f} | {who} | {seg.src} | {seg.tgt} |"
            )
    else:
        md_lines = [
            "| t0–t1 | 原文 | 译文 |",
            "|---|---|---|",
        ]
        for seg in segments:
            md_lines.append(
                f"| {seg.t0:.1f}–{seg.t1:.1f} | {seg.src} | {seg.tgt} |"
            )
    (out_dir / "transcript.md").write_text(
        "\n".join(md_lines) + "\n", encoding="utf-8"
    )

    srt_parts: list[str] = []
    for i, seg in enumerate(segments, 1):
        prefix = f"[{seg.speaker}] " if seg.speaker else ""
        srt_parts.append(
            f"{i}\n{_fmt_ts(seg.t0)} --> {_fmt_ts(seg.t1)}\n{prefix}{seg.src}\n{seg.tgt}\n"
        )
    (out_dir / "transcript.srt").write_text(
        "\n".join(srt_parts) + ("\n" if srt_parts else ""), encoding="utf-8"
    )

    with (out_dir / "transcript.jsonl").open("w", encoding="utf-8") as f:
        for seg in segments:
            row = {
                "idx": seg.idx,
                "t0": round(seg.t0, 3),
                "t1": round(seg.t1, 3),
                "src": seg.src,
                "tgt": seg.tgt,
                "chunk_idx": seg.chunk_idx,
                "asr_ms": round(seg.asr_ms, 1),
                "mt_ms": round(seg.mt_ms, 1),
                "mt_path": seg.mt_path,
            }
            if seg.speaker:
                row["speaker"] = seg.speaker
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    (out_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def retranscribe_audio(
    audio: np.ndarray,
    *,
    asr: StreamingAsr | None = None,
    translator: Translator | None = None,
    force_src_lang: str | None = None,
    sr: int = config.SAMPLE_RATE,
) -> tuple[list[Segment], dict[str, Any]]:
    """核心：音频 → segments + 统计（不写盘）。"""
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    own_asr = asr is None
    own_mt = translator is None
    if asr is None:
        asr = StreamingAsr()
    if translator is None:
        translator = Translator()

    t_wall0 = time.perf_counter()
    chunks, dropped = split_chunks(audio, sr=sr)
    segments: list[Segment] = []
    asr_ms_sum = 0.0
    mt_ms_sum = 0.0
    empty_asr = 0
    idx = 0
    ts_tags: list[str] = []

    for ci, (a, b) in enumerate(chunks):
        piece = audio[a:b]
        t0 = a / float(sr)
        t1 = b / float(sr)
        try:
            res = asr.transcribe_offline_only(piece, lang=force_src_lang)
        except TypeError:
            res = asr.transcribe_offline_only(piece)
        asr_ms_sum += float(res.ms)
        text = (res.text or "").strip()
        # 近静音块上 SenseVoice 常幻觉出 "." / "。" / 单符号——当空丢弃
        content = re.sub(r"[^\w\u4e00-\u9fff]+", "", text, flags=re.UNICODE)
        if not text or len(content) < 2:
            empty_asr += 1
            continue
        sents = split_sentences(text)
        stamped, ts_tag = _alloc_timestamps_energy(sents, piece, t0, t1, sr)
        ts_tags.append(ts_tag)
        # 整块 asr_ms 均摊到句
        per_asr = float(res.ms) / max(1, len(stamped))
        for st0, st1, src in stamped:
            src_lang = force_src_lang or detect_lang(src)
            mt = translator.translate(src, src_lang)
            mt_ms_sum += float(mt.ms)
            segments.append(
                Segment(
                    idx=idx,
                    t0=st0,
                    t1=st1,
                    src=src,
                    tgt=mt.text or "",
                    chunk_idx=ci,
                    asr_ms=per_asr,
                    mt_ms=float(mt.ms),
                    mt_path="retranscribe",
                )
            )
            idx += 1

    if not ts_tags:
        timestamps_mode = "approximate"
    elif all(t == "energy_split" for t in ts_tags):
        timestamps_mode = "energy_split"
    elif all(t == "approximate" for t in ts_tags):
        timestamps_mode = "approximate"
    else:
        timestamps_mode = "energy_split+approximate"

    report = {
        "duration": round(audio.size / float(sr), 3),
        "chunks": len(chunks),
        "dropped_silence": dropped,
        "empty_asr_chunks": empty_asr,
        "segments": len(segments),
        "asr_ms": round(asr_ms_sum, 1),
        "mt_ms": round(mt_ms_sum, 1),
        "wall_ms": round((time.perf_counter() - t_wall0) * 1000, 1),
        "timestamps": timestamps_mode,
        "sample_rate": sr,
    }
    # 避免误导：本地创建的实例可丢弃引用
    del own_asr, own_mt
    return segments, report


def _load_stereo_wav(path: Path, target_sr: int = config.SAMPLE_RATE) -> tuple[np.ndarray, np.ndarray, int]:
    import soundfile as sf

    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    ch0 = data[:, 0].astype(np.float32)
    ch1 = data[:, 1].astype(np.float32) if data.shape[1] >= 2 else np.zeros_like(ch0)
    if sr != target_sr and ch0.size > 0:
        dur = ch0.size / float(sr)
        n = max(1, int(dur * target_sr))
        xo = np.linspace(0.0, 1.0, num=ch0.size, endpoint=False)
        xn = np.linspace(0.0, 1.0, num=n, endpoint=False)
        ch0 = np.interp(xn, xo, ch0).astype(np.float32)
        ch1 = np.interp(xn, xo, ch1).astype(np.float32)
        sr = target_sr
    return ch0, ch1, sr


def retranscribe_stereo_audio(
    ch0_me: np.ndarray,
    ch1_peer: np.ndarray,
    *,
    asr: StreamingAsr | None = None,
    translator: Translator | None = None,
    sr: int = config.SAMPLE_RATE,
    peer_offset_sec: float = 0.0,
) -> tuple[list[Segment], dict[str, Any]]:
    """零成本说话人分离：左声道/mic_raw=[我]（zh），右声道/peer_raw=[对方]（en），按时间合并。"""
    if asr is None:
        asr = StreamingAsr()
    if translator is None:
        translator = Translator()
    segs_me, rep_me = retranscribe_audio(
        ch0_me, asr=asr, translator=translator, force_src_lang="zh", sr=sr
    )
    segs_peer, rep_peer = retranscribe_audio(
        ch1_peer, asr=asr, translator=translator, force_src_lang="en", sr=sr
    )
    for s in segs_me:
        s.speaker = "我"
    for s in segs_peer:
        s.speaker = "对方"
        if peer_offset_sec:
            s.t0 = max(0.0, s.t0 + float(peer_offset_sec))
            s.t1 = max(s.t0, s.t1 + float(peer_offset_sec))
    merged = sorted([*segs_me, *segs_peer], key=lambda s: (s.t0, s.t1))
    for i, seg in enumerate(merged):
        seg.idx = i
    report = {
        "duration": max(rep_me["duration"], rep_peer["duration"]),
        "chunks": rep_me["chunks"] + rep_peer["chunks"],
        "dropped_silence": rep_me["dropped_silence"] + rep_peer["dropped_silence"],
        "empty_asr_chunks": rep_me["empty_asr_chunks"] + rep_peer["empty_asr_chunks"],
        "segments": len(merged),
        "segments_me": len(segs_me),
        "segments_peer": len(segs_peer),
        "asr_ms": round(rep_me["asr_ms"] + rep_peer["asr_ms"], 1),
        "mt_ms": round(rep_me["mt_ms"] + rep_peer["mt_ms"], 1),
        "wall_ms": round(rep_me["wall_ms"] + rep_peer["wall_ms"], 1),
        "timestamps": rep_me["timestamps"],
        "sample_rate": sr,
        "diarization": "stereo_channel",
    }
    return merged, report


def retranscribe_session(
    session_dir: str | Path,
    *,
    live_path: str | Path | None = None,
    force_src_lang: str | None = None,
    asr: StreamingAsr | None = None,
    translator: Translator | None = None,
    summarize: bool = False,
) -> RetranscribeResult:
    session = resolve_session_dir(session_dir)
    peer_wav = session / "peer_raw.wav"
    stereo_wav = session / "duplex_raw.wav"
    wav = session / "mic_raw.wav"
    meta_data: dict[str, Any] = {}
    meta_file = session / "meta.json"
    if meta_file.is_file():
        try:
            meta_data = json.loads(meta_file.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            meta_data = {}
    print(f"[post] session={session}")
    if peer_wav.is_file() and wav.is_file():
        ch0 = load_wav(str(wav), target_sr=config.SAMPLE_RATE)
        ch1 = load_wav(str(peer_wav), target_sr=config.SAMPLE_RATE)
        segments, report = retranscribe_stereo_audio(
            ch0,
            ch1,
            asr=asr,
            translator=translator,
            sr=config.SAMPLE_RATE,
            peer_offset_sec=float(meta_data.get("peer_offset_sec") or 0.0),
        )
        report["diarization"] = "dual_track_wav"
    elif stereo_wav.is_file():
        ch0, ch1, sr = _load_stereo_wav(stereo_wav, target_sr=config.SAMPLE_RATE)
        segments, report = retranscribe_stereo_audio(
            ch0, ch1, asr=asr, translator=translator, sr=sr
        )
    else:
        audio = load_wav(str(wav), target_sr=config.SAMPLE_RATE)
        segments, report = retranscribe_audio(
            audio,
            asr=asr,
            translator=translator,
            force_src_lang=force_src_lang,
        )
    # live_compare：仅同一 session 的 live.jsonl；非 vad/duplex 或空文件 → null
    # 绝不回退去读 data/harvest/
    report["live_compare"] = None
    meta_mode = str(meta_data.get("mode") or "")
    live_file = Path(live_path) if live_path else (session / "live.jsonl")
    if meta_mode in ("vad", "duplex") and live_file.is_file():
        live_rows: list[dict] = []
        for line in live_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                live_rows.append(json.loads(line))
        if live_rows:
            report["live_compare"] = compare_live(live_rows, segments)
    if summarize:
        from .context_memory import DialogueMemory
        from .glossary import GlossaryStore
        from .meeting_copilot import MeetingCopilot
        from .mt_llm import create_copilot_llm_translator

        gs = GlossaryStore(getattr(config, "GLOSSARY_PATH", None))
        copilot_llm = create_copilot_llm_translator()
        try:
            cp = MeetingCopilot(DialogueMemory(), gs, llm_client=copilot_llm)
            report["copilot_summary"] = cp.generate_post_meeting_summary(segments, session)
        finally:
            closer = getattr(copilot_llm, "close", None)
            if callable(closer):
                closer()
    write_outputs(session, segments, report)
    print(
        f"[post] segments={len(segments)} chunks={report['chunks']} "
        f"dropped_silence={report['dropped_silence']} "
        f"asr_ms={report['asr_ms']} mt_ms={report['mt_ms']} "
        f"wall_ms={report['wall_ms']}"
    )
    if "live_missed" in (report.get("live_compare") or {}):
        lc = report["live_compare"]
        print(
            f"[post] live_missed={lc.get('live_missed')} "
            f"live_wrong={lc.get('live_wrong')}"
        )
    print(f"[post] 写出 → {session / 'transcript.md'}")
    return RetranscribeResult(session_dir=session, segments=segments, report=report)
