"""ASR 观测与展示文本守卫：从 dual_track.py 抽离的纯函数集合。"""
from __future__ import annotations

import re

# 展示标点：模型偶发把 ASR 已有句末再叠一层（？？ / ，。 / .。 / ,，）
_DUP_SENT_END = re.compile(r"([。？！?!，,])\1+")
_COMMA_THEN_END = re.compile(r"[，,]+([。？！?!])")
_END_THEN_COMMA = re.compile(r"([。？！?!])[，,]+")
_ASCII_THEN_CJK_PUNCT = re.compile(r"\s*([.?!,])\s*[。？！，]+")
_CJK_THEN_ASCII_PUNCT = re.compile(r"[。？！，]+\s*([.?!,])")

# SenseVoice 常把极短回应听成日语假名；按 force_src_lang 映射后再走 MT。
# key = 去标点后的串（与 finalize 里 content 规范化一致）。
KANA_AFFIRM_TO_ZH: dict[str, str] = {
    "うん": "嗯",
    "うむ": "嗯",
    "ええ": "嗯",
    "いん": "嗯",
    "ん": "嗯",
    "はい": "对",
    "はっ": "对",
    # 单拍「な」在中文方向几乎总是短噪声/短回应误听
    "な": "嗯",
    "なっ": "嗯",
}
# 英文方向：只写已在 V2 失败里出现过的假名串；映射成英文短词后再 MT/TM。
KANA_AFFIRM_TO_EN: dict[str, str] = {
    "うん": "Yeah.",
    "あイ": "Yes.",  # ASR「あ、イ」去标点后
}


def dedupe_display_punct(punctuated: str) -> str:
    """只用于展示：去掉叠出的连续句末/逗号垃圾及中英混合双标点。不改送 MT 的串。"""
    s = punctuated or ""
    s = _ASCII_THEN_CJK_PUNCT.sub(r"\1", s)
    s = _CJK_THEN_ASCII_PUNCT.sub(r"\1", s)
    s = _DUP_SENT_END.sub(r"\1", s)
    s = _COMMA_THEN_END.sub(r"\1", s)
    s = _END_THEN_COMMA.sub(r"\1", s)
    return s


def norm_asr_obs_cmp(t: str) -> str:
    """观测比对用：去标点/空白后再比，避免句号把 offline 误标成 merge。"""
    return re.sub(r"[^\w\u4e00-\u9fff]+", "", t or "", flags=re.UNICODE).lower()


def classify_arbiter_pick(
    online: str | None,
    offline: str | None,
    merged: str | None,
) -> str | None:
    """online | offline | merge；比较前统一去标点（纯观测，不改仲裁）。"""
    on = (online or "").strip() or None
    off = (offline or "").strip() or None
    m = (merged or "").strip()
    if off is None and on is None:
        return None
    if off is None:
        return "online"
    if on is None:
        return "offline"
    mn = norm_asr_obs_cmp(m)
    if mn == norm_asr_obs_cmp(off):
        return "offline"
    if mn == norm_asr_obs_cmp(on):
        return "online"
    return "merge"


def display_drop_chars(full: str, display: str) -> int:
    """展示文本相对 ASR 原文少几个字（去标点后按字符数）。"""
    n_raw = norm_asr_obs_cmp(full)
    n_disp = norm_asr_obs_cmp(display)
    return len(n_raw) - len(n_disp)


def pick_display_src(
    full: str, puncted_display: str, min_drop: int = 4
) -> tuple[str, int]:
    """返回 (最终展示文本, 丢失字数)；丢失 >= min_drop 时回退 full。"""
    drop_n = display_drop_chars(full, puncted_display)
    if not (puncted_display or "").strip():
        return full, drop_n
    if drop_n >= min_drop:
        return full, drop_n
    return puncted_display, drop_n


def map_kana_affirm(content: str, force_src_lang: str | None) -> str | None:
    """将 SenseVoice 误听的日语假名短回应映射为目标语短回应；未命中返回 None。"""
    if not content:
        return None
    if force_src_lang == "en":
        return KANA_AFFIRM_TO_EN.get(content)
    return KANA_AFFIRM_TO_ZH.get(content)
