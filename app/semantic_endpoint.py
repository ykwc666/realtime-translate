"""语义完整性端点检测器（中英句法/语用完整性快速评估）。

默认由 config.ENDPOINT_SEMANTIC_ENABLED 控制开关（False 保持 V2 冻结口径）。
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from . import config
from .mt_policy import is_weekday_incomplete

_TERM_PUNCT_RE = re.compile(r"[。？！?!.]$")

_ZH_COMPLETE_SHORT = frozenset(
    {
        "好的",
        "好",
        "可以",
        "没问题",
        "谢谢",
        "谢谢你",
        "感谢",
        "明白",
        "明白了",
        "知道了",
        "收到",
        "对",
        "是的",
        "没错",
        "行",
        "嗯",
        "你好",
        "再见",
        "拜拜",
        "可以吗",
        "对吧",
        "好不好",
        "行吗",
    }
)
_EN_COMPLETE_SHORT_RE = re.compile(
    r"^(?:sounds good|got it|thank you|thanks|okay|ok|yes|yeah|no|nope|sure|"
    r"all right|alright|great|perfect|fine|bye|goodbye|hello|hi|how are you|"
    r"does that make sense|make sense|any questions)$",
    re.I,
)

# 中文未完尾词 / 悬空连词 / 介词 / 填充词
_ZH_INCOMPLETE_TAIL_RE = re.compile(
    r"(?:因为|但是|可是|不过|如果|要是|虽然|尽管|所以|因此|而且|并且|或者|还是|"
    r"就是|然后|那么|那|关于|对于|至于|按照|根据|通过|为了|由于|其实|我觉得|"
    r"我认为|也就是说|比如说|例如|比如|这个方案|那个问题|这个|那个|"
    r"大概|大约|差不多|可能|应该|需要|准备|打算|希望|想|要|"
    r"星期|礼拜|周|下午|上午|晚上|今天|明天|昨天|"
    r"[的得地把被在往向给跟和与同或])$"
)

# 英文悬空从属/并列连词、介词、冠词、代词、助动词
_EN_INCOMPLETE_WORDS = frozenset(
    {
        "because",
        "although",
        "though",
        "if",
        "unless",
        "when",
        "while",
        "since",
        "that",
        "which",
        "who",
        "whom",
        "whose",
        "and",
        "but",
        "or",
        "so",
        "yet",
        "nor",
        "to",
        "for",
        "with",
        "about",
        "of",
        "in",
        "on",
        "at",
        "by",
        "from",
        "into",
        "onto",
        "the",
        "a",
        "an",
        "my",
        "your",
        "his",
        "her",
        "our",
        "their",
        "this",
        "these",
        "those",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "have",
        "has",
        "had",
        "will",
        "would",
        "shall",
        "should",
        "can",
        "could",
        "may",
        "might",
        "must",
    }
)
_EN_INCOMPLETE_TAIL_PHRASES = (
    "we should",
    "i think",
    "i feel like",
    "you know",
    "for example",
    "such as",
    "in order",
    "kind of",
    "sort of",
    "want to",
    "going to",
    "need to",
    "have to",
)
_ZH_FINAL_PARTICLE_RE = re.compile(r"[吗呢吧啊啦嘛呀哦噢]$|了$")


@dataclass(frozen=True)
class TurnAssessment:
    completeness: float  # 0.0 (clearly incomplete) .. 1.0 (clearly complete)
    state: str  # complete | incomplete | uncertain
    recommended_silence_sec: float
    reason: str


class SemanticTurnDetector:
    """中英语义端点评估器（支持未来 drop-in ONNX Smart-Turn 模型）。"""

    def __init__(
        self,
        *,
        fast_silence_sec: float | None = None,
        normal_silence_sec: float | None = None,
        hold_silence_sec: float | None = None,
        onnx_path: Path | None = None,
    ) -> None:
        self._fast = float(
            fast_silence_sec
            if fast_silence_sec is not None
            else getattr(config, "ENDPOINT_FAST_SILENCE_SEC", 0.25)
        )
        self._normal = float(
            normal_silence_sec
            if normal_silence_sec is not None
            else getattr(config, "VAD_SILENCE_SEC", 0.45)
        )
        self._hold = float(
            hold_silence_sec
            if hold_silence_sec is not None
            else max(0.95, float(getattr(config, "ENDPOINT_COMPLETION_WINDOW_SEC", 0.95)))
        )
        self._onnx_path = onnx_path or (config.MODELS_DIR / "smart_turn.onnx")
        self._onnx_session = None

    def has_onnx_model(self) -> bool:
        return self._onnx_path.is_file()

    def assess(
        self, text: str, *, force_src_lang: str | None = None
    ) -> TurnAssessment:
        t = (text or "").strip()
        if not t:
            return TurnAssessment(0.5, "uncertain", self._normal, "empty")

        # 1) 兼容「星期」白名单未完检测
        if is_weekday_incomplete(t):
            return TurnAssessment(0.1, "incomplete", self._hold, "weekday_incomplete")

        has_cjk = bool(re.search(r"[\u4e00-\u9fff]", t))
        core = re.sub(r"[，,；;：:、\s]+$", "", t).strip()
        no_punct = re.sub(r"[。？！?!.，,；;：:、]+$", "", core).strip()
        if not no_punct:
            return TurnAssessment(0.5, "uncertain", self._normal, "punct_only")

        if force_src_lang == "en" and not re.search(r"[A-Za-z]", no_punct):
            return TurnAssessment(0.5, "uncertain", self._normal, "en_non_latin_noise")

        if has_cjk:
            return self._assess_zh(core, no_punct)
        return self._assess_en(core, no_punct)

    def _assess_zh(self, core: str, no_punct: str) -> TurnAssessment:
        if no_punct in _ZH_COMPLETE_SHORT:
            return TurnAssessment(0.95, "complete", self._fast, "zh_complete_short")
        if _TERM_PUNCT_RE.search(core):
            return TurnAssessment(0.92, "complete", self._fast, "zh_term_punct")
        if _ZH_INCOMPLETE_TAIL_RE.search(no_punct):
            return TurnAssessment(0.2, "incomplete", self._hold, "zh_dangling_tail")
        if core.endswith(("，", ",", "；", ";", "、")):
            return TurnAssessment(0.25, "incomplete", self._hold, "zh_open_comma")
        if len(no_punct) >= 6 and _ZH_FINAL_PARTICLE_RE.search(no_punct):
            return TurnAssessment(0.85, "complete", self._fast, "zh_final_particle")
        return TurnAssessment(0.55, "uncertain", self._normal, "zh_neutral")

    def _assess_en(self, core: str, no_punct: str) -> TurnAssessment:
        low = no_punct.lower().strip()
        if _EN_COMPLETE_SHORT_RE.fullmatch(low):
            return TurnAssessment(0.95, "complete", self._fast, "en_complete_short")
        if _TERM_PUNCT_RE.search(core):
            return TurnAssessment(0.92, "complete", self._fast, "en_term_punct")
        for phrase in _EN_INCOMPLETE_TAIL_PHRASES:
            if low.endswith(phrase):
                return TurnAssessment(0.2, "incomplete", self._hold, f"en_tail_phrase:{phrase}")
        words = low.split()
        if words and words[-1].strip(".,!?;:'\"") in _EN_INCOMPLETE_WORDS:
            return TurnAssessment(
                0.2, "incomplete", self._hold, f"en_dangling_word:{words[-1]}"
            )
        if core.endswith((",", ";", ":")):
            return TurnAssessment(0.25, "incomplete", self._hold, "en_open_comma")
        # 不再用粗暴的 len(words) >= 5 判完整，防止英文句中换气被砍成残句
        return TurnAssessment(0.55, "uncertain", self._normal, "en_neutral")
