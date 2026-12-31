from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
CACHE_DIR = ROOT / "cache"
CACHE_MS = CACHE_DIR / "modelscope"
CACHE_HF = CACHE_DIR / "huggingface"

SAMPLE_RATE = 16000
CHANNELS = 1
DTYPE = "float32"

# asr: sherpa_paraformer_online（默认）| sherpa_sensevoice（回退）
ASR_BACKEND = "sherpa_paraformer_online"
SHERPA_SENSEVOICE_DIR = MODELS_DIR / "sherpa-sensevoice"
SHERPA_SENSEVOICE_MODEL = SHERPA_SENSEVOICE_DIR / "model.int8.onnx"
SHERPA_SENSEVOICE_TOKENS = SHERPA_SENSEVOICE_DIR / "tokens.txt"
SHERPA_PF_ONLINE_DIR = MODELS_DIR / "sherpa-paraformer-online"
SHERPA_PF_ONLINE_ENCODER = SHERPA_PF_ONLINE_DIR / "encoder.int8.onnx"
SHERPA_PF_ONLINE_DECODER = SHERPA_PF_ONLINE_DIR / "decoder.int8.onnx"
SHERPA_PF_ONLINE_TOKENS = SHERPA_PF_ONLINE_DIR / "tokens.txt"
# 英文专用流式识别（Zipformer-EN int8，约 75MB；仅在文件存在且开关开启时加载）
SHERPA_ZIPFORMER_EN_DIR = MODELS_DIR / "sherpa-zipformer-en-online"
SHERPA_ZIPFORMER_EN_ENCODER = SHERPA_ZIPFORMER_EN_DIR / "encoder.int8.onnx"
SHERPA_ZIPFORMER_EN_DECODER = SHERPA_ZIPFORMER_EN_DIR / "decoder.onnx"
SHERPA_ZIPFORMER_EN_JOINER = SHERPA_ZIPFORMER_EN_DIR / "joiner.int8.onnx"
SHERPA_ZIPFORMER_EN_TOKENS = SHERPA_ZIPFORMER_EN_DIR / "tokens.txt"
# 英文专用 2-Pass 定稿模型（NVIDIA Parakeet-TDT-0.6B-v2 int8，约 661MB；存在时英文轨自动优先使用）
SHERPA_PARAKEET_EN_DIR = MODELS_DIR / "sherpa-parakeet-tdt-en"
SHERPA_PARAKEET_EN_ENCODER = SHERPA_PARAKEET_EN_DIR / "encoder.int8.onnx"
SHERPA_PARAKEET_EN_DECODER = SHERPA_PARAKEET_EN_DIR / "decoder.int8.onnx"
SHERPA_PARAKEET_EN_JOINER = SHERPA_PARAKEET_EN_DIR / "joiner.int8.onnx"
SHERPA_PARAKEET_EN_TOKENS = SHERPA_PARAKEET_EN_DIR / "tokens.txt"
# 中文方言/口音可选 2-Pass 模型（FireRedASR2-CTC int8，776MB；默认 sensevoice 因 CPU 快 6.4x 且普通话更稳）
SHERPA_FIRERED2_DIR = MODELS_DIR / "sherpa-firered-asr2-ctc"
SHERPA_FIRERED2_MODEL = SHERPA_FIRERED2_DIR / "model.int8.onnx"
SHERPA_FIRERED2_TOKENS = SHERPA_FIRERED2_DIR / "tokens.txt"
ASR_ZH_2PASS_BACKEND = "sensevoice"  # sensevoice（默认，P50=368ms）| firered2（方言强口音可选）
ASR_EN_DEDICATED_ONLINE = True
ASR_EN_PARAKEET_2PASS = True
ASR_EXPLICIT_LANG_2PASS = True
# CT-Transformer zh-en 标点（OfflinePunctuation）。不能替代星期白名单，见 docs/PUNCT_ENDPOINT_PROBE.md
SHERPA_PUNCT_DIR = MODELS_DIR / "sherpa-punct-ct-zh-en"
SHERPA_PUNCT_MODEL = SHERPA_PUNCT_DIR / "model.int8.onnx"
ASR_PUNCT_ENABLED = True  # 模型存在才加载
ASR_PUNCT_THREADS = 1
# 句尾展示用标点（MT 仍吃裸 ASR，避免「现在是星期。」拧译）
ASR_PUNCT_DISPLAY = True
# 在线多人说话人分离（3D-Speaker CAM++ ONNX，28MB；仅用于对方 loopback 音轨区分 Peer-1/Peer-2）
SPEAKER_CAMPPLUS_MODEL = MODELS_DIR / "speaker" / "campplus_cn_en_common_200k.onnx"
PEER_SPEAKER_DIARIZATION = True
PEER_SPEAKER_SIM_THRESHOLD = 0.52
PEER_SPEAKER_MAX_SPEAKERS = 8
PEER_SPEAKER_THREADS = 1

# 麦侧 GTCRN 流式降噪（~16ms 帧延迟，0.5MB ONNX）；
# MIC_DENOISE_MODE: off | always | auto（auto=安静环境直通零失真，检测到风扇/键盘底噪自动启用 GTCRN）
GTCRN_MODEL = MODELS_DIR / "gtcrn_simple.onnx"
MIC_DENOISE = False
MIC_DENOISE_MODE = "off"
MIC_DENOISE_AUTO_ON_RMS = 0.006
MIC_DENOISE_AUTO_OFF_RMS = 0.0035
MIC_DENOISE_THREADS = 1
# 软件回声消除（NLMS）；开启后外放 TTS/对端声音无需强制静音丢字
MIC_AEC_ENABLED = False
MIC_AEC_FILTER_LEN = 512
MIC_AEC_MU = 0.35
# Online Paraformer 句尾右上下文（finalize 喂零 pad）。官方示例 ~1.0s；
# paced A/B：0.5 文本与 1.0 一致，pause asr_wait/mt_ready 更好；0.25 不稳 → 默认 0.5
# 见 docs/TAIL_PAD_AB.md
ONLINE_TAIL_PAD_SEC = 0.5
SILERO_VAD_ONNX = MODELS_DIR / "silero_vad.onnx"
TEN_VAD_ONNX = MODELS_DIR / "ten-vad.onnx"
# vad: silero | ten | energy（ten=TEN-VAD，需 models/ten-vad.onnx）
# 2026-11-05 弱信号 A/B（docs/vad_weak_signal_ab.json）：ten 救回 6/20 个 vad_never_open，
# false_open=0 且合成文本完好；silero 降阈值会伤害正常场景；仅调 VAD 增益会在噪声上误开。Silero 阈值保持不变。
VAD_BACKEND = "ten"
# TEN-VAD 语音概率阈值（官方示例常用 0.2–0.5）
VAD_TEN_THRESHOLD = 0.4

# mt: transformers | ct2
MT_BACKEND = "ct2"
# mt engine: ct2 | llm | hybrid（默认 ct2 保持离线零依赖与 V2 冻结读数不变）
MT_ENGINE = "ct2"
MT_CONTEXT_TURNS = 5
GLOSSARY_PATH = ROOT / "data" / "glossary.json"
MT_LLM_BASE_URL = "http://127.0.0.1:11434/v1"
MT_LLM_MODEL = "qwen2.5:1.5b"
MT_LLM_TIMEOUT_SEC = 2.5
# 本地进程内 GGUF 推理（auto: 优先环境变量 HTTP -> 其次本地 GGUF -> 回退 HTTP）
MT_LLM_BACKEND = "auto"
# 默认本地翻译精修模型：腾讯最新一代 Hy-MT3-1.8B（2026.11，102语种；不存在时自动回退 HY-MT1.5-1.8B）
MT_LOCAL_GGUF_PATH = (
    MODELS_DIR / "llm" / "Hy-MT3-1.8B-Q4_K_M.gguf"
    if (MODELS_DIR / "llm" / "Hy-MT3-1.8B-Q4_K_M.gguf").is_file()
    else MODELS_DIR / "llm" / "HY-MT1.5-1.8B-Q4_K_M.gguf"
)
# 专职 Copilot/会后纪要的本地通用小模型（HY-MT 不做 JSON 摘要）
COPILOT_LOCAL_GGUF_PATH = MODELS_DIR / "llm" / "Qwen3.5-0.8B-Q4_K_M.gguf"
MT_LOCAL_LLAMA_SERVER = MODELS_DIR / "llm" / "bin" / "llama-server.exe"
MT_LLM_THREADS = 6
MT_LLM_BATCH_THREADS = 6
MT_LLM_N_CTX = 2048
MT_LLM_LOCAL_TIMEOUT_SEC = 10.0
# 智能短句路由：简单短句（无术语/无指代）直走 CT2/TM (~0-50ms)
MT_SMART_ROUTE_SIMPLE = False
# hybrid 模式下是否异步后台精修（不阻塞音频采集线程）
MT_HYBRID_ASYNC_REFINE = True
OPUS_ZH_EN = MODELS_DIR / "opus-mt-zh-en"
OPUS_EN_ZH = MODELS_DIR / "opus-mt-en-zh"
# zh→en：通话域 LoRA CT2（data/mt_call_seed）；回退可改回 opus-mt-zh-en-ct2
OPUS_ZH_EN_CT2 = MODELS_DIR / "opus-mt-zh-en-lora-call-ct2"
OPUS_ZH_EN_CT2_BASE = MODELS_DIR / "opus-mt-zh-en-ct2"
OPUS_EN_ZH_CT2 = MODELS_DIR / "opus-mt-en-zh-ct2"

# 线程：4800H 上避免默认吃满抢核（8 物理 / 16 逻辑）
ASR_THREADS = 6
# 流式 Paraformer / 离线 SenseVoice 各自的 ORT 线程。
# 并行二遍时两路同时跑，若都用 ASR_THREADS=6 → 12 线程抢 8 物理核，会互相拖慢；
# 需分别压低。依据 scripts/bench_2pass_ab.py（2pass wall_med）与
# paced-2pass-par3-2（perceived median 458 vs 串行6 的 622）：online=3 offline=2。
ASR_THREADS_ONLINE = 3
ASR_THREADS_OFFLINE = 2
MT_THREADS = 4
TTS_THREADS = 2

# VAD：句尾静音多久算说完（秒）。paced A/B：0.45 优于 0.60；0.35 气口更险，不默认
VAD_SILENCE_SEC = 0.45
# 最短有效语音（秒），过滤误触发
MIN_SPEECH_SEC = 0.55
# Silero 语音概率阈值（越高越不敏；环境噪声易误触发时再抬）
VAD_SILERO_THRESHOLD = 0.85
# ASR 连续 unchanged 次数后强制收句（防 VAD 粘在噪声上）
VAD_FORCE_END_UNCHANGED = 6
# 文本已像说完（非挂起）时，更早强制收句（次数）；减轻「会议」说完还空转
# 已有字时更早强切（×partial 间隔）；3→2 减轻短句「粘住」
VAD_FORCE_END_UNCHANGED_COMPLETE = 2
# 「星期」未说完时 VAD 不落静音的强切上限（勿再 +3→9，实麦会空等 ~9s）
VAD_FORCE_END_UNCHANGED_WEEKDAY = 4
# 句尾 SenseVoice 二遍：流式出字快，离线抬识别（对标云端差距的本地刀）
ASR_FINAL_2PASS = True
# Paraformer oneshot 与 SenseVoice 二遍并行。
# 6+6 并行会抢核变慢；配合 ASR_THREADS_ONLINE/OFFLINE=3/2 后有净收益（见上注释）。
ASR_2PASS_PARALLEL = True
# 2pass 文本合并策略（不换模型）：
#   legacy            — 旧启发式（冲突时常留 online）
#   offline           — 有 offline 就用 offline
#   offline_conflict  — 一致/包含仍走 legacy；明显冲突时改信 offline
# 默认 offline：docs/asr_2pass_merge_ab.json — AMI WER 0.200→0.157，FLEURS 亦降
ASR_2PASS_MERGE_MODE = "offline"
# ASR 复读/投机相关（docs/ASR_LOOP_CUT_AB.md 去混淆 + ab_loop_vs_stale_6arm.json）
# 本次默认 = GUARD_MODE=legacy / KEEP_TAIL=False / REJECT_STALE=True / P90=False
# （stale_only：AMI 22/48；008 归 STALE；046 回 awkward=ASR 漏字，不靠 TAIL 二次转写）
ASR_LOOP_GUARD_MODE = "legacy"
ASR_LOOP_STREAK = 2
# 复读强切后把末 0.8s 塞进下一句：会边界重复；046「赚 ok」是漏字补偿。默认关。
ASR_LOOP_KEEP_TAIL = False
# 投机过期短稿拒绝：ami_008 主因（stale_only 臂干净归因）
ASR_SPEC_REJECT_STALE = True
# miss_grow 用 p90：与 STALE 捆在旧 b_only 里；stale_only 证明 008/039 不依赖它 → 默认关
ASR_SPEC_MISS_GROW_USE_P90 = False
# 静音达到该秒数时后台投机定稿（独立 stream，CUT 时优先取）
ASR_SPECULATE_ENABLED = True
ASR_SPECULATE_SILENCE_SEC = 0.25
# 长句按预计 2pass 墙钟提前开投机（短句仍夹到 ≤ SILENCE_SEC，不比现状更晚）
# 系数见 app/speculate_lead.py（bench_2pass_ab par 3+2 拟合）
# paced A/B（par3+2）：长句 max 978→604；短句中位不回退；pause_xingqi 文本一致 → 默认开
ASR_SPECULATE_ADAPTIVE_LEAD = True
ASR_SPECULATE_MIN_SILENCE_SEC = 0.08  # 自适应/paused 都不得早于此
ASR_SPECULATE_ADAPTIVE_MARGIN_SEC = 0.05  # VAD_SILENCE − pred − margin
ASR_SPECULATE_WAIT_SEC = 0.55  # 自投机启动起算；CUT 只等剩余预算
# 快照仍有效时，额外允许等投机结果算完（避免超时后整段重跑 = ASR 付两遍）
ASR_SPECULATE_LATE_WAIT_SEC = 0.80
# 提前量不足该秒数就不等投机（强切/极短静音时投机不划算）
ASR_SPECULATE_MIN_HEADSTART_SEC = 0.15
# 单句最多启动投机次数（含气口后 re-arm）；超限不再起，防口吃句烧 CPU
ASR_SPECULATE_MAX_STARTS = 3
# re-arm（restart）第二枪解码模式：
#   offline — 只跑 SenseVoice offline（~250ms），CUT 时与近乎免费的 online finalize 合并（默认）
#   full    — 整段 2pass（上轮行为；Paraformer oneshot 浪费，asr_wait 更差）
#   off     — cancel 后不再起第二枪（回退 miss→串行 finalize）
ASR_SPECULATE_REARM_MODE = "offline"
# 句尾有效字数低于此则跳过 MT（挡「就」类噪声碎句）
MIN_FINAL_ASR_CHARS = 2
# 例外：对话常用单字回应仍要译（「对/嗯/好」）；勿把任意单字噪声放行
MIN_FINAL_ASR_SHORT_OK = frozenset("对嗯好是行哦啊嗨喂嘿呀喔噢呐")
# 单句最长秒数，超时强制收句
VAD_MAX_UTT_SEC = 15.0
# 开说后若一直无 ASR 字，按噪声早弃（秒）——避免空句卡满 MAX_UTT
VAD_EMPTY_ABORT_SEC = 2.0
# 遗留：曾用加长静音做 hang 断句，已弃用；保持 0，勿再当手段
VAD_HANG_EXTRA_SILENCE_SEC = 0.0
# 候选端点后等待更新 partial 的上限（毫秒）；投机定稿后可压低
ENDPOINT_PARTIAL_SYNC_MS = 20
# 只读 early-cut 探针：记录 0.30–0.45 静音快照与 oracle，不改变收句（见 ENDPOINT_EARLY_CUT_AB.md）
ENDPOINT_EARLY_CUT_PROBE = False
# 星期白名单补全窗口（秒）：在静音候选 + sync 之后从 now 起算（与静音叠加，不是 0.85−0.8）
# 详见 docs/BASELINE_FINAL_ONLY.md
ENDPOINT_COMPLETION_WINDOW_SEC = 0.85
# A/B（synth dualsim）：1 与 2 得分相同 → 选 1，缩短真停在「星期」时的最坏等待
ENDPOINT_COMPLETION_MAX_ROUNDS = 1
# 语义完整性端点检测（默认关保持 V2 冻结口径；preset / --semantic-turn 开启）
ENDPOINT_SEMANTIC_ENABLED = False
ENDPOINT_FAST_SILENCE_SEC = 0.25
# Pipecat Smart Turn v3.2 语音原生语义判停（models/smart_turn.onnx 存在且语义端点开启时生效）
ENDPOINT_SMART_TURN_ONNX = True
ENDPOINT_SMART_TURN_THREADS = 1
ENDPOINT_SMART_TURN_COMPLETE_THR = 0.65
ENDPOINT_SMART_TURN_INCOMPLETE_THR = 0.25
# 视觉流式草稿译文（只更新字幕草稿，绝不触发 TTS / 不改 final 指标）
STREAM_DRAFT_MT_ENABLED = True
STREAM_MT_MIN_INTERVAL_SEC = 0.9
STREAM_MT_MIN_CHARS = 4
STREAM_MT_MIN_DELTA_CHARS = 2
# 同传流式稳定策略：LocalAgreement-N（N=2 连续两次解码最长公共前缀锁定防闪烁；0=关闭）
STREAM_MT_LOCAL_AGREEMENT_N = 2
# Arbiter hold 墙上超时（秒）：无新文本变化则强制 CUT。0=关。
# 防短/弱信号「VAD 已弹出但 engine 未 in_speech」后 hold 被 _begin_utt 清掉，或快进 wav 时 sync 窗饿死。
ENDPOINT_HOLD_TIMEOUT_SEC = 3.0

# 能量门限（自适应噪声地板之上；energy 后端用）
VAD_ENERGY_THRESHOLD = 0.015

# Silero/TEN 开说额外 RMS 门槛（抑制风扇/底噪误触发；说话通常 ≥0.03）
VAD_SPEECH_RMS_MIN = 0.035
# 弱信号 VAD 专用增益：仅当窗 peak < VAD_WEAK_GAIN_PEAK_MAX 时，把送入 VAD/RMS 门的
# 窗放大（ASR 仍吃原始块）。0=关。
# A/B（docs/VAD_WEAK_GAIN_AB.md）：gain=3 空检 16→8、噪声 false_open=0，但紧闸门
# AMI pipeline ok 41.7%→25%（正常句被切碎 −13），默认保持关闭。
VAD_WEAK_GAIN_MAX = 0.0
VAD_WEAK_GAIN_PEAK_MAX = 0.03
# 轻量前端：80Hz 高通 + SNR 门控 AGC2（默认关保持 V2 冻结口径；preset 开启救回极低音量语音）
VAD_AGC_ENABLED = False
# VAD 开说前置环形预卷缓冲（秒），防止吞掉首词起音
VAD_PREROLL_SEC = 0.30
# TEN-VAD 内部开说确认窗口（秒）；最终收句仍由 MIN_SPEECH_SEC=0.55 过滤短噪声点击
VAD_TEN_MIN_SPEECH_SEC = 0.20
# DualTrackEngine 开说前置环形缓冲（秒）：开口瞬间把前 0.6s 塞进 self.buf，彻底解决吞前两个字
ENGINE_PREROLL_SEC = 0.60

# 播放 TTS 后继续静音麦（秒），盖住扬声器尾音/房间混响，减轻回授。
# 仅当 TTS_MUTE_MIC=True 时生效。
PLAYBACK_MUTE_PAD_SEC = 0.50
# 播 TTS 时是否静音并清空麦克风队列。
# False（默认）：戴耳机连续对话不丢下一句；True：扬声器外放防回授（会丢掉播报期间的语音）。
TTS_MUTE_MIC = False
# finalize 是否在采集线程 wait TTS 播完（True=旧行为，utt_wall 含播放）。
# False：播报在 TTS 线程，采集可继续；尾音 pad 改由 tts_queue 在 unmute 前 sleep。
# A/B（tail_duosimo+真实 TTS）：utt_wall median 2836→713；feed 返回 2516→345；perceived 不变。
FINALIZE_WAIT_TTS = False
# WASAPI 环回（对端播放声）：空=默认扬声器的 loopback；可填设备名子串
LOOPBACK_DEVICE_NAME = ""
# duplex 时我方 TTS 是否静音环回采集（强烈建议 True，否则自听翻译）
LOOPBACK_MUTE_ON_TTS = True
# TTS 输出设备名子串（空=系统默认）。与 LOOPBACK 分设备可免自听，如 VB-CABLE
TTS_OUTPUT_DEVICE_NAME = ""
# 播报波形末尾补静音（秒），避免 Windows 上 sd.play 提前关流切掉尾音节（Tuesday 的 -day）
TTS_PLAY_TAIL_PAD_SEC = 0.18
# 子句流水线：Piper 整句只吐 1 块，按标点切句——先播句1、同时合成句2+（见 bench_tts_stream_ab.py）
TTS_STREAM_PLAY = True
# 遗留：假流式 preroll（对当前 Piper 无效，保留开关兼容）
TTS_STREAM_PREROLL_SEC = 0.08
# 持久 OutputStream：跨句复用设备流（默认开；见 docs/TTS_PERSISTENT_OUTPUT_AB.md）
TTS_PERSISTENT_OUTPUT = True
# 单实例锁（cache/run.lock）；多开会串音/双译
SINGLE_INSTANCE_LOCK = True

# 双轨 partial 间隔：固定 0.75（自适应实测 wall↑，已关）
PARTIAL_INTERVAL_SEC = 0.75
PARTIAL_ADAPTIVE = False  # legacy；保持 False
PARTIAL_INTERVAL_START_SEC = 0.55
PARTIAL_INTERVAL_STABLE_SEC = 0.75
PARTIAL_ADAPT_AFTER_SEC = 0.90

# SenseVoice 回退路径：重叠窗增量（Online Paraformer 不用）
ASR_INCREMENTAL = True
ASR_OVERLAP_SEC = 0.50
# 稳定前缀需连续一致次数
STABLE_AGREE = 2
# 至少稳定多少字才进入待译缓冲
MIN_COMMIT_CHARS = 2
# 待译中文累计到多少字（或遇句号）才真正调用 MT（legacy；精简版句尾整句不用）
MIN_MT_CHARS = 6
# MT 门控 legacy（精简版中途关闭，仅句尾 force）
MT_POLICY = "reina"
MT_INFO_MIN = 8.0
MT_PENDING_HARD_CHARS = 22
MT_PENDING_MAX_WAIT_SEC = 2.0
# 中途预译：精简版默认关（短句一律等句尾整句）
MID_MT_ENABLED = False
# 精确翻译记忆：高频通话句命中则跳过 CT2（≈0ms）
MT_TM_ENABLED = True
MT_TM_PATH = ROOT / "data" / "mt_tm.jsonl"
# CT2 解码：beam 保持 1（ledger 参考上 beam3 无法满足 ≤120ms P95）。
# 已开 anti-rep：docs/mt_decode_ab_summary.json + g_nr3_pen11
#（rep 2.6%→0.9%，p50 改善；beam 仍为 1）。
MT_DECODE_BEAM = 1
MT_NO_REPEAT_NGRAM = 3
MT_REPETITION_PENALTY = 1.1
# 若 >0 且源文字数 ≥ 此值，改用 MT_DECODE_BEAM_LONG / ngram / penalty。
# 0 = 始终用上面三个旋钮（不按长度分流）。
# 对话长句开 beam=3（短句仍 greedy，控延迟）
MT_BEAM_MIN_SRC_CHARS = 20
MT_DECODE_BEAM_LONG = 3
MT_NO_REPEAT_NGRAM_LONG = 3
MT_REPETITION_PENALTY_LONG = 1.1
# 将不足 1 秒的碎片并入下一句（0=关）。已在 dual_track 接线；
# 连续音频碎片 A/B 完成前保持关（ledger 片段已预切）。
VAD_MIN_UTT_SEC = 0.0

# 译文累计到多少字才中途播报（legacy）
MIN_SPEAK_CHARS = 12


# 异步 TTS 队列
TTS_ASYNC = True

# 离线 Piper 音色（models/piper）
PIPER_DIR = MODELS_DIR / "piper"
PIPER_VOICE_ZH = PIPER_DIR / "zh_CN-huayan-medium.onnx"
PIPER_VOICE_EN = PIPER_DIR / "en_US-lessac-medium.onnx"

DEVICE = "cpu"
PROGRESSIVE_BOOT = True


def setup_env() -> None:
    os.environ.setdefault("MODELSCOPE_CACHE", str(CACHE_MS))
    os.environ.setdefault("HF_HOME", str(CACHE_HF))
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(CACHE_HF / "hub"))
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("MODELSCOPE_DOMAIN", "www.modelscope.cn")
