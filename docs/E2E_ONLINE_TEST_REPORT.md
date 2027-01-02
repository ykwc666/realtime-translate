# BabelLive 真实在线语音端到端实测报告（历史阶段归档基线）

> **归档说明**：本文记录 2026-12-30 阶段（当时默认精修模型为 `HY-MT1.5-1.8B`、尚未引入 `Parakeet-TDT-0.6B` / `Hy-MT3-1.8B` / 主动式 Agent / INT8 ONNX Hybrid RAG）的 21 条公开真实语音端到端基线排错全过程。最新全栈架构与评测数据请参见 [`BENCHMARK_SCOREBOARD.md`](BENCHMARK_SCOREBOARD.md) 与 [`OPTIMIZATION_LEARNING_NOTES.md`](OPTIMIZATION_LEARNING_NOTES.md)。

测试日期：2026-12-30  
测试硬件：AMD Ryzen 7 4800H（8C/16T，AVX2，无独显，100% 纯本地 CPU）  
测试预设：[`presets/local_hymt_hybrid.yaml`](../presets/local_hymt_hybrid.yaml)  
验证脚本：[`scripts/e2e_online_verify.py`](../scripts/e2e_online_verify.py)

---

## 1. 测试集来源（4 套公开在线真实语音，共 21 条）

全部片段通过 HuggingFace `datasets-server` 实时下载并统一转为 `16kHz mono PCM_16 WAV`（缓存于 gitignore 的 `cache/e2e_online_samples/`，不参与仓库历史提交）：

| 数据集 | 语种 | 条数 | 场景特点 |
|---|---|---:|---|
| `PolyAI/minds14` (`zh-CN`) | 中文 | 6 | 真实银行客服口语（含停顿、口误、18s 长句 + 人工英文参考译文） |
| `PolyAI/minds14` (`en-US`) | 英文 | 6 | 真实英语口语（含 24.2s 多句独白） |
| `edinburghcstr/ami` (`ihm/test`) | 英文 | 5 | 真实多人英语会议录音（口语倒装、语速快、低电平） |
| `openslr/librispeech_asr` (`other/test`) | 英文 | 4 | 较难的带口音/背景噪声英语朗读 |

完整走通的真实链路：
`DualTrackEngine`（双轨共享 `Paraformer Online + SenseVoice 2pass`）→ `Opus-MT CT2` 极速初稿 → `EventBus` + 异步 `HY-MT1.5-1.8B` 流式原地精修 → `SubtitleWriter` + `ThreadingHTTPServer` `/events` SSE & `/api/history` → `Qwen3.5-0.8B` 双角色 Copilot（summary + 3 replies）→ 双轨 `SessionRecorder`（`mic_raw.wav` + `peer_raw.wav`）→ `retranscribe_session(summarize=True)`（生成 `transcript.md` / `transcript.srt` / `summary.md` / `glossary_suggestions.json`）。

---

## 2. 本轮实测抓出并修复的 7 个真实 Bug

### 上线 E2E 前（代码审计修复）
1. **异步精修抢跑丢帧**（`app/dual_track.py`）：原本在 `add_punctuation()` 和 `final_channel()` 之前就启动后台 `mt-refine` 线程，`FinalRefineEvent` 可能早于 `utt_id` 入库被静默丢弃。现统一推迟到 `final_channel()` 与 `FinalEvent` 之后启动。
2. **多子句异步精修互相覆盖**（`app/dual_track.py`）：同一 `utt_id` 拆分出的多个子句原本各自起线程互相覆写 `tgt`。现改为单线程按序精修并用 `parts` 拼接完整句译文。
3. **异步 `hybrid` 绕过智能短句路由**（`app/translate.py`、`app/dual_track.py`）：增加 `Translator.should_refine_with_llm()`，短口语直接走 CT2 并记入 `DialogueMemory`。

### 第一轮在线真实语音实测当场抓出
4. **英译中流式 SSE 乱码 + 10s 超时雪崩（P0）**（`app/mt_llm.py`）：`llama-server.exe` 返回 `Content-Type: text/event-stream` 不带 `charset=utf-8`，`requests.iter_lines(decode_unicode=True)` 默认按 `ISO-8859-1` 解码，导致所有英→中流式输出变成乱码；乱码写入 `DialogueMemory` 后膨胀为上千 byte-fallback token，引发后续请求连续 10s 超时（首轮会后重译耗时 `143.5s`）。现强制按原始字节 `raw_bytes.decode("utf-8", errors="replace")` 解码，并增加上下文长度裁剪（最近 5 轮、单条 ≤140 字符、总计 ≤650 字符）与 `LocalLlamaTranslator._req_lock` 请求串行锁。
5. **英文轨被中文语气词误触发语义快切（P1）**（`app/semantic_endpoint.py`、`app/dual_track.py`）：`minds14_en_off120`（“I have to pay a bill”）在英文轨上被在线 Paraformer 误听成“嗯”，触发 `zh_complete_short` 在 `sil=0.30s` 提前切句截断为“I have to”。现将 `force_src_lang` 传入 `SemanticTurnDetector.assess()`，英文轨忽略纯非拉丁噪声词。
6. **英文双标点（`.。` / `,，`）（P2）**（`app/dual_track.py`、`app/asr_obs.py`）：SenseVoice 已输出英文标点时，`OfflinePunctuation` 又叠了中文标点。现对已含英文标点的英文终句跳过 `ct-punc`，并在 `dedupe_display_punct` 清理混合双标点。
7. **会后总结超时阈值过紧（P2）**（`app/meeting_copilot.py`）：纯 CPU 下 `Qwen3.5-0.8B` 总结整场会议纪要需要 >10s，现将 `generate_post_meeting_summary` 超时放宽至 `35.0s`、`summarize_recent` 放宽至 `30.0s`。

---

## 3. 修复前后关键指标对比（含第 3/最终轮 Tier 0+1 SOTA 加固）

| 指标 | 首轮 E2E（未修实战Bug） | 第 2 轮（修 7 个实战Bug） | 最终轮（Tier 0+1 SOTA 加固） |
|---|---:|---:|---:|
| 端到端总耗时 | `6m36s` | `3m10s` | **`2m43s`** |
| 全栈冷启动（含 HY-MT sidecar） | `6.8s` | `6.9s` | **`7.2s`**（R4 `6.4s`） |
| 音频线程 CT2 初稿延迟 P50 / P90 | `98.7ms` / `194.5ms` | `93.1ms` / `186.9ms` | **`88.4ms` / `155.1ms`** |
| 异步 `HY-MT1.5` 精修延迟 P50 / P90 | `2193.5ms` / `10732.2ms`（超时） | `2122.7ms` / `4336.6ms` | **`1668.4ms` / `2763.3ms`** |
| 命中语音片段数（共 21 条） | `19 / 21`（多条乱码/截断） | `20 / 21` | `18 / 21`（含 `off60` 纠偏回 `joint account`、`off240` 全长 15s） |
| 英→中乱码条数 (`mojibake_count`) | 多条（全部流式 EN→ZH） | `0` | **`0`** |
| 残留僵尸草稿 (`zombie_drafts`) | `0` | `0` | **`0`** |
| 终态仍停留在 provisional 的条数 | `1` | `0` | **`0`** |
| 多轮幻觉塌缩 (`!!!!`) | `0` | `0` | **`0`** |
| SSE 实时推送事件 / 错误 / 退出耗时 | `448` / `None` / `3.3ms` | `558` / `None` / `2.8ms` | **`487` / `None` / `2.6ms`** |
| Live Copilot 总结 (`Qwen3.5-0.8B`) | `used_llm=False`（23.0s 超时） | `used_llm=True`（13.8s） | **`used_llm=True`（10.6s）** |
| Live Copilot 3 条回复 (`Qwen3.5-0.8B`) | `used_llm=True`（6.9s） | `used_llm=True`（4.9s） | **`used_llm=True`（5.9s）** |
| 会后双轨重译 `wall_ms` / `live_missed` / `live_wrong` | `143.5s`（12 次超时） | `60.0s` / `0` / `0` | **`61.1s` / `0` / `0`** |
| 会后 `summary.md` LLM 生成 | `used_llm=False`（10s 超时） | `used_llm=True` | **`used_llm=True`** |
| 退出后残留 `llama-server.exe` | `0` | `0` | **`0`** |

> **关键 A/B 回退复盘**（详细原理见 [`OPTIMIZATION_LEARNING_NOTES.md`](OPTIMIZATION_LEARNING_NOTES.md)）：
> - 在 Ryzen 7 4800H（AVX2）上，第 3 轮实验性开启 `-fa on -ctk q8_0 -ctv q8_0 --cache-reuse 32 --spec-type ngram-cache` 触发了 `HY-MT1.5` 长对话幻觉且隔离实验证明单句慢 `100–400ms`；最终保留实测最快且零幻觉的 **`-np 1 -t 4 -tb 6 -c 2048 --cache-reuse 256` + `f16 KV`**。
> - 激进前端 `AGC2`（`target_rms=0.08, max_gain=16`）会放大词间底噪破坏 `TEN-VAD` 静音对比度（`minds14_en_off180` 漏检）；最终在 preset 中关闭 `VAD_AGC_ENABLED`，改为标定 **`VAD_TEN_THRESHOLD: 0.25` + `VAD_SPEECH_RMS_MIN: 0.012`**（白噪声 `rms=0.005` 零误触发）。

---

## 4. 代表性真实语音效果对比（GT → ASR → Opus-MT 初稿 → HY-MT1.5 精修）

| 样本 | 原文 GT | ASR 终稿 | Opus-MT 初稿（~93ms） | HY-MT1.5-1.8B 精修 |
|---|---|---|---|---|
| `minds14_zh_off0` (7.8s) | 你好我想要了解一下我的银行账户余额有多少谢谢 | 你好，我想要了解一下我的银行账户余额有多少呃，谢谢。 | Hello. I'd like to know how much of my bank account balance is, uh, thank you. | Hello, I would like to know what the balance in my bank account is. Thank you. |
| `minds14_zh_off120` (4.9s) | 我最多可以取多少钱 | 我最多可以取多少钱？ | How much can I get at most? | How much money can I withdraw at most? |
| `minds14_zh_off180` (18.4s) | 我在国外上用我的卡在在美国时我可以付钱吗还是他我要休假期的星期一想问我是否必须做任何事情 | 我在国外用我的卡嗯，我在在美国时，我可以付钱吗？是的，我要休假几个星期，想问我是否必须做任何事情？ | I used my card abroad. Yeah, I'm taking a few weeks off to ask if I have to do anything. *(漏译问句)* | I use my card abroad. Well, can I pay in the United States? Yes, I’m going on vacation for a few weeks. I want to know if I need to do anything in particular. |
| `minds14_en_off2` (24.2s) | hi I'd like to set up a joint account with my partner I'm not seeing the option to do it on the app… | Hi I'd like to set up a joint account with my partner, I'm not seeing the option to do it on the app so I called in to get some help, can I just do it over the phone with you… | 嗨 我想和我的搭档 建立一个联合账户… 我能通过电话跟你做吗 *(截断后半句)* | 您好，我想和我的伴侣一起开设一个联名账户。但在应用程序中看不到相关的选项，所以我打电话寻求帮助。请问，我应该直接在电话里完成这个操作，并告诉您相关信息，还是应该通过应用程序来操作呢？我遗漏了什么吗？… |
| `minds14_en_off120` (4.5s) | I have to pay a bill | I have to pay a bill。 | 我得付帐单 | 我需要支付一笔账单。 |
| `ami_meeting_r28` (5.1s) | YOU OPEN THE WINDOW YOU READ THROUGH IT YOU MIGHT CLICK ON YOU KNOW CLOSE IT AGAIN STRAIGHT AWAY | Read through it, you might click on, you know, close it again straight away | 通过它读取,你可能会点击,你知道的, 立即再次关闭它 | 请仔细阅读一下。你可能会点击它，然后立刻关闭它。 |
| `ami_meeting_r36` (5.1s) | WE DON'T WE'RE NOT ACTUALLY SURE WHAT THE USER WANTS WITH IT BUT IT'S INTERESTING SO WHY NOT GIVE IT TO HIM | We don't. We're not actually sure what the user wants with it, but is interesting. So why not give it to him | 我们不知道,我们不知道用户到底想用它做什么, 但很有趣。 何不把它给他呢? | 我们并不确定用户真正想要的是什么，不过这确实挺有意思的。那么，为什么不直接把它给他呢？ |
| `librispeech_other_r2` (5.0s) | AND AND YOU HAVE NOT FOUND OUT ANYTHING CAME IN QUICK FRIGHTENED TONES | And you have not found out anything came in quick, frightened tones | 你还没发现什么 突然,惊慌的声调 | 你并没有发现任何以急促、惊恐的语气传达的信息。 |
| `librispeech_other_r4` (3.6s) | THAT MY FATHER SIR RISDON GRAEME HAS SMUGGLED GOODS HERE | That my father, Sir Risdon Graham, has smuggled goods here | 我父亲 里登·格雷厄姆爵士 走私货物到这里 | 我的父亲，里斯登·格雷厄姆爵士，曾经走私物品进入这里。 |
| `librispeech_other_r5` (3.4s) | HE COULD NOT HELP IT HE HATES THE SMUGGLERS YOU SHALL NOT TELL | He could not help it. He hate the smugglers. You shall not tell | 他忍无可忍 他讨厌走私犯 你不应该告诉 | 他无法控制自己。 他讨厌那些走私者。 你不得告诉任何人。 |

---

## 5. Copilot 与会后产物摘录

- **会中 Live Copilot 摘要（`Qwen3.5-0.8B`, `13.8s`, `used_llm=True`）**：准确概括了跨 21 条混杂样本的“银行账户余额、联名账户开设、取款限额、跨境支付、投诉及走私故事”全部主题。
- **会中 Live Copilot 3 条回复（`Qwen3.5-0.8B`, `4.9s`, `used_llm=True`）**：针对最后一条对方的 LibriSpeech 句给出了 `concise` / `polite` / `technical` 三种风格英文回复。
- **会后双轨产物**：`transcript.md`、`transcript.srt`、`summary.md`（`used_llm=True`，按 `[我]`/`[对方]` 区分说话人）、`glossary_suggestions.json`（自动提取 `United`、`States`、`Risden`、`Graham` 4 条候选专词）。

---

## 6. 诚实记录仍存在的局限性

1. **极低音量音频在实时 VAD 轨会漏检/截短**：
   - `minds14_zh_off240`（`rms=0.0016`, `peak=0.0201`）实时轨只抓到了后半句“程序却无法正常运行。”，而离线 `retranscribe_session` 完整识别了整段。
   - `ami_meeting_r27`（`rms=0.0035`, `peak=0.0278`）低于实时 VAD 门槛，`utts=0`。
   - `minds14_en_off240`（`rms=0.0067`）只抓到了“My address.”。
   - 后续如接远场会议麦，可开启前端轻量 AGC 或适当下调 VAD 能量门槛。
2. **英语无标点终句偶有尾标点混用**：例如 `I have to pay a bill。`（SenseVoice 未输出句号时，`ct-punc` 补了中文句号）。仅影响展示，不影响 MT。
3. **小模型纯 CPU 并发权衡**：在 8 核 Ryzen 7 4800H 上，单句 `HY-MT1.5` 精修 P50 约 `2.1s`、会中 `Qwen3.5-0.8B` 摘要约 `13.8s`，且两者若同时抢占 CPU 线程会明显变慢；目前通过异步精修（音频线程仍保持 `93.1ms` 初稿）和懒加载隔离已经做到不阻塞实时字幕。
4. **术语飞轮多词短语合并**：`glossary_suggestions.json` 当前正则抽取把 `United States` 拆成了 `United`、`States`，未来可改为连续专词合并。
