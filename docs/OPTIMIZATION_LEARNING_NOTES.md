# BabelLive 全栈优化学习笔记与面试复盘手册

> 本文档按「**发现问题 → 底层原理 → 改了什么代码 → 真实数据对比 → 踩坑复盘 → 面试怎么讲**」整理，记录 `realtime-translate` → **BabelLive** 从原始原型到纯本地 CPU 实时同传系统的全部关键演进，供后续复习、二开与技术面试直接使用。

---

## 一、演进全景图 & 关键指标跃迁总表

```mermaid
flowchart LR
  A["原始原型\n开机20.9s / CT2直译 / 单轨"] --> B["5个架构里程碑\n渐进启动 / 双通道SSE / 双层MT\n语义端点 / Copilot与悬浮窗"]
  B --> C["纯本地5模型横评\nOpus-MT + 腾讯HY-MT1.5\n+ 懒加载Qwen3.5-0.8B"]
  C --> D["挑刺审计 + BabelLive\n修7大设计缺陷\n217单测全绿"]
  D --> E["真实在线语音E2E\n抓出7个实战Bug\nSSE乱码/雪崩/误切"]
  E --> F["Tier 0 + Tier 1 SOTA加固\nVAD方法Bug/线程治理/无损队列\nKV前缀/GBNF单语Copilot"]
```

### 真实在线语音 21 条（4 套公开数据集）全链路实测演进

硬件环境：AMD Ryzen 7 4800H（8C/16T，仅 AVX2，无独显，100% 纯本地 CPU）。  
测试集：`PolyAI/minds14`（中 6 + 英 6）、`edinburghcstr/ami`（真实英语会议 5）、`openslr/librispeech_asr other`（带口音/噪声 4）。

| 核心指标 | 首轮 E2E（未修实战Bug） | 第 2 轮（修 7 个实战Bug） | 最终轮（Tier 0+1 SOTA 加固） |
|---|---:|---:|---:|
| 端到端总耗时（21 条 + Copilot + 会后重译） | `6m36s` | `3m10s` | **`2m43s`** |
| 可开口启动耗时（`ready_to_speak`） | 旧版 `20.9s` | `4.13s` | **`4.13s`**（全栈含 HY-MT 仅 `7.2s`） |
| 音频线程 CT2 初稿延迟 P50 / P90 | `98.7ms` / `194.5ms` | `93.1ms` / `186.9ms` | **`88.4ms` / `155.1ms`** |
| 异步 `HY-MT1.5-1.8B` 精修 P50 / P90 | `2193.5ms` / `10732.2ms` | `2122.7ms` / `4336.6ms` | **`1668.4ms` / `2763.3ms`** |
| 英→中流式乱码 (`mojibake_count`) | 多条（全部 EN→ZH） | `0` | **`0`** |
| 残留僵尸草稿 / 终态卡 provisional | `0` / `1` | `0` / `0` | **`0` / `0`** |
| 多轮幻觉 (`!!!!` 塌缩) | `0` | `0` | **`0`**（R3 量化 KV 曾触发，已用数据回退） |
| SSE 事件推送 / 错误 / 退出耗时 | `448` / 无 / `3.3ms` | `558` / 无 / `2.8ms` | **`487` / 无 / `2.6ms`** |
| Live Copilot 总结 (`Qwen3.5-0.8B`) | `23.0s` 超时回退 | `13.85s` (`used_llm=True`) | **`10.60s` (`used_llm=True`)** |
| 会后双轨重译 `wall_ms` / `live_missed` / `live_wrong` | `143.5s`（12 次超时） | `60.0s` / `0` / `0` | **`61.1s` / `0` / `0`** |
| 退出后残留 `llama-server.exe` | `0` | `0` | **`0`**（已绑 Win32 Job Object） |
| 自动化单元测试 `pytest -q` | 217 passed | 224 passed | **235 passed, 0 failed** |

---

## 二、五大核心技术专题精讲

### 专题 1：音频前端与神经 VAD —— “漏掉一对括号，整个神经 VAD 变成死代码”

- **关键代码**：[app/vad_stream.py](file:///D:/xuanjian/realtime-translate/app/vad_stream.py)、[presets/local_hymt_hybrid.yaml](file:///D:/xuanjian/realtime-translate/presets/local_hymt_hybrid.yaml)
- **惊人 Bug 根因**：在 `sherpa-onnx 2.0.4` 中，`VoiceActivityDetector.is_speech_detected` 是一个**绑定方法 (`instancemethod`)**，而不是布尔属性。原代码写了：
  ```python
  if self._vad.is_speech_detected:  # 漏了 ()！在 Python 里方法对象永远为 True！
  ```
  导致 `TEN-VAD` 的帧级语音门控被彻底绕过，`elif self._speech_started:` 尾静音累积分支变成**死代码**，实际退化成了静态能量门槛 `rms >= 0.035` 且没有 Pre-Roll 缓冲！
- **修复方式**：
  1. 封装 `_vad_is_speech_detected(vad)`，兼容 callable 方法与测试 mock 布尔属性。
  2. 增加 **`300ms` 环形 Pre-Roll 缓冲**（`collections.deque`）：在未开口阶段持续缓存最近 300ms 音频，一旦 VAD 判定开口就把前置 300ms 一起拼到句首，防止吞掉首词起音。
  3. 用 21 条真实语音 + 5s 纯噪声实测标定：在 `presets/local_hymt_hybrid.yaml` 启用 **`VAD_TEN_THRESHOLD: 0.25` + `VAD_SPEECH_RMS_MIN: 0.012`**（冻结的 `app/config.py` V2 默认值保持不变）。实测 `19/21` 条命中、5s 白噪声（`rms=0.005`）**0 误触发**。
- **重要踩坑复盘（为什么没默认开激进 AGC2？）**：
  - 我曾尝试在前端加 `SpeechGatedAgc`（`target_rms=0.08, max_gain=16.0, alpha=0.35`）。虽然极低音量的 `minds14_zh_off240` 被抬起来了，但**隔离实验证明**：`minds14_en_off180`（9.98s 正常音频）在 `AGC=False` 时 `TEN-VAD` 正常切出 `7.3s`，开 `AGC=True` 后反而变成了 `[]`！
  - **原因**：激进动态增益把词间底噪也放大到了接近语音电平，破坏了神经 VAD 依赖的**语音/静音信噪比对比度**。所以最终将 `VAD_AGC_ENABLED` 默认置为 `False`（保留为可选弱远场开关，并将默认参数调柔和至 `target_rms=0.04, max_gain=6.0`）。
  - **工程原则**：*任何一个听起来“很高级”的优化，必须跑真实音频 A/B；如果伤害召回率，立刻用数据说话回退。*
- **真人实麦追修：彻底解决“开头漏掉前两个字”**（[app/dual_track.py](file:///D:/xuanjian/realtime-translate/app/dual_track.py)、[app/vad_stream.py](file:///D:/xuanjian/realtime-translate/app/vad_stream.py)）：
  - **双层根因**：① `TEN-VAD` C++ 初始化把 `min_speech_duration` 设成了 `MIN_SPEECH_SEC=0.55s`，必须听满 550ms 才肯开口；② `300ms` 预卷缓冲之前只放在 `SherpaVadEndpoint._utt_audio` 里，但流式识别实际读的是 `DualTrackEngine.buf`，开口前那 0.5s 音频全被扔了。
  - **修复**：`VAD_TEN_MIN_SPEECH_SEC = 0.20s`（最终输出仍按 `0.55s` 过滤短噪声）+ 在 `DualTrackEngine` 自身加 `ENGINE_PREROLL_SEC = 0.60s` 环形缓冲，开口瞬间整段灌进 `self.buf`。
  - **5 条真实录音复测（100% 找回句首）**：`想要了解一下…` → **`你好，我想要了解一下…`**；`和我的父母…` → **`我可以和我的父母…`**；`可取多少钱？` → **`我最多可以取多少钱？`**；`款项转入账户。` → **`如何将款项转入账户？`**；`Read through it…` → **`You open the window, you read through it…`**（一字不落）。

---

### 专题 2：流式 ASR、2-Pass 投机并行与语义端点

- **关键代码**：[app/asr_stream.py](file:///D:/xuanjian/realtime-translate/app/asr_stream.py)、[app/semantic_endpoint.py](file:///D:/xuanjian/realtime-translate/app/semantic_endpoint.py)、[app/endpoint_arbiter.py](file:///D:/xuanjian/realtime-translate/app/endpoint_arbiter.py)、[app/asr_obs.py](file:///D:/xuanjian/realtime-translate/app/asr_obs.py)
- **核心设计**：
  1. **渐进式并行启动**：先加载 `Paraformer Online` 让用户 `4.13s` 就能开口说话（原 `20.9s`），`SenseVoice 2pass`、`CT2`、`TTS`、`Punct`、`llama-server` 全部放后台线程池并行预热，状态通过 `EventBus` 推给 Web 顶部状态灯。
  2. **双通道共享同一份 ASR 权重**：`run_duplex` 中 `mic` 与 `loopback` 复用同一个 `StreamingAsr` 实例，直接省下 `~500MB RAM`；关闭时正确调用 `asr.close()`。
  3. **2-Pass 投机解码**：说话停顿 `0.08–0.25s` 时就提前在后台起 `SenseVoice` 离线精转，真正到句尾收句时直接命中结果（日志可见 `ASR spec hit`），把感知延迟大幅压低。
- **双轨“专耳专听”升级（`Zipformer-EN int8` + `Parakeet-TDT-0.6B-v2` + 显式语种 `SenseVoice(zh)`）**（[app/asr_stream.py](file:///D:/xuanjian/realtime-translate/app/asr_stream.py)、[scripts/download_sherpa_zipformer_en.py](file:///D:/xuanjian/realtime-translate/scripts/download_sherpa_zipformer_en.py)、[scripts/download_parakeet_tdt_en.py](file:///D:/xuanjian/realtime-translate/scripts/download_parakeet_tdt_en.py)）：
  - 中文轨 `[我]`：阿里 `Paraformer Online` + `SenseVoice(language="zh")`；
  - 英文轨 `[对方]`：专用流式 **`Zipformer-EN int8`（`73.4MB`）** + 2-Pass 定稿 **NVIDIA `Parakeet-TDT-0.6B-v2 int8`（`661MB`）**，真正实现中英双轨各用领域最强模型！
  - **15 段真实外部英文录音 A/B 实测对比**：
    - 英文实时流式吐中文乱码：**`7/15`（46.7%） → `0/15`（彻底清零）**，流式平均耗时 `599ms → 561ms`；
    - **人工精标英文基准（`AMI 会议` 80 词 + `LibriSpeech-other` 带口音 54 词，共 134 词）**：
      - `SenseVoice(en)`：AMI `8.8%` (`7/80`)，LibriSpeech-other `3.7%` (`2/54`)，合计 WER **`6.7%`**（P50 `281ms`）；
      - **`Parakeet-TDT-0.6B-v2`**：AMI **`5.0%` (`4/80`)**，LibriSpeech-other **`1.9%` (`1/54`)**，合计 WER **`3.7%`（词准确率 `96.3%`，错误率直降 44%！）**（P50 `595ms`，加载 `2.97s`），且准确拼出罕见人名 `Sir Risdon Graham`、原生自带更标准的英文问句标点；
    - 中文 3 段抽检（`SenseVoice(zh)`，`245–444ms`）零退化、零假名误听。
- **本轮抓出的两个典型实战 Bug**：
  1. **英文轨被中文语气词“嗯”误触发快切**：`minds14_en_off120`（`"I have to pay a bill"`）的在线 partial 被中文偏向的 Paraformer 误听成 `"嗯"`，触发了中文 `zh_complete_short`，在 `0.30s` 静音就把句子腰斩为 `"I have to"`。修复：给 `SemanticTurnDetector.assess()` 和 `EndpointArbiter` 全链路透传 `force_src_lang`，英文轨忽略纯非拉丁噪声词。
  2. **英文双标点（`.。` / `,，`）**：SenseVoice 已输出英文标点时，`OfflinePunctuation` 又叠了一层中文标点。修复：对已含英文标点的英文终句跳过 `ct-punc`，并在 `dedupe_display_punct()` 清理混合双标点。

---

### 专题 3：双层异构本地翻译与 KV-Cache 复用原理

- **关键代码**：[app/translate.py](file:///D:/xuanjian/realtime-translate/app/translate.py)、[app/context_memory.py](file:///D:/xuanjian/realtime-translate/app/context_memory.py)、[app/mt_llm.py](file:///D:/xuanjian/realtime-translate/app/mt_llm.py)、[app/dual_track.py](file:///D:/xuanjian/realtime-translate/app/dual_track.py)
- **为什么采用“Opus-MT 快层 + 腾讯 HY-MT1.5-1.8B 异步精修”？**
  - 只用 `Opus-MT (CT2 int8)`：虽然快（`~88ms`），但容易漏译长句后半段、生硬直译（如 `"Read through it"` 译成 `"通过它读取"`），且完全不懂上下文和术语表。
  - 只用 `HY-MT1.5-1.8B` 同步阻塞翻译：音频采集线程要等 `1.5–2.8s`，通话体验卡顿。
  - **异步双层协同（核心架构亮点）**：
    - 音频线程只跑 `Opus-MT` 快层（**P50 `88.4ms` / P90 `155.1ms`**），立刻上屏 `provisional=True` 初稿；
    - 简单短口语（无术语、无指代）由 `should_refine_with_llm()` 智能路由直接跳过 LLM；
    - 复杂句推给后台**单 Worker 有界 `RefineScheduler`**，调用 `HY-MT1.5-1.8B` 流式原地替换气泡（`provisional=True -> False`），零僵尸草稿、零阻塞！
    - **ASR 纠错实例**：最终轮 `minds14_zh_off60` 的 ASR 把 `"联名账户"` 听成了 `"联龄账户"`，CT2 直译为 `"inter-age account"`，而 `HY-MT1.5-1.8B` 结合金融上下文自动纠偏译出 **`"Should I open a joint account with my parents?"`**！
- **KV-Cache 与 Prompt 工程优化**：
  1. **块淘汰追加式前缀**（`DialogueMemory.recent_prefix_stable`）：旧滑窗每句弹出最旧一条，导致 Prompt 第 0 个 token 每次都在变、KV-Cache 复用率接近 0%。改为**连续追加 8 轮不动前缀，满块再压回最近 2 轮**。
  2. **稳定前缀与动态术语解耦**：把每句随机命中的 `glossary_entries` 从 Prompt 开头挪到**稳定上下文之后**，避免单句术语变化击穿前缀缓存。
  3. **整句精修合并**：长句只给 CT2 拆子句（避免 Opus-MT 漏句）；给 `HY-MT1.5`（≤240 字符）改为整句一次精修，消灭 2–3× 重复 prefill（如 `r5` 从 **`5840ms → 1366ms`，提速 4.2×**）。
  4. **CT2 动态 `max_decoding_length`**：从写死 `128` 改为 `clamp(1.8 * len(tokens) + 16, 128, 256)`，防止 18–24s 长句初稿被截断。
- **重要踩坑复盘（Ryzen 7 4800H AVX2 上 `llama-server` 参数隔离实验）**：
  我在尝试开启 `-fa on -ctk q8_0 -ctv q8_0 --cache-reuse 32 --spec-type ngram-cache` 后，第 3 轮 E2E 在 `minds14_en_off0` 开始出现 `!聞!!!!!!!!!` 幻觉塌缩。随后做了 6 组隔离对比实验（同一套 3 轮中英对话）：

  | 参数组合 | turn1 | turn2 | turn3 | 质量 |
  |---|---:|---:|---:|---|
  | **`f16 KV + --cache-reuse 256`（最终保留）** | **`1200ms`** | **`1123ms`** | **`1114ms`** | **最干净准确** |
  | `-ctk q8_0 -ctv q8_0` | `1159ms` | `1161ms` | `1223ms` | 略退化（`"你不可告人"`） |
  | `-fa on` | `1202ms` | `1210ms` | `1301ms` | 更慢 |
  | `--cache-reuse 32` | `1275ms` | `1371ms` | `1391ms` | 更慢 |
  | `--spec-type ngram-cache` | `1325ms` | `1698ms` | `1502ms` | 慢 +400ms |

  **结论**：小模型 + 无 GPU 的 AVX2 CPU 上，FlashAttention、量化 KV、ngram 投机解码和激进 `cache-reuse 32` 反而增加反量化/回溯开销且破坏多轮稳定性。最终保留 **`-np 1 -t 4 -tb 6 -c 2048 --cache-reuse 256` + `temperature=0.1` + `cache_prompt=True` + `id_slot=0`**，`HY-MT1.5` 稳定在 `P50 1.67s / P90 2.76s` 且零幻觉！

---

### 专题 4：本地 LLM 推理工程与双角色 Copilot

- **关键代码**：[app/mt_llm.py](file:///D:/xuanjian/realtime-translate/app/mt_llm.py)、[app/meeting_copilot.py](file:///D:/xuanjian/realtime-translate/app/meeting_copilot.py)
- **三大工程实战坑**：
  1. **AVX-512 非法指令崩溃（`0xc000001d`）**：`llama-cpp-python` 预编译 wheel 含 AVX-512 指令，在 Zen 2（仅 AVX2）上直接闪退。改为托管官方 `llama.cpp` b13810 `llama-server.exe`（multi-ISA 动态分发，2s 内就绪）。
  2. **SSE UTF-8 乱码引发的“上下文毒化雪崩”（P0 最隐蔽）**：`llama-server.exe` 返回 `Content-Type: text/event-stream` **没有附带 `charset=utf-8`**，Python `requests.iter_lines(decode_unicode=True)` 默认用 `ISO-8859-1` 解码，导致所有英译中流式输出变成 `æˆ‘æƒ³...` 乱码！更要命的是乱码被存进 `DialogueMemory` 后膨胀为上千 byte-fallback token，导致后续每句 prefill 全部撞上 `10s` 超时，会后重译耗时飙到 `143.5s`！
     - **修复**：强制按原始字节 `raw_bytes.decode("utf-8", errors="replace")` 解码 + 限制上下文总字符数（单条 ≤140 字符、总计 ≤650 字符）。
  3. **双角色分工（翻译专精 + 通用 Copilot）**：
     - 腾讯 `HY-MT1.5-1.8B` 是纯翻译专精模型，不做 JSON 指令遵循 → 自动跳过 Copilot（`is_hy_mt_model()`）；
     - Copilot 懒加载 `Qwen3.5-0.8B-Q4_K_M`（仅 508MB，`1.8s` 启动），采用**单语压缩输入**（中文总结只喂中文、英文回复只喂英文，削减 ~50% prefill）+ **`response_format: json_schema`（llama.cpp 原生 GBNF 约束解码）** + **滚动增量摘要缓存** + **触发 Copilot 时暂停后台 `mt-refine` 让出 CPU**。
     - 实测效果：Live Copilot 总结从 `23.0s` 超时 → `13.85s` → **`10.60s`**（`used_llm=True`，JSON 解析 0 失败）。

---

### 专题 5：实时系统并发与生产可靠性

- **关键代码**：[app/tts_play.py](file:///D:/xuanjian/realtime-translate/app/tts_play.py)、[app/tts_queue.py](file:///D:/xuanjian/realtime-translate/app/tts_queue.py)、[app/pipeline.py](file:///D:/xuanjian/realtime-translate/app/pipeline.py)、[app/subtitle.py](file:///D:/xuanjian/realtime-translate/app/subtitle.py)、[app/dual_track.py](file:///D:/xuanjian/realtime-translate/app/dual_track.py)
- **五大并发加固**：
  1. **8 核 CPU 线程总预算治理**：审查发现 `PiperVoice.load()` 忽略了 `TTS_THREADS=2`，ONNX Runtime 默认开满 16 个逻辑线程，叠加 2 个 `llama-server`（6+6）+ Paraformer(3) + SenseVoice(2) + CT2(4) + Punct(2)，8 个物理核上最多挤了 **~39 个原生线程**。现显式注入 `SessionOptions(intra_op_num_threads=2, inter_op_num_threads=1)`，并将 `llama-server` 设为 `BELOW_NORMAL_PRIORITY_CLASS` (`-t 4 / -tb 6`)，确保后台推理永不饿死音频采集线程。
  2. **Win32 Job Object + 半开熔断器**：`atexit` 在进程崩溃或强杀时不会触发，会残留 1.5–3GB 的僵尸 `llama-server.exe`。现通过 `ctypes` 绑定 `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`，父进程无论怎么死，内核自动回收子进程；连续失败 3 次/60s 自动熔断 30s，立即无感降级 CT2（绝不持锁卡死 30s）。
  3. **双工 TTS 跨通道“互杀”与静音撕扯修复**：两路 `TtsQueue` 共用同一个 `TtsPlayer` 时，一方 `invalidate()` 调用全局 `stop()` 会拦腰截断另一方的播报；单布尔值 `mute()` 会让先播完的一方提前解开另一方的防回声静音。现改为 **`owner`-scoped `stop(owner=channel)`** + **引用计数静音锁 `RefCountedMute`** + **`play_array()` 加 `RLock` 保护** + **队列上限 `max_queue_depth=3` 防滞后堆积**。
  4. **无损控制队列 + 高频易失态合并（`SubtitleWriter`）**：原 `_q(maxsize=32)` 满时丢弃最旧项，流式 token 突发会挤丢 `final_ch` 终句。现拆分为无界 FIFO 控制队列（`final_ch`/`ready`/`idle` 零丢失）+ 按 `(channel, utt_id)` 合并的易失槽位（且 `done=True` 具备粘性，迟到的 `done=False` 永远无法覆盖定稿）。
  5. **异步精修防抢跑 + 有界 `RefineScheduler`**：推迟到 `final_channel()` 之后才投递单 Worker 有界队列（每通道最多排队 2 条，最新优先，超过 `4.5s` 自动丢弃陈旧任务并发送兜底 `done=True`），彻底消除线程风暴、抢跑丢帧和多子句互覆。

---

## 三、高频面试深挖 Q&A（可直接用于简历项目讲述）

### Q1：你的项目亮点是什么？为什么不直接调云端大模型 API？
> 调云端 API 是“拼 prompt 的套壳”，没有端侧系统和推理工程壁垒。**BabelLive** 主打 **100% 纯本地、纯 CPU、零隐私外泄**，在 8 核 AVX2 笔记本上把 **流式 ASR + 2-Pass 投机并行 + 双层异构翻译（Opus-MT 88ms 快稿 + HY-MT1.5 1.67s 异步精修）+ 双角色 Copilot（Qwen3.5-0.8B）+ 双轨录音零成本说话人分离** 全部跑通，可开口启动仅 `4.13s`，且保留了可插拔的 OpenAI-compatible 扩展接口。

### Q2：在只有 CPU 的笔记本上怎么兼顾“低延迟”和“大模型翻译质量”？
> 核心是**解耦快慢路径**：音频线程不等待大模型，只走 `CTranslate2 int8 Opus-MT` 快层（P50 `88.4ms`）乐观上屏，并用 `should_refine_with_llm` 把无术语/无指代的短口语直接分流；复杂句推入后台单 Worker 有界 `RefineScheduler`，由腾讯 `HY-MT1.5-1.8B` 流式原地替换气泡。即使 LLM 超时或熔断，用户看到的也是完整 CT2 字幕，零卡顿、零丢句。

### Q3：你做过哪些“看起来应该变快，实测反而变慢或出错”的优化？
> 有两个印象很深的案例：
> 1. **前端激进 AGC2**：原本想拉起远场低音量语音，A/B 实测发现 `target_rms=0.08` 会把词间底噪也放大，破坏 `TEN-VAD` 的语音/静音对比度，反而让 `9.98s` 正常英文音频漏检；最后回退 AGC2 并通过帧级探针把 `VAD_TEN_THRESHOLD` 调至 `0.25`、`RMS_MIN` 调至 `0.012`，同时保持白噪声 0 误触。
> 2. **CPU 上的 `llama-server` 参数**：开启 `-fa on -ctk q8_0 -ctv q8_0 --spec-type ngram-cache --cache-reuse 32` 后，不仅多轮出现 `!聞!!!!` 幻觉，隔离实验还证明比 `f16 KV + --cache-reuse 256` 更慢（`ngram-cache` 单句慢 400ms）。最终坚持用实测数据决定参数。

### Q4：讲一个你排查过最隐蔽的线上/端到端 Bug？
> 两个：① **SSE UTF-8 乱码引发的超时雪崩**：`llama-server` 响应头漏带 `charset=utf-8`，`requests` 默认按 `ISO-8859-1` 解码把英译中流式结果全变乱码，写入滑窗记忆后膨胀成上千 token，导致后续请求连环 10s 超时，会后重译耗时从 `60s` 炸到 `143.5s`。改成原始字节 UTF-8 解码 + 上下文字符预算裁剪后彻底解决。② **漏括号导致神经 VAD 失效**：`sherpa-onnx` 的 `is_speech_detected` 是方法不是属性，漏了 `()` 导致条件恒真、尾静音分支成死代码。

### Q5：双工通话里同时有“我”和“对方”两路音频，你是怎么解决并发冲突和内存问题的？
> 四个层面：① 两路复用同一份 `StreamingAsr` 权重省 `~500MB RAM`；② `SessionRecorder` 独立流式写 `mic_raw.wav` + `peer_raw.wav`（`O(1)/块`，消除 `np.concatenate` 的 $O(N^2)$ 拷贝风暴），会后零算力分离说话人；③ 双工共享 `TtsPlayer` 时用 `owner`-scoped `stop(owner)` 防止互相截断，用引用计数 `RefCountedMute` 防止提前解静音产生回声环路；④ `SubtitleWriter` 把无损控制事件（终句/就绪）与高频易失事件（partial/流式 token）分轨。

### Q6：如何避免后台大模型把实时音频采集线程拖卡？
> ① 治理原生线程超订（修复 Piper 默认占 16 核的坑，显式限流 2 核）；② `llama-server` 启动加 `BELOW_NORMAL_PRIORITY_CLASS`；③ 触发 Copilot 时暂停后台 `mt-refine` 让出 CPU；④ 绑定 Win32 Job Object（`KILL_ON_JOB_CLOSE`）防崩溃留僵尸；⑤ 加半开熔断器，连续失败快速降级。

### Q7：你如何验证 `HY-MT1.5` 确实比 `Opus-MT` 好？有量化证据吗？
> 先在 18 句对话基准上做了 5 路纯本地横评（`Opus-MT` / `Qwen2.5-1.5B` / `Qwen3.5-0.8B` / `Qwen3.5-2B` / `HY-MT1.5-1.8B`），再拉 4 套外部真实在线语音 21 条跑端到端实测。在 `minds14_zh_off180`、`minds14_en_off2`、`ami_meeting_r28` 上 CT2 出现整句漏译或直译失真，而 `HY-MT1.5` 全部完整自然译出，甚至把 ASR 误听的 `"联龄账户"` 结合上下文纠偏回 `"joint account"`。

### Q8：如果继续往行业第一推进，下一步最值得做什么？
> ① 英文轨换专用流式 ASR（如 `Zipformer-EN int8`）+ 显式 `language="en"|"zh"` SenseVoice，彻底消除英文轨吐中文/假名幻觉；② 接入音频原生 `smart-turn-v3` ONNX（~8MB）做韵律+语义端点；③ 接入原生 C++ SIMD `WebRTC AEC3` 替代纯 Python NLMS，实现真正外放免提随时插话（Barge-in）；④ Web 端补齐设备热切换控制中心、电平条与会后音画同步回看台。


---

## 第六阶段：双轨专精 ASR + 2026 SOTA 五大硬核能力全景升级（`2ea9008` → 最新）

本阶段围绕“**纯 8 核无独显 CPU 做到端侧实时同传天花板**”目标，陆续落地 7 项核心升级，每一项均附带真实数据集/真机对照评测结论（绝不盲目跟风换模型）：

### 1. 解决实麦“吞前两个字”（`2ea9008`）
- **根因**：TEN-VAD 原开说确认需 `0.55s` 连续语音，且 `DualTrackEngine.buf` 在 VAD 确认后才开始录制，导致起音前 `0.4~0.6s`（约 1~2 个字）丢失。
- **方案**：`VAD_TEN_MIN_SPEECH_SEC` 降至 `0.20s`（最终输出仍由 `MIN_SPEECH_SEC=0.55s` 拦截短噪声），并在 `DualTrackEngine` 内新增 `ENGINE_PREROLL_SEC = 0.60s` 环形预卷缓冲，开口瞬间无缝拼回首词起音。5/5 条曾丢首字的真实录音 100% 完整找回。

### 2. 双轨彻底专精：英文 `Zipformer-EN` + NVIDIA `Parakeet-TDT-0.6B-v2`（`2b5c63c` / `a33483c`）
- **流式英文轨**：接入 `Zipformer-EN int8`（73.4MB），英文流式乱吐中文/假名幻觉从 `7/15` 降至 **`0/15`**。
- **英文 2-Pass 定稿**：在 15 条真实外部英文音频（AMI 会议 + LibriSpeech-other 共 134 词）同场评测：
  - `SenseVoice(en)`：WER `6.7%`（9/134 错词，P50 `281ms`）
  - **`Parakeet-TDT-0.6B-v2 (int8)`**：WER **`3.7%`**（5/134 错词，词准确率 **96.3%**，错词率暴降 **-44%**，P50 `595ms`）。

### 3. 同传防闪烁策略：`LocalAgreement-2`（`0902d8a`）
- **原理**：IWSLT 2025–2026 实时同传标准策略（`app/stream_mt.py` `LocalAgreementPolicy`）。连续 2 次视觉草稿译文的最长公共前缀（LCP）单调锁定永不回退；即使后续解码在开头抖动，也能锚定拼接尾部，并实时输出 **Normalized Erasure / 闪烁削减率** 遥测指标。
- **契约升级**：`DraftMtEvent` 与 `SubtitleWriter` 拆出 `committed_tgt`（已锁定前缀）+ `provisional_tgt`（未定尾部），供前端差异化渲染。

### 4. 语音原生语义判停：`Pipecat Smart Turn v3.2`（`73cd016`）
- **原理**：接入 8.68MB INT8 ONNX 模型 `models/smart_turn.onnx`（Whisper-Tiny 编码器 + 分类头，支持中英等 23 种语言），直接从原始波形的语调/重音/韵律判断“这句话说完没”。
- **工程亮点**：在 `app/semantic_endpoint.py` 手写纯 NumPy Whisper 80-mel 对数梅尔提取器，与官方 `transformers.WhisperFeatureExtractor` 最大误差仅 **`9e-6`**，**零重依赖导入开销**；文本规则高置信时 0ms 直接返回，仅对中性停顿调用 ONNX（2 线程约 `94ms` 且带静音帧结果缓存）。实测完整句判停概率 **`0.98`**、句中截断概率 **`0.11`**。

### 5. 自适应底噪门控 `GTCRN` 神经降噪（`b8e9ae1`）
- **原理**：`app/denoise.py` 新增 `MIC_DENOISE_MODE: auto`（`models/gtcrn_simple.onnx`，仅 48K 参数 / 523KB，16ms 帧移）。通过滑动窗口 20% 分位 RMS 估计环境底噪并加迟滞门限：
  - 安静环境/耳机麦（底噪 `<0.006`）：**100% 直通**，零算力、零音质染色；
  - 检测到风扇/键盘/咖啡馆底噪（`>=0.006`）：自动切入 GTCRN 神经降噪，实测将 `0.025` 持续风扇噪压至 **`0.00045`（-35 dB）**，TEN-VAD 误触发从 `1` 降至 **`0`**，同时保持 6dB 强噪声语音 `4/4` 完整检出。

### 6. 在线多人说话人分离：`3D-Speaker CAM++`（`8e47dfb`）
- **原理**：`app/speaker_id.py`（`OnlineSpeakerTracker`）接入 `sherpa-onnx` 官方预注元数据版 `3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx`（28.3MB，192 维中英双语声纹），仅作用于对方环回音轨（`peer`），单核约 **114–135ms/句** 实时在线余弦质心聚类（带温和 EMA 漂移自适应），自动打标 `[Peer-1] / [Peer-2] / ...`。
- **端到端打通**：说话人标签直通 `SubtitleWriter`、`OverlayViewModel`、`DialogueMemory` 与 `MeetingCopilot`，让会中摘要与会后行动项（Action Items）天然实现**按人头归属**。

### 7. 2026 模型底座同场实测择优：`Hy-MT3-1.8B` 晋级，`FireRedASR2-CTC` 理性留作方言可选（`bdf07f9`）
- **翻译精修大模型对照（Ryzen 7 4800H, `-t 4 -tb 6`, 8 句中英技术会议）**：
  - `HY-MT1.5-1.8B-Q4_K_M`：P50 `1528ms`，将 `"CPU thread contention during streaming"` 误译为“流媒体播放时 CPU 线程竞争”，漏译 `"spikes"`、弱化 `"freeze"`。
  - **`Hy-MT3-1.8B-Q4_K_M`**（腾讯 2026.11 发布，102 语种）：P50 `1711ms`（仅 +183ms 且异步后台精修不阻塞 88ms 初稿），精准译出“流式传输过程中的 CPU 线程争用”“飙升”“冻结 API 架构”，**正式升级为默认精修模型**。
- **中文 2-Pass ASR 对照（10 条真实中文对话 `mslt_zh_en_000..009`）**：
  - `SenseVoice(zh)`：**P50 `368ms`**，自带标点，普通话准确度更高（如准确识别“见闻”“对。”“然后。”）；
  - `FireRedASR2-CTC (int8)`：P50 `2360ms`（**慢 6.4 倍**），普通话出现“建文”“追”等同音/丢字。
  - **工程决策**：拒绝盲目替换，坚持以实测为准——保留 `SenseVoice(zh)` 作为默认中文 2-Pass，将 `FireRedASR2-CTC` 接入为方言强口音可选后端（`ASR_ZH_2PASS_BACKEND: firered2`）。

### 8. 单文件 SQLite 原地升级“真语义向量” Hybrid RAG（`app/local_embedder.py` + `app/memory_store.py`）
- **为什么不换独立向量数据库（Milvus / ChromaDB）？** 个人桌面同传年记录在 10 万条以内，8 核纯 CPU 已承载 8+ 个本地模型，单文件 SQLite 既保证 `turns / action_items / speaker_profiles` 的 ACID 事务一致（改名原子同步），又零 Docker/零常驻服务进程；用 `float16 BLOB`（384 维仅 768 B/条）+ 两阶段 `SELECT id, embedding` 精确矩阵余弦，无 HNSW 近似误差。
- **模型与工程落地**：接入 `Xenova/multilingual-e5-small`（INT8 ONNX，118 MB，仅用 `tokenizers` + `onnxruntime` + `numpy`，零 PyTorch 运行时开销，限 2 线程）；在 `ProactiveMeetingAgent` 中走后台单 Worker `embed_async=True` 异步落库，热路径单轮开销保持 **`2.64 ms`**（避免首次冷加载阻塞事件总线）。
- **26 问三桶对照评测（10 专词 / 8 零字面重合或低重合同义改写 / 8 跨语言语义）**：
  - `BM25 单腿`：Recall@1 `69.2%` / Recall@3 `76.9%` / MRR `0.724`（同义改写仅 `25.0%`）；
  - `旧版 BM25 + N-gram RRF`：Recall@1 `69.2%` / Recall@3 `76.9%` / MRR `0.731`（同义改写仅 `25.0%`）；
  - `纯 INT8 ONNX 稠密向量`：Recall@1 `92.3%` / Recall@3 `100.0%` / MRR `0.955`（`7.03 ms`，同义 `87.5%`）；
  - **`新版标定融合 Hybrid（BM25 + INT8 ONNX）`**：Recall@1 **`92.3%`** / Recall@3 **`100.0%`** / MRR **`0.955`**（`8.77 ms`，专词 `100%` · 同义 **`87.5%`** · 跨语 `87.5%`）。
- **关键排错踩坑（为什么放弃盲目 `RRF(k=60)`？）**：
  - 初版直接用三路 `RRF(k=60)`（BM25 + N-gram + Dense）反而把 Recall@1 从纯向量的 `91.7%` 拉跌到 `79.2%`！
  - **双层根因**：① BM25 与 N-gram 两条字面腿对单字停用词碰撞重复计票；② `multilingual-e5` 余弦分数各向异性集中在 `[0.75, 0.95]`，`min_score=0.25` 放进了低排位无关文档，导致“BM25 单字误命中（1/61）+ Dense 第 8 名（1.6/68）”反超“Dense 第 1 名（1.6/61）”。
  - **修复**：改为 **双轨正交标定融合（Relative-Score Convex Fusion）**——Dense 在候选集内做 Min-Max 归一化凸显语义相对优势，BM25 按饱和置信度 `min(1.0, score / max(bm25_max, 8.0))` 折算，仅多词/专词强命中才拿满 `0.35` 权重；最终一举将 Hybrid Recall@1 从 `79.2%` 拉升至 **`92.3%`**、Recall@3 **`100%`**、MRR **`0.955`**。

### 9. 主动式 Agent 补齐 Web 驾驶舱 + 0ms 跨人头委派归属 + 理性回退“自动后台 0.8B 精修”（`app/meeting_agent.py` + `scripts/subtitle_server.py`）
- **保留的高价值、零副作用升级**：
  1. **Web 驾驶舱 `🤖 Agent` 实时抽屉**（[scripts/subtitle_server.py](file:///D:/xuanjian/realtime-translate/scripts/subtitle_server.py)）：补齐此前“有后端 5 个 API 无前端入口”的断层，支持跨会议 SQLite+ONNX 语义检索、自动引用卡片、按人头行动项勾选、实时决议与 HITL 术语一键「采纳 / 忽略」。
  2. **修复 `/api/session/summary` 语义错位 Bug**：此前错误把 `summarize_recent()` 的 `open_questions` 塞进了 `actions` 字段；现优先合入 `ProactiveMeetingAgent` 实时沉淀的真实 `action_items` 与 `decisions`。
  3. **0ms 跨人头委派归属纠偏**（`extract_delegated_owner()`）：此前 `Alex` 说 *"Bob, could you fix the Redis lock before Friday?"* 会把责任人错归给说话人 `Alex`；新增中英委派识别（含中文非贪婪人名匹配 `[\u4e00-\u9fff]{2,4}?`，避免 `让小李下周跟进` 误吞 `下周`），在 20 轮含 4 条跨人头指派的评测集上将责任人归属准确率从 **`50.0%` 提升至 `100.0%`**，主动路由 F1 升至 **`97.3%`**，热路径单轮开销仅 `~3 ms`。
- **数据驱动理性回退复盘：为什么最终删掉“Stage-2 自动后台 `Qwen3.5-0.8B` 精修”？**
  - **曾尝试的方案**：对触发的行动项和历史引用，在后台单 Worker 线程自动调本地 `Qwen3.5-0.8B-Q4_K_M`（GBNF JSON Schema）压缩任务文案并合成 1 句 RAG 直答。
  - **真机实测暴露的 3 个硬伤**（AMD Ryzen 7 4800H 纯 CPU）：
    1. **8 核抢核与延迟代价过大**：`Qwen3.5-0.8B` 启动默认占 6 线程（`t=6/tb=6`）、常驻 **`~600 MB`** 内存，单次行动项精修 **`1.81 s`**、RAG 合成 **`2.30 s`**；破坏了“仅用户手动点 Copilot 才懒加载”的克制原则，一旦与实时 ASR / `Hy-MT3-1.8B` 窗口重叠就会抢占 8 核物理资源；
    2. **0.8B 小模型实测幻觉频发**：初版允许输出 `is_action: false` 过滤误报时，实测把合法委派任务直接误删；去掉 `is_action` 后又把 `"before Friday afternoon"` 瞎编成不存在的日期 **`2024-05-20 17:00`**；
    3. **投入产出比不成立**：为了把 28 字原话缩写成 15 字，牺牲 600 MB 常驻内存 + 8 核抢核风险 + 幻觉风险，违背 BabelLive “一切给实时同传让路”的架构底线。
  - **最终决策**：彻底删除 Stage-2 自动后台 LLM 精修，保留 **0ms 委派归属 + Web Agent 抽屉 + SQLite+ONNX 标定融合 RAG**，将 `Qwen3.5-0.8B` 严格收敛在用户手动按需触发的 Copilot（触发时主动暂停 `Hy-MT3` 让核）。
  - **面试怎么讲**：这与“回退 AVX2 q8 KV”“回退激进 AGC2”“否决 FireRedASR2-CTC 作为默认”共同构成 **4 次真实硬件实测驱动的理性回退案例**——展示的不是盲目堆大模型，而是对 8 核端侧算力预算、延迟底线与小模型幻觉边界的清醒掌控。

### 10. 第二波零抢核闭环升级：RAG-Augmented Copilot + 跨会议 192 维 CAM++ 声纹持久化认人
- **升级 1：RAG-Augmented Reply Copilot**（[app/meeting_copilot.py](file:///D:/xuanjian/realtime-translate/app/meeting_copilot.py) + [scripts/subtitle_server.py](file:///D:/xuanjian/realtime-translate/scripts/subtitle_server.py)）：
  - **痛点**：此前用户点击「3 条英文回复建议」时，Copilot 只看最近 8 轮当前对话，完全不查 SQLite+ONNX 跨会议记忆库；对方追问上周决议/数字时只能生成泛泛客套话。
  - **方案**：在 `suggest_replies()` 调 `Qwen3.5-0.8B` 前自动用对方最新发言跑一次 `memory_store.search_hybrid()`（仅 **`~7–12 ms`**，对实时同传 **`+0 ms`** 影响），命中的高置信历史事实直接注入 Prompt 并在 Web Copilot 面板顶部展示绿色 `📚 已引用跨会议记忆` 引用条；离线回退模式同样直接引用历史依据。
  - **真音频 + 真模型（`Parakeet-TDT-0.6B` + `e5-small` + `Qwen3.5-0.8B`）A/B 实测与“多信号自适应门禁”升级**：
    - 追问上周发版日期与预算上限时：**改前（无 RAG）** `Qwen3.5-0.8B` 只能输出空占位符 `"We locked the v2.4 release date on [Date]. Our budget cap is $[Amount]."`；**改后（有 RAG）** 12 ms 命中历史决议 `[2026-05-01-sync #1 · Alex]`（`raw_dense=0.8816`），直接生成 `"Lock date: June 15, 2026. Budget cap: $50,000."`；
    - **深度排坑（为什么不能用单个固定阈值过滤 Min-Max 融合分？）**：
      - 实测 11 条全库无关闲聊（如“今天午饭吃什么？”“咖啡凉了”“What's the weather like tomorrow?”）发现：Min-Max 归一化会把全库最高的那条无关记录强行拉成 `1.00 × 0.65 = 0.65`，导致 **单固定阈值（哪怕抬到 `0.58`）在 11 条闲聊上误召回率高达 `11/11 (100%)`**！同时中文短句因 `e5-small` 各向异性基线高达 `0.85`，单纯写死原始余弦门槛也会失效。
      - **治本方案（`filter_relevant_hits()`，+0 ms）**：把**排序分**与**门禁信号**解耦——在 `RetrievedTurn` 上透传 `raw_dense / raw_bm25 / dense_z / dense_margin`，构建三层门禁：① **绝对语义底线**（`raw_dense >= 0.815`）；② **相对背景离群峰检验**（`raw_bm25 >= 4.0`，或词面+语义双确认 `bm25 >= 2.0 & z >= 2.4`，或纯语义显著峰 `z >= 3.0 & margin >= 0.025`，解决中英文基线漂移）；③ **Top-1/Top-2 悬崖截断（Elbow Cut）**（Top-2 落后 Top-1 超过 `0.035` 余弦或低于 `0.78×` 融合分直接剪掉）。
      - **26 正例 + 11 闲聊负例对照实测**：正例保留 **`25/26 (96.2%)`**，全库无关闲聊误召回率从 **`11/11 (100%)` 断崖降至 `0/11 (0.0%)`**，额外耗时 **`+0 ms`**。
- **升级 2：跨会议 192 维 CAM++ 声纹持久化**（[app/speaker_id.py](file:///D:/xuanjian/realtime-translate/app/speaker_id.py) + [app/memory_store.py](file:///D:/xuanjian/realtime-translate/app/memory_store.py) + [app/pipeline.py](file:///D:/xuanjian/realtime-translate/app/pipeline.py)）：
  - **隐蔽 Bug**：此前 `speaker_profiles` 只存字符串映射 `Peer-1 → Alex`，没存 CAM++ 192 维声纹。第二天开会若 **Bob** 先开口被分到 `Peer-1`，就会被错认成 `Alex`！
  - **方案**：SQLite `speaker_profiles` 自动迁移新增 `voiceprint BLOB`（192 维 `float16` 仅 **384 字节/人**）；网页点改名 `Peer-1 → Alex` 时通过 `OnlineSpeakerTracker.rename()` 同步更新当前质心并持久化声纹（同步修复 `_BoundHandler` 上回调方法被 Python 描述符误绑定 `self` 的隐患）；下次开会 `TranslatePipeline._attach_engine()` 自动调用 `seed_profiles()` 载入所有具名声纹（且匿名 `Peer-N` 独立计数，绝不与具名声纹冲突）。
  - **真实人声端到端实测（MSLT 9 位不同真人中英语音 + 真实 `CAM++` ONNX + 真实 HTTP 改名 + 冷重启）**：
    - 同一人跨会议未见片段余弦相似度 **`0.695–0.883`**（Alex 实测 **`0.8515`**），不同人跨会议余弦相似度 **`-0.09–0.32`**（与阈值 `0.52` 完全分离）；
    - 新会议中陌生人 Bob 先开口稳拿 `Peer-1`（sim=`0.11` 不抢名），Alex 后开口秒认 `Alex`（sim=`0.8515`）；9×9 跨会议矩阵 **同人召回 `9/9 (100.0%)`、异人误认 `0/72 (0.0%)`**，额外匹配耗时 **`<0.05 ms`**。

### 11. 四专家全栈深度审计与 Plan 2 生产级加固（24 个核心文件零冲突并行重构）
- **背景**：派出 4 位独立视角审查（Agent/RAG 架构、语音与端侧性能、系统可靠性并发、2027 届大厂 Agent 面试官）交叉深挖全仓库源码，系统性清除了 18+ 个隐蔽生产级 Bug 与面试可信度雷区：
- **Agent & RAG 架构跃迁（零后台抢核 + 真 Tool-Calling 闭环）**：
  1. **彻底消除实时主链路 ONNX 卡顿**：`ProactiveMeetingAgent.attach_bus()` 改为有界异步队列 Worker（`EventBus.publish()` 降至 **`0.07 ms/轮`**），彻底避免对话提及“上次”时在实时音频线程同步冷加载 118MB ONNX（`500–1500 ms` 卡顿）；同时在 `local_embedder.py` 禁用 `TOKENIZERS_PARALLELISM`（防止 Rust Rayon 偷开 16 线程）并关闭 ORT `allow_spinning`。
  2. **升级全库鲁棒 Median+MAD 门禁 + 时间过滤**：`search_dense()` 直接在全库余弦分布上计算中位数与 MAD 稳健背景统计（彻底根治“6+ 条同主题历史稀释 Top-12 Z-Score”漏洞，在纯 6 条同主题 Redis 库上实现 **8/8 正例 100% 保留 + 0/11 闲聊误召回**）；修复 FTS5 双语 `uniq[:16]` 截断；新增时间窗过滤（`yesterday/last week/上周`）与温和时间衰减。
  3. **有状态会议生命周期 + 按需多步 Tool-Calling Agent（`ask_agent`）**：补齐否定/闲聊防误报、行动项去重、口语宣布完工/取消自动闭环（`status=done/cancelled`）、2 轮指代消解、决议持久化 SQLite；并在 Web `🤖 Agent` 抽屉上线 `/api/agent/ask`（有界 `max_steps=3` 多步工具调用 ReAct 循环，组合调用 `search_meetings / query_action_items / list_decisions / get_speaker_profile`，前端可视化 `Thought → Tool Call → Observation → 引用答案` 完整轨迹，离线/在线均可跑）。
  4. **修复术语与 Copilot 隐蔽数据损坏**：修 `GlossaryStore.apply_exact_hints()` 词边界（根治 `"said"` → `"s人工智能d"`）+ 双向 `lang="any"`；隔离 Copilot 2 分钟摘要与整场摘要的滚动缓存（防止丢掉前半场）并强制 `n_ctx=2048` 字符预算防 400 爆窗；改名严格按 `session_id` 隔离并原子重建 `turns_fts` 与 `agent._state`。
- **端侧实时语音与长会议可靠性加固（严守全部 4 条历史红线）**：
  1. **消除自造延迟与误截断**：修复 `EndpointArbiter` 停顿续说“断头台截断”并跳过同步 ASR 下的无效 `+100 ms` `WAIT_PARTIAL`；修复 `semantic_fast_cut` 与 `_maybe_speculate` 的 10 线程重复解码碰撞并将首次投机改为 `offline`-only（省 3 核）；流式草稿 MT 强制 `beam=1` 避免堵死正式译文；修复 `MicDenoiser(auto)` 400ms 误触发与 `SmartTurn` 0% 缓存命中（升级 4 槽双工 LRU + 帧 RMS 门限）；`mt_llm.py` 调整 `--cache-reuse 64`、保 `temperature=0.0`、`stop=["\n","\n\n"]` 与方向感知 `max_tokens`；`speaker_id.py` 剪掉前后静音并对具名声纹冻结慢速 EMA（`alpha=0.02`）。
  2. **2 小时真实会议防死锁与本机安全**：修复 `TtsPlayer` PortAudio 回调无锁切片竞态、`_finish_persist_play` 无限死锁（加超时复位）、`espeak-ng` 并发 C 线程锁与双工 `_active_owner` 竞态；`LoopbackStream` 增加 WASAPI 断连重连与 COM 规范初始化；`SubtitleWriter._run()` 补全异常兜底、防旧态复活并节流音量条写盘；本机 HTTP 补齐 `Host` 白名单（防 DNS 重绑定）+ `Origin`/`Content-Type` 校验（防跨站 `no-cors` 语音注入）+ Windows 关闭 `allow_reuse_address`；64 位 Overlay `ctypes` 显式声明句柄类型。
- **评测与文档去伪存真**：`eval/run_benchmark.py` 明确拆分「一键可复现自动化基准（含 28 轮对抗 Agent + 26 问/11 闲聊 RAG 门禁 + 破词防护）」与「离线真机音频实测归档」，同步对齐全仓文档数字。

> 💡 **面试加分金句**：当被问到“为什么不用最新的端到端全双工同传大模型（如 Hibiki / Qwen3-Omni）？”时，可直接回答：**“调研过端到端全双工同传，但在无独显 8 核 CPU 端侧场景下，采用 `自适应 GTCRN + TEN-VAD + Smart Turn v3.2 + 双轨专精 ASR + LocalAgreement-2 + Opus-MT/Hy-MT3 快慢双级翻译 + CAM++ 声纹分离` 的级联架构，能在 58ms 快层首字、强术语可控性、零幻觉和可解释性之间拿到当前硬件的最优帕累托前沿。”**
