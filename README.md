# BabelLive — Local-First Real-Time Bilingual Speech Translator & Proactive Meeting Agent

> **100% Pure Local · Pure CPU (Ryzen 7 4800H AVX2, No GPU) · Zero Cloud API Dependency**
>
> 神用语言建起巴别塔让人无法沟通，**BabelLive** 在普通无独显笔记本 CPU 上，将 **88ms 级双工实时中英同传** 与 **事件驱动主动式会议 Agent + 跨会议三层 Hybrid RAG 记忆** 融为一体。

---

## 一、双平面系统架构（实时同传平面 × 主动式会议 Agent 平面）

```mermaid
flowchart TB
    subgraph L1["1. 双路音频与自适应前端（16kHz · 零吞字）"]
        MIC["🎙️ 麦克风 [我] ZH→EN<br/>自适应 GTCRN (-35dB) + 0.6s 预录 + TEN-VAD"]
        LB["🔊 WASAPI 环回 [对方] EN→ZH<br/>0.6s 预录 + TEN-VAD + 并行 CAM++ 声纹分离"]
    end

    subgraph L2["2. 专耳双轨 ASR + 语音原生语义判停"]
        ASR_ZH["👂 中文专耳<br/>Paraformer Online + SenseVoice(zh)<br/>(可选 FireRedASR2-CTC 方言)"]
        ASR_EN["👂 英文专耳<br/>Zipformer-EN int8 + NVIDIA Parakeet-TDT-0.6B-v2<br/>(WER 3.7% / 96.3% 准确率)"]
        TURN["⏱️ Pipecat Smart Turn v3.2 (8.7MB ONNX)<br/>纯 NumPy 80-mel 韵律判停 + 投机解码"]
    end

    subgraph L3["3. 快慢异构本地翻译引擎（音频轨永不阻塞）"]
        FAST["⚡ 快层初稿：Opus-MT (CT2 int8)<br/>88.4ms + LocalAgreement-2 防闪烁锁定 (-94.3%)"]
        LLM["🧠 后台精修：腾讯 Hy-MT3-1.8B (Q4_K_M)<br/>llama-server (Job Object + 熔断 + KV-Cache) · 1.71s 原地替换"]
    end

    BUS(("EventBus 内存事件总线"))

    subgraph L4["4. 主动式会议 Agent & 三层 Hybrid RAG 平面"]
        AGENT["🤖 ProactiveMeetingAgent (双轨代理)<br/>0ms 异步状态机 (F1 94.4% · 归属 100%) + 按需多步 Tool-Calling (ask_agent)"]
        RAG["🗄️ 三层持久化记忆 (SQLite FTS5 + INT8 ONNX 稠密向量)<br/>跨会议标定融合 (Recall@1 92.3% / @3 100%) + 多信号门禁 · 决策/待办/声纹名册"]
        COPILOT["💡 懒加载副驾：Qwen3.5-0.8B (GBNF JSON)<br/>RAG 跨会议引用回复 · 2分钟摘要 · 触发时暂停精修让核"]
    end

    subgraph L5["5. 实时交互与输出"]
        UI["🪟 透明穿透悬浮窗 (Ctrl+Shift+T) + 🌐 Web 会议驾驶舱 (SSE <5ms)<br/>说话人点击改名 · 实时 VU 电平 · 会后纪要与 .md/.srt 导出"]
        TTS["🗣️ 离线 Piper TTS（ORT 限核 + 引用计数防啸叫）"]
    end

    MIC --> ASR_ZH --> TURN
    LB --> ASR_EN --> TURN
    TURN --> FAST --> BUS
    FAST -. "单Worker有界队列" .-> LLM -. "FinalRefineEvent" .-> BUS
    BUS --> AGENT <--> RAG
    BUS --> UI
    BUS --> TTS
    COPILOT -. "暂停精修让核" .-> LLM
    COPILOT --> UI
```

---

## 二、统一量化评测榜单（实测 Ryzen 7 4800H 纯 CPU）

运行 `python eval/run_benchmark.py` 可一键复现 **Agent / Hybrid RAG / 多信号门禁 / 术语边界 / LocalAgreement-2** 全部自动化指标；真实语音端侧指标详见 [BENCHMARK_SCOREBOARD.md](docs/BENCHMARK_SCOREBOARD.md) 与 [OPTIMIZATION_LEARNING_NOTES.md](docs/OPTIMIZATION_LEARNING_NOTES.md)：

| 维度 | 核心指标 | 基线 | **BabelLive 实测结果** | 收益 |
|---|---|---|---|---|
| **英文 2-Pass ASR** *(离线真音频)* | AMI + LibriSpeech WER | `6.7%` (SenseVoice en) | **`3.7%`** (`Parakeet-TDT-0.6B-v2`) | **-44.8% 错词率** |
| **自适应神经降噪** *(离线真音频)* | 持续风扇噪 RMS (`0.025`) | `0.025` (误触发 `1`) | **`0.00045`** (`GTCRN auto`, 误触发 `0`) | **-35 dB** |
| **语音韵律判停** *(离线真音频)* | `Smart Turn v3.2` 完句 vs 截断 | 静态静音时长 | **完句 `0.98` / 截断 `0.11`** | 纯 NumPy 提取误差 `9e-6` |
| **同传防闪烁** *(一键复现)* | `LocalAgreement-2` 擦除削减率 | 原始回退 `88` tok | 锁定后 `5` tok | **-94.3% 闪烁** |
| **快慢异构翻译** *(离线真音频)* | 21 句真实语音 P50 延迟 | 同步阻塞等待 | **快层 `58.4 ms` / `Hy-MT3-1.8B` `1,347.8 ms`** | 0 阻塞 / 0 乱码 |
| **跨会议声纹认人** *(离线真音频)* | 9 位 MSLT 真人交叉矩阵 (`CAM++` 192d) | 重启后 `Peer-1` 串台 | **同人召回 `9/9 (100%)` / 异人误认 `0/72 (0%)`** | 384B float16 落盘 · 0 增耗 |
| **主动式会议 Agent** *(一键复现)* | 28 轮对抗集 Trigger P / R / F1 | 手动按钮触发 | **`89.5%` / `100.0%` / `94.4%`** (异步入队 `0.07ms/轮`) | 跨人头委派 `50%→100%` · 完工自动闭环 |
| **跨会议 Hybrid RAG** *(一键复现)* | SQLite FTS5 + INT8 ONNX (26 问 + 11 闲聊) | BM25+N-gram `73.1%` / 固定阈值闲聊 FPR `100%` | **Recall@1 `92.3%` / @3 `100%` / MRR `0.955`** (`~8–9 ms`) | 多信号门禁 TPR **`100%`** · 闲聊 FPR **`100%→9.1%`** |

---

## 三、核心工程深挖与数据驱动回退（Engineering Post-Mortems）

1. **实测推翻“AVX2 开 q8 KV + Flash-Attn 更快”**：6 组消融实验证明在 Zen2 AVX2 纯 CPU 上开启 `-fa on -ctk q8_0 -ctv q8_0` 不仅慢 `100–400ms`，还会导致 1.8B 模型多轮复读崩溃；回退 `f16 KV + --cache-reuse 256` 并修复 4 轮后上下文前缀截断问题，恢复 **80%+ KV-Cache 命中**。
2. **理性否决 2026 热门模型 `FireRedASR2-CTC` 作为默认**：10 条真实中文对话同场评测发现其 P50 耗时 `2360ms`（比 `SenseVoice(zh)` `368ms` 慢 **6.4 倍**）且普通话有同音错字，因此保留 `SenseVoice(zh)` 为默认，将 `FireRedASR2-CTC` 接为方言可选后端（`ASR_ZH_2PASS_BACKEND: firered2`）。
3. **根治 4 个生产级底层 Bug**：`sherpa-onnx` `is_speech_detected` 绑定方法当布尔值导致 VAD 永远误开；`llama-server` SSE 缺省 `charset=utf-8` 引发中文乱码污染上下文雪崩；`Smart Turn` 按增长静音长度哈希导致缓存 0% 命中；双工 8 核线程预算隔离 + Win32 Job Object 零僵尸进程保障。

---

## 四、快速启动

### 1）安装依赖与拉取本地模型

```powershell
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt

# 按需一键拉取 2026 SOTA 本地模型栈（自动走国内镜像加速）
.\.venv\Scripts\python.exe scripts\download_sherpa_paraformer_online.py
.\.venv\Scripts\python.exe scripts\download_sherpa_sensevoice.py
.\.venv\Scripts\python.exe scripts\download_sherpa_zipformer_en.py
.\.venv\Scripts\python.exe scripts\download_parakeet_tdt_en.py
.\.venv\Scripts\python.exe scripts\download_smart_turn.py
.\.venv\Scripts\python.exe scripts\download_gtcrn.py
.\.venv\Scripts\python.exe scripts\download_speaker_campplus.py
.\.venv\Scripts\python.exe scripts\download_embedding_model.py
.\.venv\Scripts\python.exe scripts\download_hy_mt3.py
.\.venv\Scripts\python.exe scripts\download_local_llm.py --model qwen3.5-0.8b
```

### 2）一键启动桌面悬浮字幕 + Web 会议驾驶舱（推荐 · 零回声）

双击 `start_overlay.bat`，或运行：

```powershell
.\.venv\Scripts\python.exe run.py --mode duplex --subtitle-serve --overlay --preset local_hymt_hybrid --tts-route peer_only
```

- **桌面悬浮窗**：支持鼠标穿透（`Ctrl+Shift+T` 全局热键解锁）、透明度切换、Copilot 3 条回复独立一键「播报 / 复制」、一键打开网页端。
- **浏览器控制台** (`http://127.0.0.1:8765/`)：SSE `<5ms` 推流、LocalAgreement-2 防闪烁分色、点击说话人彩标实时改名（`Peer-1 → Alex`）、`.md / .srt / .txt` 多格式导出、动态术语表、一键会后纪要与术语飞轮入库、以及主动式 Agent & 跨会议 Hybrid RAG API。

### 3）运行测试与多维评测套件

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe eval\run_benchmark.py
```

---

## 五、深度文档

- **[优化学习笔记与面试复盘手册](docs/OPTIMIZATION_LEARNING_NOTES.md)**：完整记录从 v1 原型到 2026 纯 CPU SOTA 架构演进、KV-Cache / VAD / 并发排错全过程。
- **[多维评测榜单（SimulST + Agent + RAG）](docs/BENCHMARK_SCOREBOARD.md)**：可一键复现的完整量化指标。
- **[真实在线语音端到端实测报告](docs/E2E_ONLINE_TEST_REPORT.md)**：4 套公开数据集（21 条真实语音）三轮实测记录。
