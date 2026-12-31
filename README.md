# BabelLive — 全本地端侧实时双语互译系统

> 原仓库名 `realtime-translate`。神用语言建起巴别塔让人无法沟通，**BabelLive** 用全本地端侧 AI 在你的笔记本 CPU 上实时打破语言隔阂。

## 一、核心架构（纯本地 · 纯 CPU · 零 API 依赖）

- **听（双轨专耳专听 ASR）**：`TEN-VAD`（`0.20s` 确认 + `0.60s` 引擎句首预录防吞字）+
  - **中文轨 `[我]`**：阿里流式 `Paraformer Online` + `SenseVoice 2pass (language="zh")`；
  - **英文轨 `[对方]`**：专用流式 **`Zipformer-EN int8`**（`73.4MB`，实时吐中文乱码 `7/15 → 0/15`）+ 2-Pass 定稿 **NVIDIA `Parakeet-TDT-0.6B-v2 int8`**（AMI 会议 + LibriSpeech-other 词错误率 `6.7% → 3.7%`，直降 44%，P50 `595ms`）；
- **译（大小模型双层协同）**：
  - **快层（104ms）**：`CTranslate2 int8 Opus-MT` 负责简单短句快车道（Smart Router）、说话中途浅灰实时草稿与首屏乐观上屏；
  - **精修层（965ms）**：托管官方 `llama.cpp` b13810 `llama-server.exe`（multi-ISA AVX2 + `--cache-reuse`）运行 **腾讯 `HY-MT1.5-1.8B-Q4_K_M`**（支持原生术语干预 + 5 轮双人上下文翻译，后台异步流式原地替换，不阻塞音频采集）；
  - **Copilot 通用副驾**：懒启动 `Qwen3.5-0.8B-Q4_K_M` 负责 2 分钟实时摘要、3 条英文回复建议与会后智能纪要（`--post latest --summarize`）；
  - **可选扩展**：预留标准 OpenAI-compatible 环境变量接口（`RT_LLM_BASE_URL` / `RT_LLM_MODEL`），断网自动回退本地模型。
- **说（TTS）**：离线 `Piper` 持久音频流 + 独立 `LOOPBACK_MUTE_ON_TTS` 环回防自听 + `--tts-route peer_only|both|off`
- **产品形态**：原生置顶透明鼠标穿透悬浮字幕窗（`Ctrl+Shift+T` 全局热键解锁）+ 浏览器双人对话气泡页（SSE `<5ms` 推流 + `/api/history` 全量搜索/导出 + 动态术语表 + Copilot 播报）

### 5 路端侧翻译模型真机对比（Ryzen 7 4800H 纯 CPU，同一套 18 句）

| 模型 | 体积 | 启动 | 翻译 P50 | 翻译 P90 | 定位 |
|---|---:|---:|---:|---:|---|
| **Opus-MT (CT2)** | 78MB×2 | `0.6s` | **`104 ms`** | **`181 ms`** | 快层初稿 / 短句路由 |
| **HY-MT1.5-1.8B（默认精修）** | 1081MB | `2.2s` | **`965 ms`** | `2,346 ms` | **纯翻译质量全场第一** |
| **Qwen3.5-0.8B（默认 Copilot）** | **508MB** | `2.0s` | `1,297 ms` | **`1,807 ms`** | 2 分钟总结 `4.7s` 精准 JSON |
| Qwen2.5-1.5B | 1066MB | `1.8s` | `1,202 ms` | `2,559 ms` | 过渡基线 |
| Qwen3.5-2B | 1222MB | `2.4s` | `3,008 ms` | `4,678 ms` | 过慢，长句易串台 |

---

## 二、快速启动

### 1）一键桌面透明悬浮字幕（推荐 · 零回声）

双击 [start_overlay.bat](start_overlay.bat)，或运行：

```bat
cd /d D:\xuanjian\realtime-translate
.venv\Scripts\python.exe run.py --mode duplex --subtitle-serve --overlay --preset local_hymt_hybrid --tts-route peer_only
```

- 悬浮窗点击「穿透:关」开启鼠标穿透后，按 **`Ctrl+Shift+T`** 随时解锁。
- 浏览器访问 <http://127.0.0.1:8765/> 查看双人对话气泡、全量搜索/导出、动态术语表与 Copilot。

### 2）切换翻译 + Copilot 同模预设（Qwen3.5-0.8B）

```bat
.venv\Scripts\python.exe run.py --mode duplex --subtitle-serve --overlay --preset local_llm_hybrid --tts-route peer_only
```

### 3）会后重译 + 纪要 + 术语飞轮

```bat
.venv\Scripts\python.exe run.py --post latest --summarize
.venv\Scripts\python.exe run.py --apply-glossary data\sessions\<id>
```

双工会话采用 **O(1)/块独立双轨录音**（`mic_raw.wav` + `peer_raw.wav` + `peer_offset_sec`），会后零算力成本精准分离 `**[我]**` / `**[对方]**`。

### 4）模型准备与测试

```bat
.venv\Scripts\python.exe scripts\download_sherpa_zipformer_en.py
.venv\Scripts\python.exe scripts\download_parakeet_tdt_en.py
.venv\Scripts\python.exe scripts\download_local_llm.py --model hy-mt1.5-1.8b
.venv\Scripts\python.exe scripts\download_local_llm.py --model qwen3.5-0.8b
.venv\Scripts\python.exe -m pytest -q
```

---

## 三、技术文档与学习复盘

- **[优化学习笔记与面试复盘手册](docs/OPTIMIZATION_LEARNING_NOTES.md)**：完整记录从原型到纯 CPU 本地 SOTA 的架构演进、KV-Cache / VAD / 并发可靠性踩坑复盘与 8 道高频面试深挖 Q&A。
- **[真实在线语音端到端实测报告](docs/E2E_ONLINE_TEST_REPORT.md)**：4 套公开数据集（21 条真实语音）三轮实测指标、抓出的实战 Bug 及 A/B 回退记录。
