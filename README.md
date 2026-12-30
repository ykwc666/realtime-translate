# realtime-translate

## 一、这是什么

**实时中英双人对话互译 + 会中 Copilot + 桌面透明悬浮字幕窗。**  
全本地 CPU 离线开箱即用（默认 `Paraformer Online + SenseVoice 2pass + CT2 Opus-MT + Piper TTS`），并支持无缝接入本地/兼容 OpenAI 的小 LLM（`llama-server` / Ollama / 云端 BYOK）实现上下文翻译、术语表强约束与 ASR 同音纠错。

### V2 架构五大代际升级

1. **渐进并行启动（4.1s 可开口）**：主线程只加载 Online Paraformer，SenseVoice 2pass / MT / TTS / 标点全部后台线程池并行预热，并通过 `app/event_bus.py` 广播就绪状态；同时拆解 `app/asr_obs.py` 与 `app/speculator.py` 并引入 YAML 场景预设（`presets/`）。
2. **真双通道全双工 + SSE 推屏 + 双声道说话人分离 + 软件 AEC**：
   - 修复 `duplex` 模式下我方/对方字幕互踩与中英颠倒 bug，改为左右对话气泡 UI + `<5ms` SSE `/events` 实时推送（移除热路径 `os.fsync()`）；
   - `duplex` 模式同步录制立体声 `duplex_raw.wav`（左声道 `[我]` / 右声道 `[对方]`），会后重译零算力成本精准分离说话人；
   - 新增轻量级 NLMS 软件回声消除器（`app/aec.py`，`MIC_AEC_ENABLED`）。
3. **双层上下文翻译引擎 + 动态术语表**：
   - `app/context_memory.py` 维护双人 5 轮滑窗上下文；
   - `app/glossary.py` + `GET/POST/DELETE /api/glossary` 支持会中实时增删术语；
   - `app/mt_llm.py` 支持 `--mt-engine ct2|llm|hybrid`（`hybrid` 先出 CT2 极速初稿再用 LLM 流式精修，超时/断网无感回退 CT2）。
4. **语义断句（Smart-Turn）+ 视觉流式草稿译文**：
   - `app/semantic_endpoint.py`（`--semantic-turn` / 预设启用）：高置信完整句 `0.25s` 快切，未完句自动延长等待防误切；
   - `app/stream_mt.py`：视觉字幕层实时推送浅灰斜体草稿译文，TTS 语音层仍只在句尾定稿播报，互不干扰。
5. **桌面置顶透明悬浮窗 + 会中 Copilot & 术语飞轮**：
   - `start_overlay.bat`（`app/overlay_ui.py`）：原生 `tkinter` + Win32 置顶/半透明/鼠标穿透悬浮条，零额外依赖；
   - `app/meeting_copilot.py`：一键「总结过去 2 分钟」与「生成 3 条英文回复建议」；
   - 会后 `run.py --post latest --summarize` 生成 `summary.md` + `glossary_suggestions.json`，再经 `--apply-glossary <session_dir>` 自动反哺术语表形成数据飞轮。

---

## 二、快速启动

### 1）一键桌面透明悬浮字幕（推荐）

双击 `start_overlay.bat`，或运行：

```bat
cd /d D:\xuanjian\realtime-translate
.venv\Scripts\python.exe run.py --mode duplex --subtitle-serve --overlay --preset call_low_latency
```

### 2）实时双语对话气泡页（浏览器）

```bat
cd /d D:\xuanjian\realtime-translate
.venv\Scripts\python.exe run.py --mode vad --subtitle-serve
```

浏览器打开 <http://127.0.0.1:8765/> 。顶部可查看各模块实时就绪状态、搜索字幕、暂停滚动、一键导出双语稿、打开「动态术语表」与「Copilot」。

### 3）开启上下文 LLM / 混合翻译引擎

```bat
set RT_LLM_BASE_URL=http://127.0.0.1:11434/v1
set RT_LLM_MODEL=qwen2.5:1.5b
.venv\Scripts\python.exe run.py --mode duplex --subtitle-serve --mt-engine hybrid --semantic-turn
```

### 4）会后重译 + 纪要 + 术语飞轮

```bat
cd /d D:\xuanjian\realtime-translate
.venv\Scripts\python.exe run.py --post latest --summarize
.venv\Scripts\python.exe run.py --apply-glossary data\sessions\<id>
```

产物：`transcript.md`（双声道自动带 `**[我]**` / `**[对方]**`）、`transcript.srt`、`transcript.jsonl`、`report.json`、`summary.md`、`glossary_suggestions.json`。覆盖前自动留档 `.bak`。

### 5）离线 wav 回放与场景预设

```bat
.venv\Scripts\python.exe run.py --mode file --file 路径.wav --no-tts
.venv\Scripts\python.exe run.py --mode dualsim --file 路径.wav --no-tts --preset meeting_high_acc
```

---

## 三、开发与测试

```bat
cd /d D:\xuanjian\realtime-translate
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe scripts\ab_mt_ct2_vs_llm.py --engines ct2,hybrid
```

默认参数严格保持与冻结基线 [docs/KPI_FREEZE_DIALOGUE_V2.md](docs/KPI_FREEZE_DIALOGUE_V2.md) 兼容（`MT_ENGINE="ct2"`、`MIC_AEC_ENABLED=False`、`ENDPOINT_SEMANTIC_ENABLED=False`），新能力通过 CLI 参数或 `presets/*.yaml` 按需开启。
