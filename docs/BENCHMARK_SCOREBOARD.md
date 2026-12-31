# BabelLive 统一多维度评测榜单（SimulST + Agent + Hybrid RAG）

> 生成时间：`2026-12-31 10:31:16` ｜ 运行环境：`AMD Ryzen 7 4800H (8C/16T, AVX2, Pure CPU, No GPU)` ｜ 复现命令：`python eval/run_benchmark.py`

## 1. 实时语音与同传核心指标（实测端侧纯 CPU）

| 模块 | 评测指标 | 基线 | BabelLive 当前 SOTA | 提升幅度 |
|---|---|---|---|---|
| 英文 2-Pass ASR | AMI + LibriSpeech WER | `6.7%` (SenseVoice en) | **`3.7%`** (Parakeet-TDT-0.6B-v2) | **-44.8% 错词率** |
| 自适应神经降噪 | 持续风扇噪声 RMS (0.025) | `0.025` (误触发 1) | **`0.00045`** (GTCRN auto, 误触发 0) | **-35 dB** |
| 语义韵律判停 | Smart Turn v3.2 完整 vs 截断 | 静态静音时长切句 | **完句 `0.98` / 截断 `0.11`** | 韵律感知防误切 |
| 流式防闪烁策略 | LocalAgreement-2 擦除削减率 | 原始回退 `88` tok | 锁定后 `5` tok | **-94.3% 闪烁** |
| 快慢双层翻译 | 首稿延迟 / 精修模型 | 同步阻塞等待 | **快层 `88.4 ms` / Hy-MT3 `1.71 s`** | 音频轨 0 阻塞 |
| 多人声纹分离 | 3D-Speaker CAM++ 192d | 单一 `[对方]` 标签 | **~120 ms/句**（与 2-Pass 并行 0 增耗） | 支持按人头归属 |

## 2. 主动式会议 Agent & 跨会议 Hybrid RAG 评测

| 评测维度 | 核心指标 | 实测结果 |
|---|---|---|
| **主动触发路由** (16 轮双语会议) | Trigger Precision / Recall / F1 | **`92.9%` / `100.0%` / `96.3%`** |
| **行动项抽取与溯源** | Speaker Attribution / Citation Grounding | **`100.0%` / `100.0%`**（单轮开销 `2.32 ms`） |
| **术语边界精准匹配** | Precision / Recall / 误命中数 | **`100.0%` / `100.0%`** (`FP = 0`) |
| **跨会议检索 (BM25 单腿)** | Recall@1 / Recall@3 / MRR | `100.0%` / `100.0%` / `1.0` |
| **跨会议检索 (BM25+N-gram RRF 混合)** | Recall@1 / Recall@3 / MRR / 耗时 | **`100.0%` / `100.0%` / `1.0`** (`0.68 ms`) |
