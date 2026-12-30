# Gate realtime 尺子报告

wav: `D:\xuanjian\realtime-translate\cache\ab_weekday\accept_phrases.wav`
测法: 分进程 A/B 交替 ×5，statistics.median / 最近秩 p90；repeat=2

## campaign 1

- n: 有声 5 / 总行 5
- p50: 2.649s → 2.634s (probe on → off)
- p90: 2.742s → 2.699s
- 5 轮 Δ: 0.01% / 1.67% / 4.34% / 0.27% / 0.59%
- median Δ: 0.59%

## campaign 2

- n: 有声 5 / 总行 5
- p50: 2.625s → 2.610s (probe on → off)
- p90: 2.703s → 2.665s
- 5 轮 Δ: 1.55% / 3.40% / 0.14% / 1.48% / 2.78%
- median Δ: 1.55%

## 尺子复现

两次 campaign 的 p50_off 相对差 = **0.91%**（验收 ≤3%）

## 复现命令

```bat
cd /d D:\xuanjian\realtime-translate
.venv\Scripts\python.exe scripts\gate_realtime_regression.py --rounds 5 --repeat 2
```


结果: **GATE_REALTIME_OK**（2026-11-11 存档读数，勿改）

---

## 2026-11-26 复跑记录（不替换上面的存档）

**先修了一个让尺子跑不起来的问题**：`app/translate.py` 的启动日志含 `↔`，
在重定向/管道下 stdout 按 cp936 编码 → `UnicodeEncodeError`，`--arm` 子进程必崩。
已改 ASCII（`中<->英`），并让 `run.py` 启动时把 stdout/stderr 固定成 UTF-8；
gate / soak 给子进程补 `PYTHONIOENCODING=utf-8`。**尺子现在能跑完并写出本报告。**

**但 3% 闸值在本机当前噪声下判不出**：

| 项 | 读数 |
|---|---|
| A/A 对照（同一 `--arm off` 跑 6 次） | wall 2.610–2.952s，**相对中位摆幅 5.78%** |
| 复跑 1（repeat=1） | median Δ 5.27%，FAIL |
| 复跑 2（repeat=2） | campaign1 Δ 3.20%、campaign2 Δ 3.52%、p50_off 复现差 3.56%，FAIL |
| 符号 | 两个 campaign 的 Δ 符号不一致（on 有时更快）→ 噪声，不是 probe 成本 |

结论：**不是 probe 回归，是阈值低于量测噪声地板**（A/A 已有 5.8%）。
若要继续用这把尺子，二选一：把闸值抬到噪声地板之上（≥6%）并 bump 名字；
或在 gate 里加一对 A/A 对照，闸值取 `max(3%, A/A 噪声)`。**在定案前，别用本闸的 PASS/FAIL 判产品好坏。**
