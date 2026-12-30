"""真实本地 A/B 实测：CT2 Opus-MT vs 进程内 Qwen2.5-1.5B-Instruct Q4_K_M GGUF。

包含三组实测：
- Suite 1: 高难口语上下文 / ASR 同音错字 / 动态术语表强约束（6 句）
- Suite 2: MSLT 真实双人对话集抽样（6 条 zh->en + 6 条 en->zh）
- Suite 3: 本地 Qwen2.5-1.5B 驱动的 MeetingCopilot（2 分钟摘要 + 3 条英文回复建议）

输出 JSON 报告到 docs/ab_local_llm_qwen25_15b.json。
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import config  # noqa: E402
from app.context_memory import DialogueMemory  # noqa: E402
from app.glossary import GlossaryStore  # noqa: E402
from app.meeting_copilot import MeetingCopilot  # noqa: E402
from app.mt_llm import LocalLlamaTranslator  # noqa: E402
from app.translate import Translator  # noqa: E402

_SUITE1 = [
    {"channel": "peer", "src_lang": "en", "src": "We are worried about the P95 latency on the gateway."},
    {"channel": "me", "src_lang": "zh", "src": "它现在大概三百毫秒左右，我们正在优化。"},
    {"channel": "me", "src_lang": "zh", "src": "你刚才说那个整个带太慢了，我们得看尾延迟和 QPS。"},
    {"channel": "peer", "src_lang": "en", "src": "Wait, did the rollout slip to Friday?"},
    {"channel": "me", "src_lang": "zh", "src": "对，先别上生产，等网关压测完再说。"},
    {"channel": "peer", "src_lang": "en", "src": "Let's circle back after standup and share the notes."},
]


def _load_mslt_sample(n_per_dir: int = 6) -> list[dict]:
    manifest = ROOT / "data" / "dialogue_corpus_v2" / "manifest.jsonl"
    if not manifest.is_file():
        return []
    zh_en, en_zh = [], []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        d = str(row.get("direction") or row.get("dir") or "")
        src = str(row.get("src_ref") or row.get("src") or "").strip()
        ref = str(row.get("tgt_ref") or row.get("ref") or "").strip()
        if not src or len(src) < 6:
            continue
        if d in ("zh_en", "zh-en") and len(zh_en) < n_per_dir:
            zh_en.append({"dir": "zh-en", "src_lang": "zh", "src": src, "ref": ref})
        elif d in ("en_zh", "en-zh") and len(en_zh) < n_per_dir:
            en_zh.append({"dir": "en-zh", "src_lang": "en", "src": src, "ref": ref})
        if len(zh_en) >= n_per_dir and len(en_zh) >= n_per_dir:
            break
    return zh_en + en_zh


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((len(s) - 1) * p))))
    return round(s[idx], 1)


def _run_one_model(gguf: Path, tr_ct2: Translator, mslt: list[dict]) -> dict:
    mem_llm = DialogueMemory(max_turns=5)
    gs = GlossaryStore(ROOT / "cache" / "_bench_glossary.json")
    gs.path.unlink(missing_ok=True)
    gs.reload()
    gs.add("尾延迟", "tail latency", lang="zh-en")
    gs.add("QPS", "QPS", lang="any")
    gs.add("网关", "API gateway", lang="zh-en")
    gs.add("压测", "load testing", lang="zh-en")

    print(f"\n================ {gguf.name} ================", flush=True)
    t_load0 = time.perf_counter()
    llm = LocalLlamaTranslator(gguf, n_threads=6, n_ctx=2048)
    try:
        llm._ensure_loaded()
        llm_load_sec = round(time.perf_counter() - t_load0, 2)
        tr_llm = Translator(engine="llm", memory=mem_llm, glossary=gs, llm_client=llm)

        # 预热一次
        _ = tr_llm.translate("你好", src_lang="zh", record_memory=False)

        suite1_rows = []
        for c in _SUITE1:
            r_ct2 = tr_ct2.translate(c["src"], src_lang=c["src_lang"], channel=c["channel"], record_memory=False)
            r_llm = tr_llm.translate(c["src"], src_lang=c["src_lang"], channel=c["channel"])
            row = {
                "channel": c["channel"],
                "src_lang": c["src_lang"],
                "src": c["src"],
                "ct2": r_ct2.text,
                "ct2_ms": round(r_ct2.ms, 1),
                "llm": r_llm.text,
                "llm_ms": round(r_llm.ms, 1),
                "llm_fallback": r_llm.fallback_used,
            }
            suite1_rows.append(row)
            print(f"[S1] {c['src']}\n  LLM ({row['llm_ms']:>6.1f}ms): {row['llm']}", flush=True)

        suite2_rows = []
        for c in mslt:
            r_ct2 = tr_ct2.translate(c["src"], src_lang=c["src_lang"], record_memory=False)
            r_llm = tr_llm.translate(c["src"], src_lang=c["src_lang"], record_memory=False)
            row = {
                "dir": c["dir"],
                "src": c["src"],
                "ref": c["ref"],
                "ct2": r_ct2.text,
                "ct2_ms": round(r_ct2.ms, 1),
                "llm": r_llm.text,
                "llm_ms": round(r_llm.ms, 1),
                "llm_fallback": r_llm.fallback_used,
            }
            suite2_rows.append(row)
            print(f"[S2 {c['dir']}] ({row['llm_ms']:>6.1f}ms): {row['llm']}", flush=True)

        copilot = MeetingCopilot(mem_llm, gs, llm_client=llm)
        t_s = time.perf_counter()
        summary = copilot.summarize_recent(window_sec=600.0)
        sum_ms = round((time.perf_counter() - t_s) * 1000.0, 1)
        t_r = time.perf_counter()
        replies = copilot.suggest_replies(3)
        rep_ms = round((time.perf_counter() - t_r) * 1000.0, 1)
        print(f"[COPILOT SUMMARY {sum_ms}ms used_llm={summary['used_llm']}]: {summary['summary']}", flush=True)
        print(f"[COPILOT REPLIES {rep_ms}ms used_llm={replies['used_llm']}]: {json.dumps(replies['replies'], ensure_ascii=False)}", flush=True)

        all_ct2_ms = [r["ct2_ms"] for r in suite1_rows + suite2_rows]
        all_llm_ms = [r["llm_ms"] for r in suite1_rows + suite2_rows]
        return {
            "model": gguf.name,
            "runtime": "llama-server.exe b13810 (win-cpu-x64, no-think, kv-prefix)",
            "llm_load_sec": llm_load_sec,
            "latency": {
                "ct2_p50_ms": _pct(all_ct2_ms, 0.5),
                "ct2_p90_ms": _pct(all_ct2_ms, 0.9),
                "ct2_mean_ms": round(statistics.mean(all_ct2_ms), 1) if all_ct2_ms else 0.0,
                "llm_p50_ms": _pct(all_llm_ms, 0.5),
                "llm_p90_ms": _pct(all_llm_ms, 0.9),
                "llm_mean_ms": round(statistics.mean(all_llm_ms), 1) if all_llm_ms else 0.0,
                "copilot_summary_ms": sum_ms,
                "copilot_replies_ms": rep_ms,
            },
            "suite1_context_glossary": suite1_rows,
            "suite2_mslt": suite2_rows,
            "suite3_copilot": {"summary": summary, "replies": replies},
        }
    finally:
        llm.close()


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--models", type=str, default="", help="逗号分隔 GGUF 文件名或路径；空=默认模型")
    ap.add_argument("--out", type=str, default="", help="输出 JSON 路径")
    args = ap.parse_args()

    if args.models.strip():
        targets = []
        for item in args.models.split(","):
            p = Path(item.strip())
            if not p.is_file():
                p = config.MODELS_DIR / "llm" / item.strip()
            if not p.is_file():
                print(f"ERROR: 缺少本地模型 {p}", file=sys.stderr)
                return 2
            targets.append(p)
    else:
        gguf = Path(config.MT_LOCAL_GGUF_PATH)
        if not gguf.is_file():
            print(f"ERROR: 缺少本地模型 {gguf}", file=sys.stderr)
            return 2
        targets = [gguf]

    tr_ct2 = Translator(engine="ct2", memory=DialogueMemory(max_turns=5), glossary=None)
    _ = tr_ct2.translate("你好", src_lang="zh", record_memory=False)
    mslt = _load_mslt_sample(6)

    if len(targets) == 1:
        report = _run_one_model(targets[0], tr_ct2, mslt)
        out_p = Path(args.out) if args.out else (ROOT / "docs" / "ab_local_llm_qwen25_15b.json")
    else:
        report = {
            "models": {p.name: _run_one_model(p, tr_ct2, mslt) for p in targets},
        }
        out_p = Path(args.out) if args.out else (ROOT / "docs" / "ab_local_llm_qwen35.json")

    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[bench] 报告已写入 -> {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
