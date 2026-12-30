"""离线 A/B 对比脚本：CT2 Opus-MT vs Context-Aware LLM / Hybrid。

用法:
  .venv\\Scripts\\python.exe scripts\\ab_mt_ct2_vs_llm.py --out docs\\ab_mt_ct2_vs_llm.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.context_memory import DialogueMemory  # noqa: E402
from app.glossary import GlossaryStore  # noqa: E402
from app.translate import Translator  # noqa: E402

_CASES = [
    {"channel": "peer", "src_lang": "en", "src": "We are worried about the P95 latency on the gateway."},
    {"channel": "me", "src_lang": "zh", "src": "它现在大概在三百毫秒左右，我们正在优化。"},
    {"channel": "me", "src_lang": "zh", "src": "请把 QPS 和尾延迟数据发我一份。"},
    {"channel": "peer", "src_lang": "en", "src": "Can we push the rollout until after the code freeze?"},
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default="")
    ap.add_argument("--engines", type=str, default="ct2,hybrid")
    args = ap.parse_args()

    engines = [e.strip() for e in args.engines.split(",") if e.strip()]
    results: dict[str, list[dict]] = {}

    for eng in engines:
        mem = DialogueMemory(max_turns=5)
        gs = GlossaryStore()
        tr = Translator(engine=eng, memory=mem, glossary=gs)
        rows = []
        for c in _CASES:
            t0 = time.perf_counter()
            r = tr.translate(c["src"], src_lang=c["src_lang"], channel=c["channel"])
            wall = (time.perf_counter() - t0) * 1000.0
            rows.append(
                {
                    "src": c["src"],
                    "tgt": r.text,
                    "draft": r.draft_text,
                    "engine": r.engine,
                    "fallback_used": r.fallback_used,
                    "ms": round(wall, 1),
                }
            )
            print(f"[{eng} {wall:.0f}ms fb={r.fallback_used}] {c['src']} => {r.text}")
        results[eng] = rows

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"saved -> {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
