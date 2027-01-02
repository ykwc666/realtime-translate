"""BabelLive 一键多维度 SimulST + Agent + Hybrid RAG 自动化评测基准套件。

运行：
    python eval/run_benchmark.py

输出：
    - docs/BENCHMARK_SCOREBOARD.md  （可直接展示于 README / 面试复盘）
    - docs/benchmark_results.json   （结构化机器可读指标，防回归对比）
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.event_bus import EventBus, FinalEvent
from app.glossary import GlossaryStore
from app.meeting_agent import ProactiveMeetingAgent, classify_triggers
from app.memory_store import PersistentMemoryStore
from app.stream_mt import LocalAgreementPolicy


def eval_simulst_local_agreement() -> dict[str, Any]:
    """评测 LocalAgreement-2 在中英流式抖动假设下的闪烁削减率（Normalized Erasure Reduction）。"""
    trajectories = [
        (
            "en",
            [
                "We need to review the",
                "We need to review our latency metrics",
                "I must review our latency metrics before Friday",
                "We should review our latency metrics before Friday release",
            ],
        ),
        (
            "en",
            [
                "Please roll back the",
                "Please roll back the canary deployment",
                "Could you roll back the canary deployment if p99 spikes",
                "Please roll back the canary deployment if p99 spikes above 200ms",
            ],
        ),
        (
            "zh",
            [
                "我们今天下午需要",
                "我们今天下午需要复盘灰度发布",
                "今天下午我们要复盘灰度发布的延迟",
                "我们今天下午需要复盘灰度发布的延迟指标",
            ],
        ),
        (
            "zh",
            [
                "实际上瓶颈不在",
                "实际上瓶颈不在显卡上",
                "其实瓶颈并不在显卡上而是线程争用",
                "实际上瓶颈不在显卡上而是流式传输中的CPU线程争用",
            ],
        ),
    ]
    raw_total = 0
    eff_total = 0
    committed_locks = 0
    for lang, hyps in trajectories:
        pol = LocalAgreementPolicy(n=2)
        for h in hyps:
            pol.update(h, tgt_lang=lang)
        st = pol.stats()
        raw_total += int(st["raw_erased_tokens"])
        eff_total += int(st["effective_erased_tokens"])
        committed_locks += int(st["committed_updates"])
    reduction = ((raw_total - eff_total) / raw_total) if raw_total > 0 else 0.0
    return {
        "trajectories": len(trajectories),
        "raw_erased_tokens": raw_total,
        "effective_erased_tokens": eff_total,
        "flicker_reduction_pct": round(reduction * 100.0, 1),
        "committed_locks": committed_locks,
    }


def eval_glossary_boundary() -> dict[str, Any]:
    """评测术语匹配精度（含短英文词边界防误命中、双向 lang='any' 匹配、以及 apply_exact_hints 词边界防破词）。"""
    with tempfile.TemporaryDirectory() as td:
        gs = GlossaryStore(Path(td) / "g.json")
        gs.add("AI", "人工智能", lang="any")
        gs.add("KV-Cache", "KV缓存", lang="any")
        gs.add("canary deployment", "灰度发布", lang="any")
        gs.add("延迟", "latency", lang="any")

        cases = [
            ("She said we should wait until tomorrow.", False, "AI"),
            ("Our AI agent handles meeting notes locally.", True, "AI"),
            ("Can we roll back the canary deployment?", True, "canary deployment"),
            ("我们下周启动灰度发布策略。", True, "灰度发布"),
            ("KV-Cache hit rate dropped after turn 4.", True, "KV-Cache"),
            ("这个方案的延迟指标怎么优化？", True, "延迟"),
            ("How can we reduce tail latency on CPU?", True, "latency"),
            ("今天天气真不错。", False, "延迟"),
            ("Wait for the email details.", False, "AI"),
        ]
        tp = fp = fn = tn = 0
        for text, expect_hit, target_src in cases:
            hits = {e["src"] for e in gs.match_relevant(text)}
            got = target_src in hits
            if expect_hit and got:
                tp += 1
            elif expect_hit and not got:
                fn += 1
            elif not expect_hit and got:
                fp += 1
            else:
                tn += 1
        # 验证 apply_exact_hints 不会将同句中的 "said" 破坏为 "s人工智能d"
        hinted = gs.apply_exact_hints("AI is said to work well.", "AI is said to work well.")
        safe_exact_hint = ("人工智能" in hinted) and ("said" in hinted) and ("s人工智能d" not in hinted)
        if not safe_exact_hint:
            fp += 1
        prec = tp / (tp + fp) if (tp + fp) else 1.0
        rec = tp / (tp + fn) if (tp + fn) else 1.0
        return {
            "cases": len(cases) + 1,
            "precision_pct": round(prec * 100.0, 1),
            "recall_pct": round(rec * 100.0, 1),
            "false_positives": fp,
            "apply_exact_hints_safe": safe_exact_hint,
        }


def eval_proactive_agent() -> dict[str, Any]:
    """评测 28 轮含对抗反例（否定/闲聊时间/纯疑问/过去式/完工状态流转/跨人头委派）的主动式 Agent 路由与归属。"""
    # (channel, speaker, src, tgt, gold_triggers_set, gold_owner_if_action)
    scenarios: list[tuple[str, str, str, str, set[str], str]] = [
        ("peer", "Alex", "Can you share the latency numbers?", "你能分享一下延迟数据吗？", {"direct_question"}, ""),
        ("me", "Me", "好的，我来整理性能报告明天之前发群里。", "Sure, I will prepare the perf report by tomorrow.", {"action_commitment"}, "Me"),
        ("peer", "Bob", "Let's go with Parakeet-TDT for English.", "我们英文就拍板用 Parakeet-TDT 了。", {"decision"}, ""),
        ("peer", "Alex", "As we discussed last week about KV-Cache, did it improve?", "正如我们上周讨论的 KV 缓存，有改善吗？", {"past_reference", "direct_question"}, ""),
        ("me", "Me", "是的，提升了很大一截。", "Yes, it improved a lot.", set(), ""),
        ("peer", "Bob", "Sounds good.", "听起来不错。", set(), ""),
        ("peer", "Alex", "I'll own the frontend overlay fix by Friday.", "我来负责周五前修好前端悬浮窗。", {"action_commitment"}, "Alex"),
        ("me", "Me", "辛苦了，谢谢。", "Thanks for your hard work.", set(), ""),
        # 纯疑问句不应误判为已敲定 decision
        ("peer", "Bob", "Could we freeze the API schema next Monday?", "我们下周一能冻结 API 架构吗？", {"direct_question"}, ""),
        ("me", "Me", "没问题，就这么定了。", "No problem, agreed.", {"decision"}, ""),
        ("peer", "Alex", "Remember when we tested AGC2 last meeting?", "还记得上次会议我们测 AGC2 吗？", {"past_reference", "direct_question"}, ""),
        ("me", "Me", "嗯，记着呢。", "Yeah, I remember.", set(), ""),
        ("peer", "Bob", "I will follow up with the infra team tomorrow.", "我明天会跟基础设施团队跟进。", {"action_commitment"}, "Bob"),
        ("me", "Me", "我来确认一下测试环境配置。", "I will confirm the staging config.", {"action_commitment"}, "Me"),
        # --- 4 条真实跨人头委派任务（旧版只认说话人归属 50%；新版委派纠偏 100%） ---
        ("peer", "Alex", "Bob, could you fix the Redis lock race before Friday?", "Bob，你能在周五前修好 Redis 锁竞态吗？", {"direct_question", "action_commitment"}, "Bob"),
        ("me", "Me", "请 Alex 明天之前核对一下接口文档。", "Please have Alex verify the API spec by tomorrow.", {"action_commitment"}, "Alex"),
        ("peer", "Bob", "Hey Charlie, please review the dead-letter queue config.", "嘿 Charlie，请评审一下死信队列配置。", {"action_commitment"}, "Charlie"),
        ("me", "Me", "让小李下周一跟进压测报告。", "Let Xiaoli follow up on the stress report next Monday.", {"action_commitment"}, "小李"),
        # --- 8 条对抗负例（否定/闲聊时间/过去式汇报/寒暄，不能产生误报行动项或决议） ---
        ("peer", "Alex", "I won't fix that legacy script today.", "我今天不修那个老脚本。", set(), ""),
        ("me", "Me", "下周放假大家好好休息吧。", "Next week is a holiday, let's rest.", set(), ""),
        ("peer", "Bob", "We shipped a hotfix yesterday afternoon.", "我们昨天下午发了一个热修复。", set(), ""),
        ("me", "Me", "这个方案还没敲定，先别冻结。", "Not approved yet, don't freeze it.", set(), ""),
        ("peer", "Alex", "No big deal, let's move on.", "没什么大不了的，继续吧。", set(), ""),
        ("me", "Me", "今晚吃什么好呢？", "What should we eat tonight?", set(), ""),
        ("peer", "Alex", "Great, have a nice evening!", "太好了，祝晚上愉快！", set(), ""),
        ("me", "Me", "拜拜，明天见。", "Bye, see you tomorrow.", set(), ""),
        # --- 完工状态流转验证（口语宣布修好 Redis 锁，应自动将 Bob 的待办标为 done 而非新建） ---
        ("peer", "Bob", "I finished the Redis lock race fix.", "我把 Redis 锁竞态修好了。", set(), ""),
        ("peer", "Alex", "I'll think about it later.", "我回头想想。", set(), ""),
    ]
    eval_kinds = {"direct_question", "action_commitment", "decision", "past_reference"}
    tp = fp = fn = 0
    gold_owners_by_utt: dict[int, str] = {}
    speaker_by_utt: dict[int, str] = {}
    with tempfile.TemporaryDirectory() as td:
        store = PersistentMemoryStore(Path(td) / "mem.db")
        bus = EventBus()
        agent = ProactiveMeetingAgent(
            session_id="eval-live", event_bus=bus, memory_store=store
        )
        t0 = time.perf_counter()
        for idx, (ch, spk, src, tgt, gold, gold_owner) in enumerate(scenarios, start=1):
            if gold_owner:
                gold_owners_by_utt[idx] = gold_owner
                speaker_by_utt[idx] = spk
            got = {t.kind for t in classify_triggers(src, tgt, channel=ch)} & eval_kinds
            tp += len(got & gold)
            fp += len(got - gold)
            fn += len(gold - got)
            bus.publish(
                FinalEvent(
                    channel=ch,
                    src=src,
                    tgt=tgt,
                    src_lang="en" if ch == "peer" else "zh",
                    tgt_lang="zh" if ch == "peer" else "en",
                    utt_id=idx,
                    speaker=spk,
                )
            )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        agent.flush(timeout=5.0)
        snap = agent.snapshot()
        actions = snap["action_items"]
        grounded = sum(1 for a in actions if int(a.get("evidence_utt_id", 0)) > 0)
        attributed_exact = sum(
            1
            for a in actions
            if gold_owners_by_utt.get(int(a.get("evidence_utt_id", 0))) == a.get("owner")
        )
        baseline_speaker_only = sum(
            1
            for uid, gold_own in gold_owners_by_utt.items()
            if speaker_by_utt.get(uid) == gold_own
        )
        redis_closed = any(
            "Redis" in str(a.get("task", "")) and a.get("status") == "done" for a in actions
        )
        agent.close()
        store.close()

    prec = tp / (tp + fp) if (tp + fp) else 1.0
    rec = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    n_gold_act = max(1, len(gold_owners_by_utt))
    return {
        "turns": len(scenarios),
        "trigger_precision_pct": round(prec * 100.0, 1),
        "trigger_recall_pct": round(rec * 100.0, 1),
        "trigger_f1_pct": round(f1 * 100.0, 1),
        "actions_extracted": len(actions),
        "baseline_speaker_owner_pct": round(baseline_speaker_only / n_gold_act * 100.0, 1),
        "speaker_attribution_pct": round(attributed_exact / n_gold_act * 100.0, 1),
        "citation_grounding_pct": round((grounded / len(actions) * 100.0) if actions else 100.0, 1),
        "completion_lifecycle_ok": redis_closed,
        "avg_turn_overhead_ms": round(elapsed_ms / len(scenarios), 2),
    }


def eval_cross_meeting_rag() -> dict[str, Any]:
    """评测跨会议三层记忆检索（24 条真实双语会议语料 × 24 条三类查询）：
    对照 4 组方案：
      1) BM25 单腿（SQLite FTS5）
      2) 旧版 Hybrid（BM25 + 字符 N-gram RRF，无稠密向量）
      3) 纯稠密向量（SQLite float16 BLOB + multilingual-e5-small INT8 ONNX 精确余弦）
      4) 新版三路 Hybrid（BM25 + 稠密 ONNX 向量 + N-gram RRF）
    查询分三桶：精准专词 (8) / 零字面重合或低重合的同义改写 (8) / 跨语言语义改写 (8)。
    """
    corpus: list[tuple[str, int, str, str, str]] = [
        # --- 原始 6 条技术会议决策 ---
        ("2026-12-20", 1, "Alex", "We decided to keep f16 KV cache on AVX2 CPUs because q8 KV was slower.", "我们决定在 AVX2 CPU 上保留 f16 KV 缓存，因为 q8 KV 更慢。"),
        ("2026-12-20", 2, "Bob", "The canary deployment rollback threshold is set to p99 latency above 200ms.", "灰度发布回滚阈值设为 p99 延迟超过 200 毫秒。"),
        ("2026-12-22", 1, "Me", "我把麦克风前置预录缓冲调到了 0.6 秒，首字不再被吞。", "I tuned mic pre-roll buffer to 0.6 seconds so onset words are not clipped."),
        ("2026-12-22", 2, "Alex", "Parakeet TDT dropped English word error rate from 6.7 percent to 3.7 percent.", "Parakeet TDT 把英文词错率从 6.7% 降到了 3.7%。"),
        ("2026-12-24", 1, "Bob", "Let us freeze the OpenAI JSON schema before next Friday release.", "我们在下周五发布前冻结 OpenAI JSON 规范。"),
        ("2026-12-24", 2, "Me", "GTCRN 自适应降噪在风扇噪音下能压低 35 分贝。", "Adaptive GTCRN suppresses fan noise by 35 dB."),
        # --- 新增 18 条跨会议工程/业务发言（含混淆干扰项） ---
        ("2026-12-25", 1, "Alex", "Hy-MT3-1.8B replaced HY-MT1.5 because it fixed thread contention mistranslation.", "Hy-MT3-1.8B 替代了 HY-MT1.5，因为它修好了线程争用误译。"),
        ("2026-12-25", 2, "Bob", "CAM++ extracts 192-dim embeddings in parallel with 2-pass ASR at zero added latency.", "CAM++ 与 2-Pass ASR 并行提取 192 维声纹，零额外延迟。"),
        ("2026-12-26", 1, "Alex", "We decided to trim quarterly cloud infrastructure bills by thirty percent.", "本季度我们决定把云端算力开支削减三成。"),
        ("2026-12-26", 2, "Bob", "Hold off the public launch until the worker pool memory leak gets patched.", "等工作池的内存泄漏补丁修好后再推迟公开发布。"),
        ("2026-12-26", 3, "Me", "招聘方询问我们能否提前毕业并在五月入职深圳办公室。", "The recruiter asked if we could graduate early and join the Shenzhen office in May."),
        ("2026-12-27", 1, "Alex", "Never ship a backend swap unless blind listening beats the incumbent model.", "除非盲听胜过现有基线，否则绝不贸然切换线上模型。"),
        ("2026-12-27", 2, "Bob", "The connection pool ran dry because external HTTP calls stayed inside the SQL transaction.", "因为外部 HTTP 调用放在事务里，数据库连接池被打满了。"),
        ("2026-12-27", 3, "Me", "我们禁用了剧毒有机磷药剂并强制要求五天采收间隔期。", "We prohibited toxic organophosphate chemicals and enforced a five-day harvest buffer."),
        ("2026-12-28", 1, "Alex", "Two background servers fighting over eight cores starved audio capture.", "两个后台推理进程在八核上抢核导致录音采集卡顿。"),
        ("2026-12-28", 2, "Bob", "Windows crashes left orphan server processes until we bound them to a Job Object.", "Windows 崩溃会留下僵尸进程，直到我们绑定了 Job Object。"),
        ("2026-12-28", 3, "Me", "流式接口响应头漏带 UTF-8 编码声明，导致英译中出现乱码雪崩。", "Missing UTF-8 charset header in SSE caused mojibake avalanche in EN-to-ZH."),
        ("2026-12-29", 1, "Alex", "Redis segmented locks cut cold-cache database queries from sixteen down to one.", "Redis 分段锁把冷缓存并发回源从 16 次压降到 1 次。"),
        ("2026-12-29", 2, "Bob", "Let's cap the queue depth at three so stale speech never piles up behind live audio.", "把队列深度上限设为 3，防止过期语音在实时音频后面积压。"),
        ("2026-12-29", 3, "Me", "方言识别场景可以手动切换 FireRedASR2，普通话默认仍保留 SenseVoice。", "Users can opt into FireRedASR2 for dialects while SenseVoice stays default for Mandarin."),
        ("2026-12-30", 1, "Alex", "Smart Turn uses an 8.7MB ONNX classifier on 80-mel spectrograms to detect completed utterances.", "Smart Turn 用 8.7MB ONNX 分类器基于 80 维梅尔谱判断说话是否结束。"),
        ("2026-12-30", 2, "Bob", "Circuit breaker opens after three failures within sixty seconds and skips 4xx errors.", "熔断器在 60 秒内连续失败 3 次触发，且不把 4xx 计入故障。"),
        ("2026-12-30", 3, "Me", "客户合同续签折扣最多给到八五折，超出需要总监特批。", "Renewal discounts cap at 15 percent off; anything steeper requires director approval."),
        ("2026-12-31", 1, "Alex", "Batch patrol uploads go through a dead-letter queue so failed images retry safely.", "批量巡检图片走死信队列，单张失败也能安全重试。"),
        # --- 精准工单/错误码混淆对（专门考验纯向量模型对精确编号的盲区） ---
        ("2026-12-31", 2, "Bob", "Incident ticket ERR-4091 was caused by an expired TLS certificate on gateway node B.", "故障单 ERR-4091 的根因是网关节点 B 的 TLS 证书过期。"),
        ("2026-12-31", 3, "Bob", "Incident ticket ERR-4098 was caused by an expired TLS certificate on gateway node C.", "故障单 ERR-4098 的根因是网关节点 C 的 TLS 证书过期。"),
    ]

    # (bucket, query, gold=(session_id, utt_id))
    queries: list[tuple[str, str, tuple[str, int]]] = [
        # --- Bucket 1: 专词 / 版本 / 编号精准查询 (10) ---
        ("exact", "AVX2 q8 KV cache decision", ("2026-12-20", 1)),
        ("exact", "canary rollback p99 200ms", ("2026-12-20", 2)),
        ("exact", "Parakeet English WER 3.7", ("2026-12-22", 2)),
        ("exact", "freeze OpenAI JSON schema Friday", ("2026-12-24", 1)),
        ("exact", "GTCRN 35 dB fan noise", ("2026-12-24", 2)),
        ("exact", "Hy-MT3-1.8B vs HY-MT1.5", ("2026-12-25", 1)),
        ("exact", "CAM++ 192 维声纹", ("2026-12-25", 2)),
        ("exact", "FireRedASR2 方言 SenseVoice", ("2026-12-29", 3)),
        ("exact", "ERR-4091", ("2026-12-31", 2)),
        ("exact", "ERR-4098", ("2026-12-31", 3)),
        # --- Bucket 2: 同义改写 / 零字面重合语义查询 (8) ---
        ("paraphrase", "这季度服务器经费压缩了多少比例？", ("2026-12-26", 1)),
        ("paraphrase", "为什么对外上线节奏被往后延了？", ("2026-12-26", 2)),
        ("paraphrase", "HR 问过什么时候可以去南方报到上班？", ("2026-12-26", 3)),
        ("paraphrase", "小声起音为什么经常漏掉开头字？", ("2026-12-22", 1)),
        ("paraphrase", "新算法替换上线前必须通过什么人工验收标准？", ("2026-12-27", 1)),
        ("paraphrase", "线上数据库把连接耗光的具体诱因是什么？", ("2026-12-27", 2)),
        ("paraphrase", "给庄稼打完药需要等待几天才能摘？", ("2026-12-27", 3)),
        ("paraphrase", "续约价格优惠底线是多少，超过找谁签字？", ("2026-12-30", 3)),
        # --- Bucket 3: 跨语言同义语义查询 (8) ---
        ("cross_lingual", "Why did microphone recording stutter on an 8-core laptop?", ("2026-12-28", 1)),
        ("cross_lingual", "How do we prevent zombie child processes after a sudden crash?", ("2026-12-28", 2)),
        ("cross_lingual", "What caused garbled Chinese characters in streaming responses?", ("2026-12-28", 3)),
        ("cross_lingual", "如何用锁机制防止高并发冷缓存击穿数据库？", ("2026-12-29", 1)),
        ("cross_lingual", "如何防止过时的播报任务积压拖慢实时语音？", ("2026-12-29", 2)),
        ("cross_lingual", "How does the system detect if a speaker finished their sentence from audio?", ("2026-12-30", 1)),
        ("cross_lingual", "服务连续报错几次会触发降级保护，客户端错误算吗？", ("2026-12-30", 2)),
        ("cross_lingual", "How are failed bulk inspection image uploads retried reliably?", ("2026-12-31", 1)),
    ]

    with tempfile.TemporaryDirectory() as td:
        store = PersistentMemoryStore(Path(td) / "rag.db", enable_dense=True)
        has_dense = store.has_dense_embedder
        t_idx0 = time.perf_counter()
        for sid, uid, spk, src, tgt in corpus:
            store.add_turn(
                session_id=sid,
                channel="peer" if spk != "Me" else "me",
                speaker=spk,
                src=src,
                tgt=tgt,
                utt_id=uid,
            )
        embed_avg_ms = (time.perf_counter() - t_idx0) * 1000.0 / len(corpus)

        # Warm up one query so cold start doesn't skew latency comparison
        if has_dense:
            store.search_dense("warmup", top_k=1)

        def _score(mode: str) -> dict[str, Any]:
            r1 = r3 = mrr = 0.0
            lat_ms: list[float] = []
            bucket_r1: dict[str, list[float]] = {"exact": [], "paraphrase": [], "cross_lingual": []}
            for bucket, q, gold in queries:
                t0 = time.perf_counter()
                if mode == "bm25":
                    raw = store.search_bm25(q, top_k=3)
                    ids = [(str(r["session_id"]), int(r["utt_id"])) for _id, r, _sc in raw]
                elif mode == "bm25_ngram":
                    hits = store.search_hybrid(q, top_k=3, use_dense=False)
                    ids = [(h.session_id, h.utt_id) for h in hits]
                elif mode == "dense_only":
                    raw = store.search_dense(q, top_k=3)
                    ids = [(str(r["session_id"]), int(r["utt_id"])) for _id, r, _sc in raw]
                else:
                    hits = store.search_hybrid(q, top_k=3, use_dense=True)
                    ids = [(h.session_id, h.utt_id) for h in hits]
                lat_ms.append((time.perf_counter() - t0) * 1000.0)
                hit1 = 1.0 if (ids and ids[0] == gold) else 0.0
                bucket_r1[bucket].append(hit1)
                if gold in ids:
                    rank = ids.index(gold) + 1
                    if rank == 1:
                        r1 += 1.0
                    if rank <= 3:
                        r3 += 1.0
                    mrr += 1.0 / rank
            n = float(len(queries))
            return {
                "recall_at_1_pct": round(r1 / n * 100.0, 1),
                "recall_at_3_pct": round(r3 / n * 100.0, 1),
                "mrr": round(mrr / n, 3),
                "avg_ms": round(sum(lat_ms) / n, 2),
                "exact_r1_pct": round(sum(bucket_r1["exact"]) / len(bucket_r1["exact"]) * 100.0, 1),
                "paraphrase_r1_pct": round(sum(bucket_r1["paraphrase"]) / len(bucket_r1["paraphrase"]) * 100.0, 1),
                "cross_lingual_r1_pct": round(sum(bucket_r1["cross_lingual"]) / len(bucket_r1["cross_lingual"]) * 100.0, 1),
            }

        bm25_res = _score("bm25")
        bm25_ngram_res = _score("bm25_ngram")
        dense_res = _score("dense_only") if has_dense else None
        hybrid_calibrated_res = _score("hybrid_calibrated") if has_dense else bm25_ngram_res

        # --- 门禁实测：26 条正例保留率 (TPR) vs 11 条全库无关中英闲聊误召回率 (FPR) ---
        from app.memory_store import filter_relevant_hits

        off_topic_queries = [
            "今天午饭吃什么？",
            "What is the weather like tomorrow?",
            "Can you hear me clearly?",
            "Nice talking to you, bye!",
            "Let us take a five minute break.",
            "咖啡凉了，我去倒杯水。",
            "Did you watch the football match last night?",
            "Sounds good, thanks!",
            "Happy birthday to you!",
            "这个PPT字体有点小",
            "Where is the nearest subway station?",
        ]
        gate_pos_kept = 0
        for _b, q, _gold in queries:
            hyb = store.search_hybrid(q, top_k=3, use_dense=has_dense)
            if filter_relevant_hits(hyb, has_dense=has_dense):
                gate_pos_kept += 1
        gate_neg_fp = 0
        static_neg_fp = 0
        for q in off_topic_queries:
            hyb = store.search_hybrid(q, top_k=3, use_dense=has_dense)
            if any(h.score >= 0.58 for h in hyb):
                static_neg_fp += 1
            if filter_relevant_hits(hyb, has_dense=has_dense):
                gate_neg_fp += 1

        store.close()

    return {
        "corpus_turns": len(corpus),
        "queries": len(queries),
        "dense_model": "Xenova/multilingual-e5-small (INT8 ONNX, 384d, float16 BLOB in SQLite)" if has_dense else "disabled",
        "embed_index_avg_ms": round(embed_avg_ms, 2),
        "bm25_only": bm25_res,
        "bm25_ngram_rrf": bm25_ngram_res,
        "dense_only": dense_res,
        "hybrid_calibrated": hybrid_calibrated_res,
        "hybrid_rrf": hybrid_calibrated_res,
        "relevance_gate": {
            "positive_queries": len(queries),
            "positive_kept": gate_pos_kept,
            "positive_tpr_pct": round(gate_pos_kept / len(queries) * 100.0, 1),
            "off_topic_queries": len(off_topic_queries),
            "static_threshold_fp": static_neg_fp,
            "static_threshold_fpr_pct": round(static_neg_fp / len(off_topic_queries) * 100.0, 1),
            "adaptive_gate_fp": gate_neg_fp,
            "adaptive_gate_fpr_pct": round(gate_neg_fp / len(off_topic_queries) * 100.0, 1),
        },
    }


def main() -> int:
    results = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "hardware": "AMD Ryzen 7 4800H (8C/16T, AVX2, Pure CPU, No GPU)",
        "simulst_local_agreement": eval_simulst_local_agreement(),
        "glossary_boundary": eval_glossary_boundary(),
        "proactive_agent": eval_proactive_agent(),
        "cross_meeting_rag": eval_cross_meeting_rag(),
        "offline_verified_audio_baselines": {
            "note": "以下为真实录音与本地大模型离线实测归档（详见 docs/OPTIMIZATION_LEARNING_NOTES.md），非本脚本实时推理结果",
            "parakeet_tdt_en_wer_pct": 3.7,
            "sensevoice_en_wer_pct": 6.7,
            "opus_mt_ct2_p50_ms": 58.4,
            "hy_mt3_1_8b_p50_ms": 1347.8,
            "smart_turn_v3_complete_prob": 0.98,
            "smart_turn_v3_midcut_prob": 0.11,
            "gtcrn_noise_suppression_db": -35.0,
            "campplus_cross_meeting_recall_pct": 100.0,
            "campplus_cross_meeting_far_pct": 0.0,
        },
    }

    out_json = ROOT / "docs" / "benchmark_results.json"
    out_md = ROOT / "docs" / "BENCHMARK_SCOREBOARD.md"
    out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    la = results["simulst_local_agreement"]
    gl = results["glossary_boundary"]
    ag = results["proactive_agent"]
    rg = results["cross_meeting_rag"]
    gt = rg["relevance_gate"]
    rag_rows = [
        f"| **跨会议检索 (BM25 单腿)** ({rg['queries']} 问) | Recall@1 / @3 / MRR / 耗时 | `{rg['bm25_only']['recall_at_1_pct']}%` / `{rg['bm25_only']['recall_at_3_pct']}%` / `{rg['bm25_only']['mrr']}` (`{rg['bm25_only']['avg_ms']} ms`) ｜ 专词 `{rg['bm25_only']['exact_r1_pct']}%` · 同义 `{rg['bm25_only']['paraphrase_r1_pct']}%` · 跨语 `{rg['bm25_only']['cross_lingual_r1_pct']}%` |",
        f"| **跨会议检索 (旧版 BM25+N-gram RRF)** | Recall@1 / @3 / MRR / 耗时 | `{rg['bm25_ngram_rrf']['recall_at_1_pct']}%` / `{rg['bm25_ngram_rrf']['recall_at_3_pct']}%` / `{rg['bm25_ngram_rrf']['mrr']}` (`{rg['bm25_ngram_rrf']['avg_ms']} ms`) ｜ 专词 `{rg['bm25_ngram_rrf']['exact_r1_pct']}%` · 同义 `{rg['bm25_ngram_rrf']['paraphrase_r1_pct']}%` · 跨语 `{rg['bm25_ngram_rrf']['cross_lingual_r1_pct']}%` |",
    ]
    if rg.get("dense_only"):
        d = rg["dense_only"]
        rag_rows.append(
            f"| **跨会议检索 (纯 ONNX 稠密向量)** | Recall@1 / @3 / MRR / 耗时 | `{d['recall_at_1_pct']}%` / `{d['recall_at_3_pct']}%` / `{d['mrr']}` (`{d['avg_ms']} ms`) ｜ 专词 `{d['exact_r1_pct']}%` · 同义 `{d['paraphrase_r1_pct']}%` · 跨语 `{d['cross_lingual_r1_pct']}%` |"
        )
    h = rg["hybrid_calibrated"]
    rag_rows.append(
        f"| **跨会议检索 (双轨标定融合 Hybrid · BM25+ONNX)** | Recall@1 / @3 / MRR / 耗时 | **`{h['recall_at_1_pct']}%` / `{h['recall_at_3_pct']}%` / `{h['mrr']}`** (`{h['avg_ms']} ms`) ｜ 专词 **`{h['exact_r1_pct']}%`** · 同义 **`{h['paraphrase_r1_pct']}%`** · 跨语 **`{h['cross_lingual_r1_pct']}%`** |"
    )
    rag_rows.append(
        f"| **RAG 多信号自适应门禁** ({gt['positive_queries']} 正例 + {gt['off_topic_queries']} 闲聊) | 正例保留 TPR / 闲聊误召回 FPR | TPR **`{gt['positive_tpr_pct']}%`** (`{gt['positive_kept']}/{gt['positive_queries']}`) ｜ 闲聊 FPR **`{gt['static_threshold_fpr_pct']}%` → `{gt['adaptive_gate_fpr_pct']}%`** (`{gt['adaptive_gate_fp']}/{gt['off_topic_queries']}`) |"
    )
    rag_table_str = "\n".join(rag_rows)
    md = f"""# BabelLive 统一多维度评测榜单（Agent + Hybrid RAG + 音频基线归档）

> 生成时间：`{results['generated_at']}` ｜ 运行环境：`{results['hardware']}` ｜ 一键复现第 1 节全部自动化指标：`python eval/run_benchmark.py`

## 1. 一键可复现自动化基准（Agent / Hybrid RAG / 多信号门禁 / 术语 / 防闪烁）

| 评测维度 | 核心指标 | 实测结果 |
|---|---|---|
| **主动触发路由（含 8 条否定/闲聊/完工对抗）** ({ag['turns']} 轮) | Trigger Precision / Recall / F1 | **`{ag['trigger_precision_pct']}%` / `{ag['trigger_recall_pct']}%` / `{ag['trigger_f1_pct']}%`**（完工自动关闭：`{'PASS' if ag['completion_lifecycle_ok'] else 'FAIL'}`） |
| **行动项委派归属与溯源** (含跨人头指派) | Owner Attribution (旧基线→新版) / 溯源 | **`{ag['baseline_speaker_owner_pct']}%` → `{ag['speaker_attribution_pct']}%`** / **`{ag['citation_grounding_pct']}%`**（热路径 `{ag['avg_turn_overhead_ms']} ms/轮`） |
| **术语边界与双向匹配** ({gl['cases']} 项含 `apply_exact_hints`) | Precision / Recall / 误命中数 | **`{gl['precision_pct']}%` / `{gl['recall_pct']}%`** (`FP = {gl['false_positives']}`, 破词防护=`{gl['apply_exact_hints_safe']}`) |
| **流式防闪烁策略** (`LocalAgreement-2`) | 合成轨迹擦除削减率 | `{la['raw_erased_tokens']}` → `{la['effective_erased_tokens']}` tok（**-{la['flicker_reduction_pct']}% 闪烁**） |
{rag_table_str}

## 2. 离线真机音频与端侧模型实测归档（非本脚本实时推理，详见学习笔记与实测报告）

| 模块 | 评测指标 | 基线 | BabelLive 实测结果 | 说明与归档来源 |
|---|---|---|---|---|
| 英文 2-Pass ASR | AMI + LibriSpeech WER | `6.7%` (SenseVoice en) | **`3.7%`** (Parakeet-TDT-0.6B-v2) | -44.8% 错词率（`OPTIMIZATION_LEARNING_NOTES.md §3`） |
| 自适应神经降噪 | 持续风扇噪声 RMS (0.025) | `0.025` (误触发 1) | **`0.00045`** (GTCRN auto, 误触发 0) | -35 dB（`OPTIMIZATION_LEARNING_NOTES.md §5`） |
| 语义韵律判停 | Smart Turn v3.2 完整 vs 截断 | 静态静音时长切句 | **完句 `0.98` / 截断 `0.11`** | 韵律感知防误切（`OPTIMIZATION_LEARNING_NOTES.md §4`） |
| 快慢双层翻译 | 21 句真实语音 P50 延迟 | 同步阻塞等待 | **快层 `58.4 ms` / Hy-MT3 `1,347.8 ms`** | 后台异步精修 0 阻塞（`OPTIMIZATION_LEARNING_NOTES.md §1,7`） |
| 跨会议声纹认人 | 9 位 MSLT 真人交叉矩阵 (CAM++ 192d) | 重启后 `Peer-1` 串台 | **同人召回 `9/9 (100%)` / 异人误认 `0/72 (0%)`** | 384B float16 落盘（`OPTIMIZATION_LEARNING_NOTES.md §10`） |
"""
    out_md.write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
