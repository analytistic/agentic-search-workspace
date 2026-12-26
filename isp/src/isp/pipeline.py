"""多轮冻结索引持续学习编排器（BrowseComp-Plus）。

每轮流程：
  Round r:
    1. 用当前 query 编码器 + 冻结文档索引做 agent rollout / eval（可选独立训练切分与评测切分）
    2. 从轨迹按搜索组挖掘正负样本（可选 LRAT post-browse 推理过滤与长度加权、历史回放 buffer）
    3. 冻结文档索引，仅微调 query 侧编码器（doc_from_index=True）并落盘到 round_r/model/
    4. 汇总全部轮次指标到 rounds_summary.json 与 comparison.md

用法：
    python -m isp.pipeline --rounds 3 --limit 64 --out runs/multi_round_frozen
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import time
from types import SimpleNamespace
from typing import Optional

import torch

from .envfile import env, load_env
from .eval import (
    load_qrels,
    load_queries,
    resolve_glob,
    resolve_path,
    run_eval,
    write_report,
)
from .finetune import finetune_epoch, freeze_below, save_model
from .retriever import FlatRetriever
from .retriever_bench import evaluate_retriever
from .training import (
    QuerySample,
    apply_length_weights,
    filter_samples_by_reasoning,
    samples_from_eval,
    save_samples,
    summarize_samples,
)

logger = logging.getLogger(__name__)


def _write_eval_outputs(out_dir: str, result: dict) -> None:
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "trajectories.jsonl"), "w", encoding="utf-8") as f:
        for rec in result["records"]:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(result["summary"], f, ensure_ascii=False, indent=2)
    write_report(result["summary"], os.path.join(out_dir, "report.md"))


def format_rounds_markdown(rounds: list[dict]) -> str:
    lines = [
        "# Multi-Round Frozen-Index Continual Learning Summary",
        "",
        "| Round | Model | EM | Contains Gold | Ev Recall (Macro) | Ev Recall (Browsed) | Gold Recall | Neg Recall | First nDCG@10 | Ret-Only Ev R@10 | Avg Turns | Samples | Train Loss |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def pct(v: Optional[float]) -> str:
        return "—" if v is None else f"{v * 100:.2f}%"

    def num(v: Optional[float], digits: int = 4) -> str:
        return "—" if v is None else f"{v:.{digits}f}"

    for r in rounds:
        s = r["eval"]
        ret = s.get("retrieval", {})
        rb = r.get("retriever_only") or {}
        tr = r.get("train") or {}
        lines.append(
            f"| {r['round']} "
            f"| {os.path.basename(r['model_path'].rstrip('/'))} "
            f"| {pct(s.get('em'))} "
            f"| {pct(s.get('contains_gold'))} "
            f"| {pct(ret.get('evidence_recall_macro'))} "
            f"| {pct(ret.get('evidence_recall_browsed'))} "
            f"| {pct(ret.get('gold_recall'))} "
            f"| {pct(ret.get('negative_recall'))} "
            f"| {num(ret.get('first_search_ndcg10'))} "
            f"| {pct(rb.get('evidence_recall@10'))} "
            f"| {num(s.get('avg_turns'), 2)} "
            f"| {r.get('samples_stats', {}).get('n', 0)} "
            f"| {num(tr.get('loss'))} |"
        )
    return "\n".join(lines) + "\n"


async def run_pipeline(args) -> list[dict]:
    os.makedirs(args.out, exist_ok=True)
    index_glob = resolve_glob(args.index_glob)
    corpus_path = resolve_path(args.corpus_path) if args.corpus_path else None
    current_model = resolve_path(args.model_path)

    eval_rows = load_queries(args.queries, limit=args.eval_limit, offset=args.eval_offset)
    qrels = {
        "evidence": load_qrels(os.path.join(args.qrels_dir, "qrels_evidence.txt")),
        "gold": load_qrels(os.path.join(args.qrels_dir, "qrels_gold.txt")),
        "negative": load_qrels(os.path.join(args.qrels_dir, "qrels_negative.txt")),
    }

    replay_buffer: list[QuerySample] = []
    history: list[dict] = []

    for rnd in range(args.rounds + 1):
        round_dir = os.path.join(args.out, f"round_{rnd:02d}")
        os.makedirs(round_dir, exist_ok=True)
        t0 = time.time()
        logger.info("========== Round %d / %d (model=%s) ==========", rnd, args.rounds, current_model)

        retriever = FlatRetriever(
            index_glob=index_glob,
            corpus_path=corpus_path,
            model_path=current_model,
            device=args.device,
            preview_tokens=args.preview_tokens,
        )

        # 1. 免 LLM 纯检索快速诊断
        ret_only = evaluate_retriever(retriever, eval_rows, qrels, batch_size=16)

        # 2. Eval 切分评测
        eval_dir = os.path.join(round_dir, "eval")
        eval_args = SimpleNamespace(
            queries=args.queries,
            qrels_dir=args.qrels_dir,
            limit=args.eval_limit,
            offset=args.eval_offset,
            batch_size=args.batch_size,
            workers=args.workers,
            out=eval_dir,
            max_turns=args.max_turns,
            max_concurrency=args.max_concurrency,
            topk=args.topk,
            preview_tokens=args.preview_tokens,
            retriever_url=None,
            serve_port=0,
            index_glob=index_glob,
            corpus_path=corpus_path,
            model_path=current_model,
            device=args.device,
            llm_kind=args.llm_kind,
            llm_base_url=args.llm_base_url,
            llm_model=args.llm_model,
            llm_api_key=args.llm_api_key,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            resume=args.resume,
        )
        eval_result = await run_eval(eval_args, retriever=retriever)
        _write_eval_outputs(eval_dir, eval_result)

        round_record: dict = {
            "round": rnd,
            "model_path": current_model,
            "retriever_only": ret_only,
            "eval": eval_result["summary"],
            "samples_stats": {},
            "train": None,
        }

        # 最后一轮只做评测，不再微调
        if rnd < args.rounds:
            # 3. 决定用来挖样本的轨迹来源：独立 train 切分，或直接用本轮 eval 轨迹（在线持续学习）
            if args.train_limit > 0:
                train_dir = os.path.join(round_dir, "train_rollout")
                train_args = SimpleNamespace(
                    **{
                        **vars(eval_args),
                        "limit": args.train_limit,
                        "offset": args.train_offset + (rnd * args.train_limit if args.stream_train else 0),
                        "out": train_dir,
                    }
                )
                train_rollout = await run_eval(train_args, retriever=retriever)
                _write_eval_outputs(train_dir, train_rollout)
                traj_source = os.path.join(train_dir, "trajectories.jsonl")
            else:
                traj_source = os.path.join(eval_dir, "trajectories.jsonl")

            new_samples = samples_from_eval(traj_source)
            if args.min_reasoning_chars > 0:
                new_samples = filter_samples_by_reasoning(new_samples, min_chars=args.min_reasoning_chars)
            if args.length_weight:
                new_samples = apply_length_weights(new_samples)

            if args.replay:
                replay_buffer.extend(new_samples)
                train_samples = list(replay_buffer)
            else:
                train_samples = new_samples

            save_samples(train_samples, os.path.join(round_dir, "samples.jsonl"))
            round_record["samples_stats"] = {
                "new": len(new_samples),
                **summarize_samples(train_samples),
            }

            if train_samples:
                if args.freeze_below > 0:
                    freeze_below(retriever._model, args.freeze_below)
                train_stats: dict = {}
                for ep in range(1, args.epochs + 1):
                    train_stats = finetune_epoch(
                        train_samples,
                        retriever,
                        lr=args.lr,
                        weight_decay=args.weight_decay,
                        batch_size=args.train_batch_size,
                        micro_batch=args.micro_batch,
                        tau=args.tau,
                        doc_from_index=True,
                    )
                    logger.info("Round %d epoch %d/%d: %s", rnd, ep, args.epochs, train_stats)
                next_model = os.path.join(round_dir, "model")
                save_model(retriever, next_model)
                round_record["train"] = train_stats
                current_model = next_model
            else:
                logger.warning("Round %d 未挖到有效训练样本，保持上一轮模型不变", rnd)

        round_record["elapsed_sec"] = round(time.time() - t0, 1)
        history.append(round_record)

        with open(os.path.join(args.out, "rounds_summary.json"), "w", encoding="utf-8") as f:
            json.dump(history, f, ensure_ascii=False, indent=2)
        with open(os.path.join(args.out, "comparison.md"), "w", encoding="utf-8") as f:
            f.write(format_rounds_markdown(history))

        del retriever
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    return history


def main() -> None:
    load_env()
    ap = argparse.ArgumentParser(description="多轮冻结索引持续学习编排器")
    ap.add_argument("--rounds", type=int, default=3, help="训练轮数（会额外跑 Round 0 base 与最后一轮 eval）")
    ap.add_argument("--out", default="runs/multi_round_frozen")
    ap.add_argument("--queries", default=env("ISP_QUERIES", "data/browsecomp_plus/processed/queries.jsonl"))
    ap.add_argument("--qrels-dir", default=env("ISP_QRELS_DIR", "data/browsecomp_plus/processed"))
    ap.add_argument("--eval-offset", type=int, default=0)
    ap.add_argument("--eval-limit", type=int, default=64)
    ap.add_argument("--train-offset", type=int, default=64)
    ap.add_argument("--train-limit", type=int, default=0, help=">0 时单独跑训练切分；0 时直接用 eval 轨迹在线学习")
    ap.add_argument("--stream-train", action="store_true", help="每轮顺移 train-offset 模拟流式新任务到达")

    ap.add_argument("--batch-size", type=int, default=int(env("ISP_BATCH_SIZE", 32)))
    ap.add_argument("--workers", type=int, default=int(env("ISP_WORKERS", 4)))
    ap.add_argument("--max-turns", type=int, default=int(env("ISP_MAX_TURNS", 50)))
    ap.add_argument("--max-concurrency", type=int, default=None)
    ap.add_argument("--topk", type=int, default=int(env("ISP_TOPK", 10)))
    ap.add_argument("--preview-tokens", type=int, default=int(env("ISP_PREVIEW_TOKENS", 64)))
    ap.add_argument("--resume", action="store_true")

    ap.add_argument("--index-glob", default=env("ISP_INDEX_GLOB", "data/isp/indexes/browsecomp-plus-indexes/qwen3-embedding-0.6b/corpus.*.pkl"))
    ap.add_argument("--corpus-path", default=env("ISP_CORPUS_PATH", "data/browsecomp_plus/raw/corpus"))
    ap.add_argument("--model-path", default=env("ISP_MODEL_PATH", "data/isp/models/Qwen3-Embedding-0.6B"))
    ap.add_argument("--device", default=env("ISP_DEVICE", "auto"))

    ap.add_argument("--llm-kind", default="openai", choices=["openai", "mock"])
    ap.add_argument("--llm-base-url", default=env("ISP_LLM_BASE_URL", "http://127.0.0.1:8000/v1"))
    ap.add_argument("--llm-model", default=env("ISP_LLM_MODEL", "Qwen3-32B"))
    ap.add_argument("--llm-api-key", default=env("ISP_LLM_API_KEY"))
    ap.add_argument("--temperature", type=float, default=float(env("ISP_TEMPERATURE", 0.0)))
    ap.add_argument("--max-tokens", type=int, default=int(env("ISP_MAX_TOKENS", 4096)))

    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--train-batch-size", type=int, default=32)
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--tau", type=float, default=0.02)
    ap.add_argument("--freeze-below", type=int, default=0)
    ap.add_argument("--replay", action="store_true", help="开启历史样本累积回放")
    ap.add_argument("--length-weight", action="store_true", help="开启 LRAT 风格的 post-browse 推理长度加权")
    ap.add_argument("--min-reasoning-chars", type=int, default=0, help="过滤 post-browse 推理少于 N 字符的正例")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    history = asyncio.run(run_pipeline(args))
    print("\n" + format_rounds_markdown(history))


if __name__ == "__main__":
    main()
