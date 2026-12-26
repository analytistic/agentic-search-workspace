"""免 LLM 的纯检索基准评测：快速对比多个编码器（Base / LRAT / 微调模型）在冻结索引上的表现。

用法：
    python -m isp.retriever_bench \
        --index-glob "data/isp/indexes/browsecomp-plus-indexes/qwen3-embedding-0.6b/corpus.*.pkl" \
        --models base=data/isp/models/Qwen3-Embedding-0.6B lrat=data/isp/models/LRAT-Qwen3-Embedding-0.6B
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from typing import Sequence

import torch

from .envfile import env, load_env
from .eval import _ndcg_at_k, load_qrels, load_queries, resolve_glob, resolve_path
from .retriever import FlatRetriever

logger = logging.getLogger(__name__)


def evaluate_retriever(
    retriever: FlatRetriever,
    rows: Sequence[dict],
    qrels: dict[str, dict[str, set[str]]],
    *,
    ks: Sequence[int] = (5, 10, 100),
    batch_size: int = 16,
) -> dict:
    """用单次原始问题直接检索（不经过 LLM），计算 Recall@k、nDCG@10 与难负例召回。"""
    max_k = max(ks)
    t0 = time.perf_counter()
    retriever.batch_size = batch_size
    queries = [r["query"] for r in rows]
    q_embs = retriever.encode(queries)  # [N, D] on CPU float32
    enc_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    # 分块矩阵乘，避免一次性占太多内存
    scores_top_idx: list[list[int]] = []
    for start in range(0, len(rows), 128):
        q_chunk = q_embs[start : start + 128]
        sims = q_chunk @ retriever.emb.T  # [B, M]
        _, top_idx = torch.topk(sims, min(max_k, sims.shape[1]), dim=1)
        scores_top_idx.extend(top_idx.tolist())
    search_s = time.perf_counter() - t1

    ev_q = qrels.get("evidence", {})
    gold_q = qrels.get("gold", {})
    neg_q = qrels.get("negative", {})

    ev_recalls: dict[int, list[float]] = {k: [] for k in ks}
    gold_recalls: dict[int, list[float]] = {k: [] for k in ks}
    neg_recall10: list[float] = []
    ev_ndcg10: list[float] = []
    gold_ndcg10: list[float] = []

    for row, idxs in zip(rows, scores_top_idx):
        qid = str(row["query_id"])
        hits = [retriever.docids[i] for i in idxs]
        ev = ev_q.get(qid, set())
        gd = gold_q.get(qid, set())
        ng = neg_q.get(qid, set())

        if ev:
            for k in ks:
                ev_recalls[k].append(len(set(hits[:k]) & ev) / len(ev))
            ev_ndcg10.append(_ndcg_at_k(hits, ev, 10))
        if gd:
            for k in ks:
                gold_recalls[k].append(len(set(hits[:k]) & gd) / len(gd))
            gold_ndcg10.append(_ndcg_at_k(hits, gd, 10))
        if ng:
            neg_recall10.append(len(set(hits[:10]) & ng) / len(ng))

    def mean(vals: Sequence[float]) -> float:
        return round(sum(vals) / len(vals), 4) if vals else 0.0

    out = {
        "n": len(rows),
        "encode_sec": round(enc_s, 2),
        "search_sec": round(search_s, 2),
        "qps": round(len(rows) / max(enc_s + search_s, 1e-6), 1),
        "evidence_ndcg10": mean(ev_ndcg10),
        "gold_ndcg10": mean(gold_ndcg10),
        "neg_recall10": mean(neg_recall10),
    }
    for k in ks:
        out[f"evidence_recall@{k}"] = mean(ev_recalls[k])
        out[f"gold_recall@{k}"] = mean(gold_recalls[k])
    return out


def format_markdown_table(results: dict[str, dict]) -> str:
    lines = [
        "| Model | Ev R@5 | Ev R@10 | Ev R@100 | Ev nDCG@10 | Gold R@10 | Gold nDCG@10 | Neg R@10 | QPS |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, m in results.items():
        lines.append(
            f"| {name} "
            f"| {m['evidence_recall@5']*100:.2f}% "
            f"| {m['evidence_recall@10']*100:.2f}% "
            f"| {m['evidence_recall@100']*100:.2f}% "
            f"| {m['evidence_ndcg10']:.4f} "
            f"| {m['gold_recall@10']*100:.2f}% "
            f"| {m['gold_ndcg10']:.4f} "
            f"| {m['neg_recall10']*100:.2f}% "
            f"| {m['qps']} |"
        )
    return "\n".join(lines)


def _parse_model_spec(spec: str) -> tuple[str, str]:
    if "=" in spec:
        name, path = spec.split("=", 1)
        return name.strip(), path.strip()
    path = spec.strip()
    return os.path.basename(path.rstrip("/")) or path, path


def main() -> None:
    load_env()
    ap = argparse.ArgumentParser(description="BrowseComp-Plus 免 LLM 纯检索对比")
    ap.add_argument("--queries", default=env("ISP_QUERIES", "data/browsecomp_plus/processed/queries.jsonl"))
    ap.add_argument("--qrels-dir", default=env("ISP_QRELS_DIR", "data/browsecomp_plus/processed"))
    ap.add_argument("--index-glob", default=env("ISP_INDEX_GLOB", "data/isp/indexes/browsecomp-plus-indexes/qwen3-embedding-0.6b/corpus.*.pkl"))
    ap.add_argument("--models", nargs="+", required=True, help="name=path 或 path 列表")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--device", default=env("ISP_DEVICE", "auto"))
    ap.add_argument("--out", default=None, help="可选：保存 JSON 结果路径")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    rows = load_queries(args.queries, limit=args.limit, offset=args.offset)
    qrels = {
        "evidence": load_qrels(os.path.join(args.qrels_dir, "qrels_evidence.txt")),
        "gold": load_qrels(os.path.join(args.qrels_dir, "qrels_gold.txt")),
        "negative": load_qrels(os.path.join(args.qrels_dir, "qrels_negative.txt")),
    }
    index_glob = resolve_glob(args.index_glob)

    results: dict[str, dict] = {}
    for spec in args.models:
        name, raw_path = _parse_model_spec(spec)
        path = resolve_path(raw_path)
        logger.info("评测模型 %s (%s) ...", name, path)
        retriever = FlatRetriever(index_glob=index_glob, corpus_path=None, model_path=path, device=args.device)
        results[name] = evaluate_retriever(retriever, rows, qrels, batch_size=args.batch_size)
        del retriever
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    table = format_markdown_table(results)
    print("\n" + table + "\n")
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
