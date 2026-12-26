"""Route 1: 无 LLM 严格控变量 Pareto 前沿实验（Cos-InfoNCE vs Chord-InfoNCE）。

在锁定的 fold0 训练集 (`runs/cv5_830/data/fold0/lrat_filtered_valid.jsonl`, 748 条, 214 轨迹) 上，
对 0.6B Query 塔全参微调（冻结 100,195 篇索引），扫描完整 (lr, tau) 曲线：
  - lr in {1e-6, 2e-6, 3e-6, 5e-6, 8e-6} at tau=0.02 (各 5 点，复用已训好的 1e-6 / 3e-6)
  - tau=0.015 at lr=3e-6 (温度对照，各 1 点)
  - 另附 base 锚点与官方 LRAT-Qwen3-Embedding-0.6B（仅作外部参考，非 fold0 同训练口径）

全部评测严格落在 616 道零训练重叠题目 (`Val-166` + `Train-Other-450`) 上：
  1) Q0_616 (616 条原始问题 -> qrels_evidence / qrels_gold / qrels_negative)
  2) Base_1st_SubQ_616 (606 条 Base 首轮子查询 -> 单轮改写检索)
  3) Base_All_SubQ_616 (21,791 条 Base 全轨迹去重子查询 + 每题去重联合召回)
  4) SubQ_Ev_902 & SubQ_Hard_801 (单对全库精确排名：推顶 vs 捞底)
  5) 漂移量 drift = 1 - mean cos(q_new, q_base)（分别测 Q0_616 与 Base_All_SubQ_616）
"""

from __future__ import annotations

import gc
import json
import logging
import math
import os
import time
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel

from isp.cv5 import build_offline_val_benchmarks, evaluate_ranks_on_corpus, load_subq_embs
from isp.envfile import env, load_env
from isp.eval import load_qrels, resolve_glob, resolve_path
from isp.finetune import finetune_lrat, load_samples, save_model
from isp.retriever import FlatRetriever, last_token_pool

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("pareto_qa616")


@torch.no_grad()
def encode_sorted_batched(
    retriever: FlatRetriever,
    texts: Sequence[str],
    *,
    max_length: int = 128,
    batch_size: int = 128,
) -> torch.Tensor:
    """按长度排序后再分批动态 padding，与无排序结果数值等价但快 3-4 倍。"""
    n = len(texts)
    if n == 0:
        return torch.zeros((0, 1024), dtype=torch.float32)

    tok, model, device = retriever._tokenizer, retriever._model, retriever._device
    model.eval()
    prefixed = [f"{retriever.instruction} {t}" for t in texts]
    order = sorted(range(n), key=lambda i: len(prefixed[i]))

    out = torch.empty((n, 1024), dtype=torch.float32)
    for start in range(0, n, batch_size):
        idx_chunk = order[start : start + batch_size]
        batch_texts = [prefixed[i] for i in idx_chunk]
        inputs = tok(
            batch_texts,
            max_length=max_length,
            padding=True,
            truncation=True,
            return_tensors="pt",
        ).to(device)
        hidden = model(**inputs).last_hidden_state
        emb = last_token_pool(hidden, inputs["attention_mask"]).float()
        emb = F.normalize(emb, p=2, dim=-1).cpu()
        out[idx_chunk] = emb
    return out


def _ndcg_at_k(hit_ranks_1based: Sequence[int], n_rel: int, k: int) -> float:
    if n_rel <= 0:
        return 0.0
    dcg = sum(1.0 / math.log2(r + 1) for r in hit_ranks_1based if r <= k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, min(n_rel, k) + 1))
    return dcg / idcg if idcg > 0 else 0.0


@torch.no_grad()
def topk_indices_batched(
    q_embs: torch.Tensor,
    corpus_emb_dev: torch.Tensor,
    *,
    k: int = 50,
    chunk_size: int = 256,
) -> np.ndarray:
    """在设备端用 float32 矩阵乘算全库 Top-K，返回 (N, k) int32 numpy 数组。"""
    n = q_embs.shape[0]
    if n == 0:
        return np.zeros((0, k), dtype=np.int32)
    device = corpus_emb_dev.device
    chunks = []
    for s in range(0, n, chunk_size):
        qv = q_embs[s : s + chunk_size].to(device=device, dtype=torch.float32)
        scores = qv @ corpus_emb_dev.T
        top_idx = torch.topk(scores, k=k, dim=1).indices.cpu().numpy().astype(np.int32)
        chunks.append(top_idx)
    return np.concatenate(chunks, axis=0)


def score_query_list(
    pairs: Sequence[tuple[str, str]],
    text_to_row: dict[str, int],
    top50_all: np.ndarray,
    *,
    ev_pos_map: dict[str, set[int]],
    gold_pos_map: dict[str, set[int]],
    neg_pos_map: dict[str, set[int]],
    compute_dedup_by_qid: bool = False,
) -> dict:
    """对一组 (qid, query_text) 算全套检索指标，可选按 qid 合并去重算题级召回。"""
    n = 0
    ev_mrr10 = ev_mrr50 = ev_ndcg3 = ev_ndcg10 = 0.0
    ev_rec10 = ev_rec50 = 0.0
    ev_hit1 = ev_hit3 = ev_hit10 = ev_hit50 = 0
    gold_mrr10 = gold_rec10 = 0.0
    gold_hit10 = 0
    ev_at_10_tot = neg_at_10_tot = 0
    ev_before_neg = 0

    dedup_docs: dict[str, set[int]] = {}

    for qid, text in pairs:
        ev_set = ev_pos_map.get(qid)
        if not ev_set:
            continue
        gold_set = gold_pos_map.get(qid, set())
        neg_set = neg_pos_map.get(qid, set())

        row = top50_all[text_to_row[text]]
        row10 = row[:10]
        n += 1

        if compute_dedup_by_qid:
            dedup_docs.setdefault(qid, set()).update(row10.tolist())

        # Scan top-50 once
        e_ranks = []
        g_first = 999
        n_first = 999
        g_in_10 = 0
        n_in_10 = 0
        for rk, pos in enumerate(row.tolist(), 1):
            if pos in ev_set:
                e_ranks.append(rk)
            if pos in gold_set:
                if g_first == 999:
                    g_first = rk
                if rk <= 10:
                    g_in_10 += 1
            if pos in neg_set:
                if n_first == 999:
                    n_first = rk
                if rk <= 10:
                    n_in_10 += 1

        e_in_10 = [r for r in e_ranks if r <= 10]
        ev_at_10_tot += len(e_in_10)
        neg_at_10_tot += n_in_10

        e_first = e_ranks[0] if e_ranks else 999
        if e_first < n_first:
            ev_before_neg += 1

        if e_ranks:
            ev_hit50 += 1
            ev_mrr50 += 1.0 / e_first
            ev_rec50 += len(e_ranks) / len(ev_set)
            if e_first <= 10:
                ev_hit10 += 1
                ev_mrr10 += 1.0 / e_first
                ev_rec10 += len(e_in_10) / len(ev_set)
                ev_ndcg10 += _ndcg_at_k(e_in_10, len(ev_set), 10)
                if e_first <= 3:
                    ev_hit3 += 1
                    ev_ndcg3 += _ndcg_at_k(e_in_10, len(ev_set), 3)
                if e_first == 1:
                    ev_hit1 += 1

        if gold_set and g_first <= 10:
            gold_hit10 += 1
            gold_mrr10 += 1.0 / g_first
            gold_rec10 += g_in_10 / len(gold_set)

    denom = max(n, 1)
    res = {
        "n": n,
        "ev_mrr10": round(ev_mrr10 / denom, 4),
        "ev_mrr50": round(ev_mrr50 / denom, 4),
        "ev_ndcg3": round(ev_ndcg3 / denom, 4),
        "ev_ndcg10": round(ev_ndcg10 / denom, 4),
        "ev_rec10": round(ev_rec10 / denom, 4),
        "ev_rec50": round(ev_rec50 / denom, 4),
        "ev_hit1": round(ev_hit1 / denom, 4),
        "ev_hit3": round(ev_hit3 / denom, 4),
        "ev_hit10": round(ev_hit10 / denom, 4),
        "ev_hit50": round(ev_hit50 / denom, 4),
        "gold_mrr10": round(gold_mrr10 / denom, 4),
        "gold_hit10": round(gold_hit10 / denom, 4),
        "gold_rec10": round(gold_rec10 / denom, 4),
        "ev_at_10": round(ev_at_10_tot / denom, 4),
        "neg_at_10": round(neg_at_10_tot / denom, 4),
        "ev_over_neg10": round(ev_at_10_tot / max(neg_at_10_tot, 1), 4),
        "ev_before_neg": round(ev_before_neg / denom, 4),
    }

    if compute_dedup_by_qid and dedup_docs:
        dq_n = len(dedup_docs)
        dd_ev_rec = dd_ng_rec = dd_uniq = 0.0
        dd_ev_tot = dd_ng_tot = dd_hit = 0
        for qid, dset in dedup_docs.items():
            es = ev_pos_map.get(qid, set())
            ns = neg_pos_map.get(qid, set())
            eh = len(dset & es)
            nh = len(dset & ns)
            dd_ev_tot += eh
            dd_ng_tot += nh
            if eh > 0:
                dd_hit += 1
            if es:
                dd_ev_rec += eh / len(es)
            if ns:
                dd_ng_rec += nh / len(ns)
            dd_uniq += len(dset)
        res["dedup_by_qid"] = {
            "n_qids": dq_n,
            "ev_rec_macro": round(dd_ev_rec / dq_n, 4),
            "ev_hit_rate": round(dd_hit / dq_n, 4),
            "neg_rec_macro": round(dd_ng_rec / dq_n, 4),
            "avg_uniq_docs": round(dd_uniq / dq_n, 2),
            "ev_over_neg": round(dd_ev_tot / max(dd_ng_tot, 1), 4),
        }

    return res


def main() -> None:
    load_env()
    out_root = "runs/fold0_valid_fullft"
    report_path = os.path.join(out_root, "pareto_qa616_report.json")
    os.makedirs(out_root, exist_ok=True)

    train_path = "runs/cv5_830/data/fold0/lrat_filtered_valid.jsonl"
    folds_path = "runs/cv5_830/folds.json"
    traj_path = "runs/bc_base_830/trajectories.jsonl"
    qdir = "data/browsecomp_plus/processed"
    subq_cache = os.path.join(out_root, "base_subq_embs.pt")

    with open(folds_path, encoding="utf-8") as f:
        val_qids = {str(q) for q in json.load(f)["folds"][0]["val_qids"]}

    samples = load_samples([train_path])
    train_valid_qids = set()
    with open(train_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                train_valid_qids.add(str(json.loads(line)["query_id"]))
    assert not (val_qids & train_valid_qids), "train/val leakage!"

    with open(traj_path, encoding="utf-8") as f:
        all_trajs = [json.loads(line) for line in f if line.strip()]
    with open(os.path.join(qdir, "queries.jsonl"), encoding="utf-8") as f:
        all_q0_rows = [json.loads(line) for line in f if line.strip()]

    all_qids = {str(r["query_id"]) for r in all_q0_rows}
    other_qids = all_qids - val_qids - train_valid_qids
    unseen_616_qids = val_qids | other_qids
    logger.info(
        "分区校验: Val=%d, Train-Other=%d, 合并零泄露 Unseen=%d, Train-Valid=%d",
        len(val_qids), len(other_qids), len(unseen_616_qids), len(train_valid_qids),
    )

    qrels_ev = load_qrels(os.path.join(qdir, "qrels_evidence.txt"))
    qrels_gold = load_qrels(os.path.join(qdir, "qrels_gold.txt"))
    qrels_neg = load_qrels(os.path.join(qdir, "qrels_negative.txt"))

    base_model_path = resolve_path(env("ISP_MODEL_PATH", "data/isp/models/Qwen3-Embedding-0.6B"))
    index_glob = resolve_glob(env("ISP_INDEX_GLOB", "data/isp/indexes/browsecomp-plus-indexes/qwen3-embedding-0.6b/corpus.*.pkl"))

    retriever = FlatRetriever(
        index_glob=index_glob,
        corpus_path=None,
        model_path=base_model_path,
        device=env("ISP_DEVICE", "auto"),
        dtype="bfloat16",
        max_length=128,
    )
    device = retriever._device
    corpus_emb = retriever.emb
    corpus_emb_dev = corpus_emb.to(device=device, dtype=torch.float32)
    docid_to_pos = {str(d): i for i, d in enumerate(retriever.docids)}

    ev_pos_map = {q: {docid_to_pos[d] for d in ds if d in docid_to_pos} for q, ds in qrels_ev.items()}
    gold_pos_map = {q: {docid_to_pos[d] for d in ds if d in docid_to_pos} for q, ds in qrels_gold.items()}
    neg_pos_map = {q: {docid_to_pos[d] for d in ds if d in docid_to_pos} for q, ds in qrels_neg.items()}

    # 1. 构建 Q0 评测集 (Val-166 / Train-Other-450 / Unseen-616)
    q0_by_split: dict[str, list[tuple[str, str]]] = {"val_166": [], "train_other_450": [], "unseen_616": []}
    for r in all_q0_rows:
        qid = str(r["query_id"])
        txt = r["query"]
        if qid in val_qids:
            q0_by_split["val_166"].append((qid, txt))
            q0_by_split["unseen_616"].append((qid, txt))
        elif qid in other_qids:
            q0_by_split["train_other_450"].append((qid, txt))
            q0_by_split["unseen_616"].append((qid, txt))

    # 2. 构建 Base 首轮子查询 & Base 全轨迹去重子查询 (覆盖 616 未用于训练的题)
    b1_by_split: dict[str, list[tuple[str, str]]] = {"val_166": [], "train_other_450": [], "unseen_616": []}
    ball_by_split: dict[str, list[tuple[str, str]]] = {"val_166": [], "train_other_450": [], "unseen_616": []}
    all_raw_subqs = []
    for rec in all_trajs:
        qid = str(rec["query_id"])
        seen = set()
        first = True
        for c in rec.get("tool_calls") or []:
            if c.get("name") == "search":
                sq = str((c.get("arguments") or {}).get("query") or (c.get("arguments") or {}).get("q") or "").strip()
                if not sq:
                    continue
                all_raw_subqs.append(sq)
                if qid not in unseen_616_qids:
                    continue
                sp = "val_166" if qid in val_qids else "train_other_450"
                if first:
                    b1_by_split[sp].append((qid, sq))
                    b1_by_split["unseen_616"].append((qid, sq))
                    first = False
                if sq not in seen:
                    seen.add(sq)
                    ball_by_split[sp].append((qid, sq))
                    ball_by_split["unseen_616"].append((qid, sq))

    # 3. SubQ_Ev & SubQ_Hard 对 (Val-166 + Train-Other-450 + 合并 Unseen-616)
    subq_embs_base = load_subq_embs(subq_cache, all_raw_subqs, retriever=retriever)
    trajs_val = [t for t in all_trajs if str(t["query_id"]) in val_qids]
    trajs_other = [t for t in all_trajs if str(t["query_id"]) in other_qids]
    bench_val = build_offline_val_benchmarks(trajs_val, subq_embs_base, qrels_ev)
    bench_other = build_offline_val_benchmarks(trajs_other, subq_embs_base, qrels_ev)
    bench_616 = {
        "val_pos_ev": bench_val["val_pos_ev"] + bench_other["val_pos_ev"],
        "val_hard": bench_val["val_hard"] + bench_other["val_hard"],
    }

    # 汇总全部待编码的唯一文本（专注 616 未用于训练的题：Q0 + Base 全量去重子查询 + SubQ_Ev/Hard）
    uniq_q0 = sorted({t for _, t in q0_by_split["unseen_616"]})
    q0_to_row = {t: i for i, t in enumerate(uniq_q0)}

    uniq_subq_set = {t for _, t in ball_by_split["unseen_616"]}
    for k in ("val_pos_ev", "val_hard"):
        for _, q, _ in bench_616[k]:
            uniq_subq_set.add(q)
    uniq_subq = sorted(uniq_subq_set)
    subq_to_row = {t: i for i, t in enumerate(uniq_subq)}

    logger.info(
        "固定评测集构建完毕: Q0_616=%d | Base_1st_616=%d | Base_All_616=%d | SubQ_Ev_616=%d | SubQ_Hard_616=%d | 唯一短子查询=%d",
        len(q0_by_split["unseen_616"]),
        len(b1_by_split["unseen_616"]),
        len(ball_by_split["unseen_616"]),
        len(bench_616["val_pos_ev"]),
        len(bench_616["val_hard"]),
        len(uniq_subq),
    )

    # 加载已有进度（支持断点续跑）
    if os.path.isfile(report_path):
        with open(report_path, encoding="utf-8") as f:
            report = json.load(f)
    else:
        report = {
            "dataset": train_path,
            "n_train_samples": len(samples),
            "n_unseen_qids": len(unseen_616_qids),
            "benchmark_sizes": {
                "q0_val_166": len(q0_by_split["val_166"]),
                "q0_other_450": len(q0_by_split["train_other_450"]),
                "q0_unseen_616": len(q0_by_split["unseen_616"]),
                "base_1st_unseen_616": len(b1_by_split["unseen_616"]),
                "base_all_unseen_616": len(ball_by_split["unseen_616"]),
                "subq_ev_unseen_616": len(bench_616["val_pos_ev"]),
                "subq_hard_unseen_616": len(bench_616["val_hard"]),
            },
            "models": {},
        }

    # Base 向量缓存（用于算所有模型的精确漂移量 1 - cos_to_base）
    base_q0_embs: torch.Tensor | None = None
    base_subq_embs: torch.Tensor | None = None

    def evaluate_current_model(name: str) -> dict:
        nonlocal base_q0_embs, base_subq_embs
        t0 = time.time()
        q0_mat = encode_sorted_batched(retriever, uniq_q0, max_length=512, batch_size=16)
        subq_mat = encode_sorted_batched(retriever, uniq_subq, max_length=96, batch_size=64)
        t_enc = time.time() - t0

        if name == "base":
            base_q0_embs = q0_mat.clone()
            base_subq_embs = subq_mat.clone()

        # 算漂移量
        q0_cos = (q0_mat * base_q0_embs).sum(dim=-1)
        subq_cos = (subq_mat * base_subq_embs).sum(dim=-1)
        drift = {
            "q0_mean_cos": round(float(q0_cos.mean().item()), 6),
            "q0_drift": round(float(1.0 - q0_cos.mean().item()), 6),
            "subq_mean_cos": round(float(subq_cos.mean().item()), 6),
            "subq_drift": round(float(1.0 - subq_cos.mean().item()), 6),
        }

        # 全库 Top-50
        q0_top50 = topk_indices_batched(q0_mat, corpus_emb_dev, k=50, chunk_size=256)
        subq_top50 = topk_indices_batched(subq_mat, corpus_emb_dev, k=50, chunk_size=256)

        def enc_fn(qs: Sequence[str]) -> torch.Tensor:
            idxs = [subq_to_row[q] for q in qs]
            return subq_mat[idxs]

        out = {
            "drift": drift,
            "q0": {
                sp: score_query_list(
                    q0_by_split[sp], q0_to_row, q0_top50,
                    ev_pos_map=ev_pos_map, gold_pos_map=gold_pos_map, neg_pos_map=neg_pos_map,
                )
                for sp in ("unseen_616", "val_166", "train_other_450")
            },
            "base_1st_subq": {
                sp: score_query_list(
                    b1_by_split[sp], subq_to_row, subq_top50,
                    ev_pos_map=ev_pos_map, gold_pos_map=gold_pos_map, neg_pos_map=neg_pos_map,
                )
                for sp in ("unseen_616", "val_166", "train_other_450")
            },
            "base_all_subq": {
                sp: score_query_list(
                    ball_by_split[sp], subq_to_row, subq_top50,
                    ev_pos_map=ev_pos_map, gold_pos_map=gold_pos_map, neg_pos_map=neg_pos_map,
                    compute_dedup_by_qid=True,
                )
                for sp in ("unseen_616", "val_166", "train_other_450")
            },
            "subq_ev": {
                "unseen_616": evaluate_ranks_on_corpus(bench_616["val_pos_ev"], encode_fn=enc_fn, corpus_emb=corpus_emb, docid_to_pos=docid_to_pos, device=device),
                "val_166": evaluate_ranks_on_corpus(bench_val["val_pos_ev"], encode_fn=enc_fn, corpus_emb=corpus_emb, docid_to_pos=docid_to_pos, device=device),
                "train_other_450": evaluate_ranks_on_corpus(bench_other["val_pos_ev"], encode_fn=enc_fn, corpus_emb=corpus_emb, docid_to_pos=docid_to_pos, device=device),
            },
            "subq_hard": {
                "unseen_616": evaluate_ranks_on_corpus(bench_616["val_hard"], encode_fn=enc_fn, corpus_emb=corpus_emb, docid_to_pos=docid_to_pos, device=device),
                "val_166": evaluate_ranks_on_corpus(bench_val["val_hard"], encode_fn=enc_fn, corpus_emb=corpus_emb, docid_to_pos=docid_to_pos, device=device),
                "train_other_450": evaluate_ranks_on_corpus(bench_other["val_hard"], encode_fn=enc_fn, corpus_emb=corpus_emb, docid_to_pos=docid_to_pos, device=device),
            },
            "encode_sec": round(t_enc, 1),
            "eval_sec": round(time.time() - t0, 1),
        }
        logger.info(
            "[%s] drift(q0/subq)=%.4f/%.4f | Q0-616 MRR10=%.4f Hit10=%.2f%% | B1-616 MRR10=%.4f | BAll-616 MRR10=%.4f (Ev/Neg=%.3f) | Ev-902 MRR=%.4f | Hard-801 R10=%.2f%% | %.1fs",
            name,
            drift["q0_drift"],
            drift["subq_drift"],
            out["q0"]["unseen_616"]["ev_mrr10"],
            out["q0"]["unseen_616"]["ev_hit10"] * 100,
            out["base_1st_subq"]["unseen_616"]["ev_mrr10"],
            out["base_all_subq"]["unseen_616"]["ev_mrr10"],
            out["base_all_subq"]["unseen_616"]["ev_over_neg10"],
            out["subq_ev"]["unseen_616"]["mrr"],
            out["subq_hard"]["unseen_616"]["r10"] * 100,
            out["eval_sec"],
        )
        return out

    # 始终先算 base（为后续漂移量提供 base_q0_embs / base_subq_embs）
    logger.info("========== [0] 评测 Base 锚点 ==========")
    base_eval = evaluate_current_model("base")
    report["models"]["base"] = {"loss_type": "base", "lr": 0.0, "tau": 0.0, "eval": base_eval}
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    # 优先顺序：先评测已训好的 4 个点，再跑最关键的漂移对齐点 (cos 5e-6 / chord 2e-6)，再补齐整条曲线与 tau=0.015
    sweep_plan = [
        ("cos_lr1e-6", "cos", 1e-6, 0.02),
        ("chord_lr1e-6", "chord", 1e-6, 0.02),
        ("cos_lr3e-6", "cos", 3e-6, 0.02),
        ("chord_lr3e-6", "chord", 3e-6, 0.02),
        ("cos_lr5e-6", "cos", 5e-6, 0.02),
        ("chord_lr2e-6", "chord", 2e-6, 0.02),
        ("cos_lr2e-6", "cos", 2e-6, 0.02),
        ("chord_lr5e-6", "chord", 5e-6, 0.02),
        ("cos_lr8e-6", "cos", 8e-6, 0.02),
        ("chord_lr8e-6", "chord", 8e-6, 0.02),
        ("cos_lr3e-6_tau0.015", "cos", 3e-6, 0.015),
        ("chord_lr3e-6_tau0.015", "chord", 3e-6, 0.015),
    ]

    for run_name, loss_type, lr, tau in sweep_plan:
        if run_name in report["models"] and "eval" in report["models"][run_name]:
            logger.info("跳过已完成评测的 %s", run_name)
            continue

        ckpt_dir = os.path.join(out_root, run_name)
        train_stats = None
        train_sec = 0.0

        del retriever._model
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()

        if os.path.isfile(os.path.join(ckpt_dir, "model.safetensors")):
            logger.info("========== 复用已有 checkpoint: %s ==========", ckpt_dir)
            retriever._model = AutoModel.from_pretrained(ckpt_dir, dtype=torch.bfloat16).to(device)
        else:
            logger.info("========== 开始训练 %s (loss=%s, lr=%.1e, tau=%.3f) ==========", run_name, loss_type, lr, tau)
            retriever._model = AutoModel.from_pretrained(base_model_path, dtype=torch.float32).to(device)
            t0 = time.time()
            train_stats = finetune_lrat(
                samples,
                retriever,
                epochs=2,
                lr=lr,
                weight_decay=0.0,
                batch_size=32,
                micro_batch=8,
                tau=tau,
                loss_type=loss_type,
                group_size=10,
                doc_from_index=True,
                in_batch_negatives=True,
                warmup_ratio=0.1,
                max_grad_norm=1.0,
                train_dtype="float32",
                seed=2025,
            )
            train_sec = round(time.time() - t0, 1)
            save_model(retriever, ckpt_dir, half=True)

        eval_res = evaluate_current_model(run_name)
        report["models"][run_name] = {
            "loss_type": loss_type,
            "lr": lr,
            "tau": tau,
            "ckpt_dir": ckpt_dir,
            "train_sec": train_sec,
            "train": train_stats,
            "eval": eval_res,
        }
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

    # 外部参考：官方 LRAT-Qwen3-Embedding-0.6B（不同训练数据，仅作参考标尺）
    lrat_ref = "data/isp/models/LRAT-Qwen3-Embedding-0.6B"
    if os.path.isfile(os.path.join(lrat_ref, "model.safetensors")) and "official_lrat_ref" not in report["models"]:
        logger.info("========== 评测外部参考模型: %s ==========", lrat_ref)
        del retriever._model
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()
        retriever._model = AutoModel.from_pretrained(lrat_ref, dtype=torch.bfloat16).to(device)
        eval_res = evaluate_current_model("official_lrat_ref")
        report["models"]["official_lrat_ref"] = {
            "loss_type": "official_lrat_ref",
            "lr": 0.0,
            "tau": 0.0,
            "ckpt_dir": lrat_ref,
            "eval": eval_res,
        }
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

    logger.info("========== ROUTE 1 PARETO QA-616 全部完成: %s ==========", report_path)


if __name__ == "__main__":
    main()
