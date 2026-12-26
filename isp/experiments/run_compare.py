"""严格控变量对比：在锁定的 fold0 valid 数据集 (748 条, 214 轨迹) 上，
对 0.6B Query 塔全参微调（冻结 100,195 篇索引）对比 Cos-InfoNCE vs Chord-InfoNCE。

严格保证：
  - 同一份训练样本 (`runs/cv5_830/data/fold0/lrat_filtered_valid.jsonl`, 748 条)；
  - 同样的负样本采样、同样的 batch 顺序、同样的 In-Batch 负例、同样的 Eq.3 权重 (`seed=2025`)；
  - 同样的超参 (`epochs=2`, `batch_size=32`, `micro_batch=8`, `group_size=10`, `tau=0.02`, `warmup_ratio=0.1`, `float32`)；
  - 同时测 `lr=1e-6`（原论文）和 `lr=3e-6`（匹配 48 步）；
  - 在完整 100,195 篇冻结索引上分 3 组评测 (`Val-166` 独立留出题 / `Train-Valid-214` / `Train-Other-450`)：
      1) 轨迹子查询 `Ev` (真实证据) & `Hard` (相似改写未命中链)；
      2) 原始 830 题零样本 `Q0 -> qrels_evidence` (`Recall@10`, `Recall@50`, `Hit@10`, `MRR`)；
      3) 未见题查询漂移度 `mean cos(q_new, q_base)`。
"""

from __future__ import annotations

import gc
import json
import logging
import os
import statistics
import time
from typing import Sequence

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from isp.cv5 import build_offline_val_benchmarks, evaluate_ranks_on_corpus, load_subq_embs
from isp.envfile import env, load_env
from isp.eval import load_qrels, resolve_glob, resolve_path
from isp.finetune import finetune_lrat, load_samples, save_model
from isp.retriever import FlatRetriever

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("fold0_fullft_compare")


@torch.no_grad()
def encode_queries_batched(
    retriever: FlatRetriever,
    texts: Sequence[str],
    *,
    max_length: int = 128,
    batch_size: int = 64,
) -> torch.Tensor:
    from isp.retriever import last_token_pool

    tok, model, device = retriever._tokenizer, retriever._model, retriever._device
    model.eval()
    prefixed = [f"{retriever.instruction} {t}" for t in texts]
    chunks = []
    for i in range(0, len(prefixed), batch_size):
        sub = prefixed[i : i + batch_size]
        inputs = tok(
            sub, max_length=max_length, padding=True, truncation=True, return_tensors="pt"
        ).to(device)
        hidden = model(**inputs).last_hidden_state
        emb = last_token_pool(hidden, inputs["attention_mask"]).float()
        chunks.append(F.normalize(emb, p=2, dim=-1).cpu())
    return torch.cat(chunks, dim=0) if chunks else torch.zeros((0, 1024), dtype=torch.float32)


@torch.no_grad()
def eval_q0_qrels(
    q_rows: Sequence[dict],
    qrels_ev: dict[str, set[str]],
    *,
    q_embs: torch.Tensor,
    qid_to_idx: dict[str, int],
    corpus_emb: torch.Tensor,
    docid_to_pos: dict[str, int],
    device: torch.device,
) -> dict:
    """用原始多跳问题 Q0 直接在 100,195 篇全库检索，计算对 qrels_evidence 的 Recall@10/50, Hit@10, MRR。"""
    rec10s, rec50s, hit10s, mrrs = [], [], [], []
    valid_rows = [r for r in q_rows if str(r["query_id"]) in qrels_ev and str(r["query_id"]) in qid_to_idx]
    if not valid_rows:
        return {"n": 0}

    idxs = [qid_to_idx[str(r["query_id"])] for r in valid_rows]
    qv = q_embs[idxs].to(device=device, dtype=torch.float32)
    c_dev = corpus_emb.to(device=device, dtype=torch.float32)

    for start in range(0, len(valid_rows), 64):
        end = min(start + 64, len(valid_rows))
        scores = qv[start:end] @ c_dev.T  # (b, N)
        top50 = torch.topk(scores, k=50, dim=1).indices.cpu().tolist()
        for row, top_idx in zip(valid_rows[start:end], top50):
            ev_pos = {docid_to_pos[d] for d in qrels_ev[str(row["query_id"])] if d in docid_to_pos}
            if not ev_pos:
                continue
            top10_set = set(top_idx[:10])
            top50_set = set(top_idx)
            rec10s.append(len(ev_pos & top10_set) / len(ev_pos))
            rec50s.append(len(ev_pos & top50_set) / len(ev_pos))
            hit10s.append(1.0 if (ev_pos & top10_set) else 0.0)
            rr = 0.0
            for rank_0, pos in enumerate(top_idx):
                if pos in ev_pos:
                    rr = 1.0 / (rank_0 + 1)
                    break
            mrrs.append(rr)

    n = len(rec10s)
    return {
        "n": n,
        "recall10": round(sum(rec10s) / max(n, 1), 4),
        "recall50": round(sum(rec50s) / max(n, 1), 4),
        "hit10": round(sum(hit10s) / max(n, 1), 4),
        "mrr50": round(sum(mrrs) / max(n, 1), 4),
    }


def evaluate_all_partitions(
    name: str,
    retriever: FlatRetriever,
    *,
    partitions_traj: dict[str, dict[str, list[tuple[str, str, str]]]],
    partitions_q0: dict[str, list[dict]],
    all_subqs: list[str],
    all_q0_rows: list[dict],
    qrels_ev: dict[str, set[str]],
    base_val_subq_embs: dict[str, torch.Tensor] | None,
    val_subqs: list[str],
    device: torch.device,
) -> tuple[dict, dict[str, torch.Tensor]]:
    t0 = time.time()
    logger.info("[%s] 编码 %d 条唯一子查询 + %d 条原始问题...", name, len(all_subqs), len(all_q0_rows))
    subq_mat = encode_queries_batched(retriever, all_subqs, max_length=128, batch_size=128)
    subq_map = {q: subq_mat[i] for i, q in enumerate(all_subqs)}

    q0_texts = [r["query"] for r in all_q0_rows]
    q0_mat = encode_queries_batched(retriever, q0_texts, max_length=512, batch_size=32)
    q0_idx = {str(r["query_id"]): i for i, r in enumerate(all_q0_rows)}

    corpus_emb = retriever.emb
    docid_to_pos = {str(d): i for i, d in enumerate(retriever.docids)}

    def enc_fn(qs: Sequence[str]) -> torch.Tensor:
        return torch.stack([subq_map[q] for q in qs])

    out: dict = {}
    for part_name, bench in partitions_traj.items():
        ev_res = evaluate_ranks_on_corpus(
            bench["val_pos_ev"],
            encode_fn=enc_fn,
            corpus_emb=corpus_emb,
            docid_to_pos=docid_to_pos,
            device=device,
        )
        hard_res = evaluate_ranks_on_corpus(
            bench["val_hard"],
            encode_fn=enc_fn,
            corpus_emb=corpus_emb,
            docid_to_pos=docid_to_pos,
            device=device,
        )
        q0_res = eval_q0_qrels(
            partitions_q0[part_name],
            qrels_ev,
            q_embs=q0_mat,
            qid_to_idx=q0_idx,
            corpus_emb=corpus_emb,
            docid_to_pos=docid_to_pos,
            device=device,
        )
        out[part_name] = {"subq_ev": ev_res, "subq_hard": hard_res, "q0_ev": q0_res}

    val_subq_embs = {q: subq_map[q] for q in val_subqs}
    if base_val_subq_embs is not None:
        cos_vals = [float(torch.dot(val_subq_embs[q], base_val_subq_embs[q]).item()) for q in val_subqs]
        out["val_drift"] = {
            "mean_cos_to_base": round(sum(cos_vals) / max(len(cos_vals), 1), 6),
            "min_cos_to_base": round(min(cos_vals), 6),
            "median_cos_to_base": round(statistics.median(cos_vals), 6),
        }
    else:
        out["val_drift"] = {"mean_cos_to_base": 1.0, "min_cos_to_base": 1.0, "median_cos_to_base": 1.0}

    out["eval_sec"] = round(time.time() - t0, 1)
    return out, val_subq_embs


def main() -> None:
    load_env()
    out_root = "runs/fold0_valid_fullft"
    os.makedirs(out_root, exist_ok=True)

    train_path = "runs/cv5_830/data/fold0/lrat_filtered_valid.jsonl"
    folds_path = "runs/cv5_830/folds.json"
    traj_path = "runs/bc_base_830/trajectories.jsonl"
    qrels_path = "data/browsecomp_plus/processed/qrels_evidence.txt"
    queries_path = "data/browsecomp_plus/processed/queries.jsonl"
    subq_cache = os.path.join(out_root, "base_subq_embs.pt")

    with open(folds_path, encoding="utf-8") as f:
        fold0 = json.load(f)["folds"][0]
    val_qids = {str(q) for q in fold0["val_qids"]}

    samples = load_samples([train_path])
    train_valid_qids = set()
    with open(train_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                train_valid_qids.add(str(json.loads(line)["query_id"]))
    assert not (val_qids & train_valid_qids), "train/val leakage detected!"
    logger.info("加载锁定训练集: %s (%d 条样本, %d 轨迹, Val=%d 题, 泄漏=0)", train_path, len(samples), len(train_valid_qids), len(val_qids))

    with open(traj_path, encoding="utf-8") as f:
        all_trajs = [json.loads(line) for line in f if line.strip()]
    with open(queries_path, encoding="utf-8") as f:
        all_q0_rows = [json.loads(line) for line in f if line.strip()]
    qrels_ev = load_qrels(qrels_path)

    base_model_path = resolve_path(env("ISP_MODEL_PATH", "data/isp/models/Qwen3-Embedding-0.6B"))
    index_glob = resolve_glob(env("ISP_INDEX_GLOB", "data/isp/indexes/browsecomp-plus-indexes/qwen3-embedding-0.6b/corpus.*.pkl"))

    # 加载一次冻结索引与底座编码器（Base 评测直接用 bfloat16，与线上 eval.py 权重精度一致且推理快 3x）
    retriever = FlatRetriever(
        index_glob=index_glob,
        corpus_path=None,
        model_path=base_model_path,
        device=env("ISP_DEVICE", "auto"),
        dtype="bfloat16",
        max_length=128,
    )
    device = retriever._device

    all_raw_subqs = []
    for rec in all_trajs:
        for c in rec.get("tool_calls") or []:
            if c.get("name") == "search":
                q = str((c.get("arguments") or {}).get("query") or (c.get("arguments") or {}).get("q") or "").strip()
                if q:
                    all_raw_subqs.append(q)
    subq_embs_base = load_subq_embs(subq_cache, all_raw_subqs, retriever=retriever)

    # 构建 3 组互不重叠的轨迹评测基准 + All-830
    trajs_val = [t for t in all_trajs if str(t["query_id"]) in val_qids]
    trajs_tr_valid = [t for t in all_trajs if str(t["query_id"]) in train_valid_qids]
    trajs_tr_other = [t for t in all_trajs if str(t["query_id"]) not in val_qids and str(t["query_id"]) not in train_valid_qids]

    partitions_traj = {
        "val_166": build_offline_val_benchmarks(trajs_val, subq_embs_base, qrels_ev),
        "train_valid_214": build_offline_val_benchmarks(trajs_tr_valid, subq_embs_base, qrels_ev),
        "train_other_450": build_offline_val_benchmarks(trajs_tr_other, subq_embs_base, qrels_ev),
    }
    partitions_q0 = {
        "val_166": [r for r in all_q0_rows if str(r["query_id"]) in val_qids],
        "train_valid_214": [r for r in all_q0_rows if str(r["query_id"]) in train_valid_qids],
        "train_other_450": [r for r in all_q0_rows if str(r["query_id"]) not in val_qids and str(r["query_id"]) not in train_valid_qids],
    }

    uniq_subqs_set = set()
    val_subqs_set = set()
    for pname, bench in partitions_traj.items():
        for k in ("val_pos_ev", "val_hard"):
            for _, q, _ in bench[k]:
                uniq_subqs_set.add(q)
                if pname == "val_166":
                    val_subqs_set.add(q)
    all_subqs = sorted(uniq_subqs_set)
    val_subqs = sorted(val_subqs_set)

    report: dict = {
        "dataset": train_path,
        "n_train_samples": len(samples),
        "n_train_trajs": len(train_valid_qids),
        "n_val_qids": len(val_qids),
        "shared_hparams": {
            "epochs": 2,
            "batch_size": 32,
            "micro_batch": 8,
            "group_size": 10,
            "in_batch_negatives": True,
            "tau": 0.02,
            "warmup_ratio": 0.1,
            "max_grad_norm": 1.0,
            "train_dtype": "float32",
            "seed": 2025,
        },
        "models": {},
    }

    # 0. Base 评测
    base_res, base_val_subq_embs = evaluate_all_partitions(
        "base",
        retriever,
        partitions_traj=partitions_traj,
        partitions_q0=partitions_q0,
        all_subqs=all_subqs,
        all_q0_rows=all_q0_rows,
        qrels_ev=qrels_ev,
        base_val_subq_embs=None,
        val_subqs=val_subqs,
        device=device,
    )
    report["models"]["base"] = {"eval": base_res}

    # 4 组严格控变量全参实验
    configs = [
        ("cos_lr1e-6", "cos", 1e-6),
        ("chord_lr1e-6", "chord", 1e-6),
        ("cos_lr3e-6", "cos", 3e-6),
        ("chord_lr3e-6", "chord", 3e-6),
    ]

    for run_name, loss_type, lr in configs:
        logger.info("========== 开始训练 %s (loss=%s, lr=%.1e) ==========", run_name, loss_type, lr)
        # 每次严格从原始底座重新加载干净的 float32 权重，保证完全公平
        del retriever._model
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()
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
            tau=0.02,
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

        # 先落盘为 bfloat16（直接转成线上 eval.py 所用的完全一致权重），再做全库精确评测
        ckpt_dir = os.path.join(out_root, run_name)
        save_model(retriever, ckpt_dir, half=True)

        eval_res, _ = evaluate_all_partitions(
            run_name,
            retriever,
            partitions_traj=partitions_traj,
            partitions_q0=partitions_q0,
            all_subqs=all_subqs,
            all_q0_rows=all_q0_rows,
            qrels_ev=qrels_ev,
            base_val_subq_embs=base_val_subq_embs,
            val_subqs=val_subqs,
            device=device,
        )

        report["models"][run_name] = {
            "loss_type": loss_type,
            "lr": lr,
            "train_sec": train_sec,
            "ckpt_dir": ckpt_dir,
            "train": train_stats,
            "eval": eval_res,
        }

        # 每跑完一个立刻落盘进度，防止中断丢结果
        with open(os.path.join(out_root, "comparison_report.json"), "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

    logger.info("全部 4 组全参对比完成！报告已写入: %s", os.path.join(out_root, "comparison_report.json"))


if __name__ == "__main__":
    main()
