"""BrowseComp-Plus 5 折交叉验证统一调度脚本（冻结索引组与原版 LRAT 对比）。

子命令：
  1. `train-adapters`   : 1 分钟内训完所有 5 折冻结索引 LoRA16 对照组，并输出 5 折全库 10 万篇离线评测表；
  2. `train-m1-frozen`  : ~10 分钟训完 5 折 M1-Frozen（原版 LRAT 官方数据 + 0.6B Query 塔全参微调、冻结索引）并离线评测；
  3. `eval-cv5`         : 按折（可 `--folds 0` 或 `0 1 2 3 4`）跑在线多轮 BrowseComp-Plus 评测，自动合并出完整 830 题报告。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import statistics
import time
from typing import Any, Callable, Optional, Sequence

import torch
import torch.nn.functional as F

from .adapter import LoRAQueryAdapter, load_adapter, save_adapter, train_adapter
from .envfile import env, load_env
from .eval import (
    load_qrels,
    resolve_glob,
    resolve_path,
    run_eval,
    summarize_records,
    write_report,
)
from .finetune import finetune_lrat, load_samples, save_model
from .lrat_data import extract_d1_samples
from .retriever import FlatRetriever

logger = logging.getLogger(__name__)


def load_subq_embs(
    path: str,
    queries: Sequence[str],
    *,
    retriever: Optional[FlatRetriever] = None,
    model_path: Optional[str] = None,
    device: str = "auto",
) -> dict[str, torch.Tensor]:
    """加载或补算子查询底座向量（CPU float32 L2 归一化），并自动回写缓存。"""
    embs: dict[str, torch.Tensor] = {}
    if path and os.path.isfile(path):
        raw = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(raw, dict) and "queries" in raw and "embs" in raw:
            for idx, q in enumerate(raw["queries"]):
                embs[str(q)] = F.normalize(raw["embs"][idx].float(), p=2, dim=-1)
        elif isinstance(raw, dict):
            for k, v in raw.items():
                embs[str(k)] = F.normalize(torch.as_tensor(v, dtype=torch.float32), p=2, dim=-1)

    missing = list(dict.fromkeys(str(q) for q in queries if str(q) and str(q) not in embs))
    if missing:
        enc_ret = retriever
        created = False
        if (enc_ret is None or enc_ret._model is None) and model_path:
            enc_ret = FlatRetriever(
                index_glob=retriever.index_glob if retriever is not None else resolve_glob(env("ISP_INDEX_GLOB")),
                corpus_path=None,
                model_path=resolve_path(model_path),
                device=device,
                dtype="float16",
                max_length=128,
            )
            created = True
        if enc_ret is None or enc_ret._model is None:
            raise ValueError(f"缓存缺少 {len(missing)} 条子查询向量，且未提供可编码的 retriever/model_path")
        logger.info("补算 %d 条子查询向量...", len(missing))
        vecs = enc_ret.encode_raw(missing, mode="query")
        for q, v in zip(missing, vecs):
            embs[q] = F.normalize(v.float().cpu(), p=2, dim=-1)
        if path:
            qs_all = list(embs.keys())
            mat = torch.stack([embs[q] for q in qs_all])
            torch.save({"queries": qs_all, "embs": mat}, path)
            logger.info("已更新子查询向量缓存: %s (%d 条)", path, len(qs_all))
        if created:
            del enc_ret
    return embs


def build_offline_val_benchmarks(
    records: Sequence[dict],
    subq_embs: dict[str, torch.Tensor],
    qrels_evidence: dict[str, set[str]],
    *,
    cos_thresh: float = 0.65,
) -> dict[str, list[tuple[str, str, str]]]:
    """构造离线检索验证集（仅从验证折轨迹抽取）：
    - `val_pos`: `(qid, q_t, d+)` — 全部 browse 正例；
    - `val_pos_ev`: `(qid, q_t, d+)` — 其中属于 BrowseComp-Plus 真实证据文档的 browse 正例；
    - `val_hard`: `(qid, q_m, d+)` — 浏览前同义改写未命中链（底座 R@10 = 0%）。
    """
    val_pos: list[tuple[str, str, str]] = []
    val_pos_ev: list[tuple[str, str, str]] = []
    val_hard: list[tuple[str, str, str]] = []

    d1_samps, _ = extract_d1_samples(records, subq_embs, cos_thresh=cos_thresh)
    for s in d1_samps:
        qid = str(s.prompt)
        ev = qrels_evidence.get(qid, set())
        if s.post_browse_reasoning == "chain":
            val_hard.append((qid, s.query, s.positive))
        else:
            val_pos.append((qid, s.query, s.positive))
            if s.positive in ev:
                val_pos_ev.append((qid, s.query, s.positive))

    return {
        "val_pos": val_pos,
        "val_pos_ev": val_pos_ev,
        "val_hard": val_hard,
    }


@torch.no_grad()
def evaluate_ranks_on_corpus(
    pairs: Sequence[tuple[str, str, str]],
    *,
    encode_fn: Callable[[Sequence[str]], torch.Tensor],
    corpus_emb: torch.Tensor,
    docid_to_pos: dict[str, int],
    device: torch.device,
    batch_size: int = 128,
) -> dict:
    """在完整 100,195 篇冻结语料向量库上精确计算 R@1 / R@10 / R@50 / MRR / MedR。"""
    valid = [(q, docid_to_pos[d]) for _, q, d in pairs if d in docid_to_pos]
    if not valid:
        return {"n": 0}

    uniq_q = list(dict.fromkeys(q for q, _ in valid))
    q_vecs = F.normalize(encode_fn(uniq_q).float(), p=2, dim=-1)
    q_map = {q: i for i, q in enumerate(uniq_q)}

    emb_dev = corpus_emb.to(device=device, dtype=torch.float32)
    ranks: list[int] = []
    for st in range(0, len(valid), batch_size):
        chunk = valid[st : st + batch_size]
        q_idx = [q_map[q] for q, _ in chunk]
        t_idx = torch.tensor([pos for _, pos in chunk], dtype=torch.long, device=device)
        qv = q_vecs[q_idx].to(device=device, dtype=torch.float32)
        scores = qv @ emb_dev.T  # (B, N_corpus)
        target_scores = scores.gather(1, t_idx.unsqueeze(1))
        # 严格高于目标分的文档数 + 1 = 1-indexed 排名
        r = (scores > target_scores).sum(dim=1) + 1
        ranks.extend(int(x) for x in r.cpu().tolist())

    n = len(ranks)
    return {
        "n": n,
        "r1": round(sum(1 for x in ranks if x <= 1) / n, 4),
        "r10": round(sum(1 for x in ranks if x <= 10) / n, 4),
        "r50": round(sum(1 for x in ranks if x <= 50) / n, 4),
        "mrr": round(sum(1.0 / x for x in ranks) / n, 4),
        "medr": round(float(statistics.median(ranks)), 1),
    }


def _avg_fold_metrics(fold_results: Sequence[dict], key: str) -> dict:
    sub = [fr[key] for fr in fold_results if fr.get(key) and fr[key].get("n", 0) > 0]
    if not sub:
        return {}
    out = {"n_total": sum(x["n"] for x in sub)}
    for m in ("r1", "r10", "r50", "mrr", "medr"):
        out[m] = round(sum(x[m] for x in sub) / len(sub), 4 if m != "medr" else 1)
    return out


def cmd_train_adapters(args) -> None:
    with open(resolve_path(args.folds_path), encoding="utf-8") as f:
        folds_info = json.load(f)
    with open(resolve_path(args.trajectories), encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    by_qid = {str(r["query_id"]): r for r in records}
    qrels_ev = load_qrels(os.path.join(args.qrels_dir, "qrels_evidence.txt"))

    retriever = FlatRetriever(
        index_glob=resolve_glob(args.index_glob),
        corpus_path=None,
        model_path=None,
    )
    all_qs = []
    for r in records:
        for c in r.get("tool_calls") or []:
            if c.get("name") == "search":
                q = (c.get("arguments") or {}).get("query") or (c.get("arguments") or {}).get("q")
                if q:
                    all_qs.append(str(q))
    subq_embs = load_subq_embs(args.subq_embs_path, all_qs, retriever=retriever, model_path=args.model_path)
    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))

    def encode_base(qs: Sequence[str]) -> torch.Tensor:
        return torch.stack([subq_embs[q] for q in qs])

    def doc_vecs(ds: Sequence[str]) -> torch.Tensor:
        return retriever.doc_vector(ds)

    # 先按折构造验证基准
    fold_vals: dict[int, dict] = {}
    for fm in folds_info["folds"]:
        fi = int(fm["fold"])
        val_recs = [by_qid[q] for q in fm["val_qids"] if q in by_qid]
        fold_vals[fi] = build_offline_val_benchmarks(val_recs, subq_embs, qrels_ev)

    # 基线 Base 离线指标
    base_folds = []
    for fm in folds_info["folds"]:
        fi = int(fm["fold"])
        base_folds.append(
            {
                k: evaluate_ranks_on_corpus(
                    fold_vals[fi][k],
                    encode_fn=encode_base,
                    corpus_emb=retriever.emb,
                    docid_to_pos=retriever._pos,
                    device=device,
                )
                for k in ("val_pos", "val_pos_ev", "val_hard")
            }
        )
    summary: dict[str, Any] = {
        "base": {k: _avg_fold_metrics(base_folds, k) for k in ("val_pos", "val_pos_ev", "val_hard")}
    }

    configs = [
        ("m2_lrat_cos", "lrat_filtered_all.jsonl", "cos", True),
        ("m3_lrat_chord", "lrat_filtered_all.jsonl", "chord", True),
        ("m3_lrat_comp_chord", "lrat_filtered_completed.jsonl", "chord", True),
        ("m3_naive_chord", "lrat_naive_all.jsonl", "chord", True),
        ("m4_d1_chord", "d1_all.jsonl", "chord", True),
    ]

    os.makedirs(args.out_dir, exist_ok=True)
    for name, fname, loss_type, in_batch in configs:
        t0 = time.time()
        fold_res = []
        for fm in folds_info["folds"]:
            fi = int(fm["fold"])
            spath = os.path.join(args.data_dir, f"fold{fi}", fname)
            if not os.path.isfile(spath):
                logger.warning("跳过 %s fold%d：缺少 %s", name, fi, spath)
                continue
            samps = load_samples([spath])
            torch.manual_seed(args.seed + fi)
            adapter = LoRAQueryAdapter(dim=int(retriever.emb.shape[1]), rank=args.rank)
            train_stat = train_adapter(
                samps,
                encode_queries=encode_base,
                doc_vectors=doc_vecs,
                adapter=adapter,
                epochs=args.epochs,
                lr=args.lr,
                weight_decay=args.weight_decay,
                batch_size=args.batch_size,
                tau=args.tau,
                loss_type=loss_type,
                in_batch_negatives=in_batch,
                max_negatives=9,
                device="cpu",
                seed=args.seed + fi,
            )
            ckpt_path = os.path.join(args.out_dir, name, f"fold{fi}.pt")
            save_adapter(adapter, ckpt_path, meta={"method": name, "fold": fi, "train": train_stat})

            loaded = load_adapter(ckpt_path)

            def _enc(qs: Sequence[str], _ad=loaded) -> torch.Tensor:
                with torch.no_grad():
                    return _ad(encode_base(qs))

            f_eval = {
                "fold": fi,
                "n_train": len(samps),
                "train_loss": train_stat["final"].get("loss"),
                "ckpt": ckpt_path,
            }
            for k in ("val_pos", "val_pos_ev", "val_hard"):
                f_eval[k] = evaluate_ranks_on_corpus(
                    fold_vals[fi][k],
                    encode_fn=_enc,
                    corpus_emb=retriever.emb,
                    docid_to_pos=retriever._pos,
                    device=device,
                )
            fold_res.append(f_eval)

        summary[name] = {
            "elapsed_sec": round(time.time() - t0, 2),
            "val_pos": _avg_fold_metrics(fold_res, "val_pos"),
            "val_pos_ev": _avg_fold_metrics(fold_res, "val_pos_ev"),
            "val_hard": _avg_fold_metrics(fold_res, "val_hard"),
            "folds": fold_res,
        }
        logger.info(
            "[%s] %.1fs | ValPos R@1=%.2f%% MRR=%.2f%% | ValPosEv R@1=%.2f%% MRR=%.2f%% | ValHard R@10=%.2f%% R@50=%.2f%% MedR=%.1f",
            name,
            summary[name]["elapsed_sec"],
            100 * summary[name]["val_pos"].get("r1", 0),
            100 * summary[name]["val_pos"].get("mrr", 0),
            100 * summary[name]["val_pos_ev"].get("r1", 0),
            100 * summary[name]["val_pos_ev"].get("mrr", 0),
            100 * summary[name]["val_hard"].get("r10", 0),
            100 * summary[name]["val_hard"].get("r50", 0),
            summary[name]["val_hard"].get("medr", 0),
        )

    out_json = os.path.join(args.out_dir, "offline_cv5_adapters.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    logger.info("5 折 LoRA16 离线汇总已写出: %s", out_json)


def cmd_train_m1_frozen(args) -> None:
    with open(resolve_path(args.folds_path), encoding="utf-8") as f:
        folds_info = json.load(f)
    with open(resolve_path(args.trajectories), encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    by_qid = {str(r["query_id"]): r for r in records}
    qrels_ev = load_qrels(os.path.join(args.qrels_dir, "qrels_evidence.txt"))

    base_retriever = FlatRetriever(
        index_glob=resolve_glob(args.index_glob),
        corpus_path=None,
        model_path=None,
    )
    all_qs = [
        str((c.get("arguments") or {}).get("query") or (c.get("arguments") or {}).get("q") or "")
        for r in records
        for c in (r.get("tool_calls") or [])
        if c.get("name") == "search"
    ]
    subq_embs = load_subq_embs(args.subq_embs_path, [q for q in all_qs if q], retriever=base_retriever, model_path=args.model_path)
    eval_device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))

    target_folds = [int(x) for x in args.folds] if args.folds else [int(fm["fold"]) for fm in folds_info["folds"]]
    fold_results = []
    os.makedirs(args.out_dir, exist_ok=True)

    for fm in folds_info["folds"]:
        fi = int(fm["fold"])
        if fi not in target_folds:
            continue
        t0 = time.time()
        spath = os.path.join(args.data_dir, f"fold{fi}", args.data_file)
        samps = load_samples([spath])
        ckpt_dir = os.path.join(args.out_dir, f"fold{fi}")

        if args.resume and os.path.isfile(os.path.join(ckpt_dir, "config.json")):
            logger.info("M1-Frozen fold%d 复用已有模型: %s", fi, ckpt_dir)
            ret = FlatRetriever(
                index_glob=resolve_glob(args.index_glob),
                corpus_path=None,
                model_path=ckpt_dir,
                device=args.device,
                dtype="float16",
                max_length=128,
            )
            train_stat = {"resumed": True}
        else:
            ret = FlatRetriever(
                index_glob=resolve_glob(args.index_glob),
                corpus_path=None,
                model_path=resolve_path(args.model_path),
                device=args.device,
                dtype=args.train_dtype,
                max_length=128,
            )
            train_stat = finetune_lrat(
                samps,
                ret,
                epochs=args.epochs,
                lr=args.lr,
                weight_decay=args.weight_decay,
                batch_size=args.batch_size,
                micro_batch=args.micro_batch,
                tau=args.tau,
                group_size=args.group_size,
                max_query_len=128,
                doc_from_index=True,
                in_batch_negatives=True,
                warmup_ratio=args.warmup_ratio,
                max_grad_norm=args.max_grad_norm,
                train_dtype=args.train_dtype,
                seed=args.seed + fi,
            )
            save_model(ret, ckpt_dir, half=True)

        val_recs = [by_qid[q] for q in fm["val_qids"] if q in by_qid]
        val_benches = build_offline_val_benchmarks(val_recs, subq_embs, qrels_ev)

        def _enc_m1(qs: Sequence[str], _r=ret) -> torch.Tensor:
            return _r.encode_raw(qs, mode="query")

        f_eval = {
            "fold": fi,
            "n_train": len(samps),
            "elapsed_sec": round(time.time() - t0, 1),
            "ckpt_dir": ckpt_dir,
            "train": train_stat,
        }
        for k in ("val_pos", "val_pos_ev", "val_hard"):
            f_eval[k] = evaluate_ranks_on_corpus(
                val_benches[k],
                encode_fn=_enc_m1,
                corpus_emb=base_retriever.emb,
                docid_to_pos=base_retriever._pos,
                device=eval_device,
            )
        fold_results.append(f_eval)
        logger.info(
            "[M1-Frozen fold%d] %.1fs | ValPos R@1=%.2f%% MRR=%.2f%% | ValPosEv R@1=%.2f%% MRR=%.2f%% | ValHard R@10=%.2f%% R@50=%.2f%% MedR=%.1f",
            fi,
            f_eval["elapsed_sec"],
            100 * f_eval["val_pos"].get("r1", 0),
            100 * f_eval["val_pos"].get("mrr", 0),
            100 * f_eval["val_pos_ev"].get("r1", 0),
            100 * f_eval["val_pos_ev"].get("mrr", 0),
            100 * f_eval["val_hard"].get("r10", 0),
            100 * f_eval["val_hard"].get("r50", 0),
            f_eval["val_hard"].get("medr", 0),
        )
        del ret
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    out = {
        "method": args.tag,
        "data_file": args.data_file,
        "lr": args.lr,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "tau": args.tau,
        "val_pos": _avg_fold_metrics(fold_results, "val_pos"),
        "val_pos_ev": _avg_fold_metrics(fold_results, "val_pos_ev"),
        "val_hard": _avg_fold_metrics(fold_results, "val_hard"),
        "folds": fold_results,
    }
    out_json = os.path.join(args.out_dir, "offline_cv5_m1_frozen.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    logger.info("M1-Frozen 离线汇总已写出: %s", out_json)


def cmd_eval_cv5(args) -> None:
    with open(resolve_path(args.folds_path), encoding="utf-8") as f:
        folds_info = json.load(f)

    target_folds = [int(x) for x in args.folds] if args.folds else [int(fm["fold"]) for fm in folds_info["folds"]]
    merged_records: list[dict] = []
    total_elapsed = 0.0
    os.makedirs(args.out_dir, exist_ok=True)

    for fi in target_folds:
        val_qids_path = os.path.join(args.data_dir, f"fold{fi}", "val_qids.json")
        fold_out = os.path.join(args.out_dir, f"fold{fi}")
        os.makedirs(fold_out, exist_ok=True)

        if args.kind == "adapter":
            model_path = resolve_path(args.base_model_path)
            adapter_path = os.path.join(args.ckpt_dir, f"fold{fi}.pt")
        elif args.kind == "model":
            model_path = os.path.join(args.ckpt_dir, f"fold{fi}")
            adapter_path = None
        else:
            raise ValueError(f"未知 kind: {args.kind}")

        eval_ns = argparse.Namespace(
            queries=args.queries,
            query_ids_file=val_qids_path,
            qrels_dir=args.qrels_dir,
            limit=0,
            offset=0,
            batch_size=args.batch_size,
            workers=args.workers,
            out=fold_out,
            max_turns=args.max_turns,
            max_concurrency=args.max_concurrency,
            topk=args.topk,
            preview_tokens=args.preview_tokens,
            retriever_url=None,
            serve_port=args.serve_port,
            index_glob=args.index_glob,
            corpus_path=args.corpus_path,
            model_path=model_path,
            adapter_path=adapter_path,
            device=args.device,
            llm_kind="openai",
            llm_base_url=args.llm_base_url,
            llm_model=args.llm_model,
            harness=args.harness,
            llm_api_key=args.llm_api_key,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            rpm=args.rpm,
            resume=True,
        )
        logger.info("===== 开始在线评测 %s | fold%d (adapter=%s, model=%s) =====", args.name, fi, adapter_path, model_path)
        res = asyncio.run(run_eval(eval_ns))
        recs = res["records"]
        summ = res["summary"]
        total_elapsed += float(summ.get("elapsed_sec", 0.0))

        with open(os.path.join(fold_out, "trajectories.jsonl"), "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        with open(os.path.join(fold_out, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summ, f, ensure_ascii=False, indent=2)
        write_report(summ, os.path.join(fold_out, "report.md"))

        merged_records.extend(recs)
        logger.info(
            "fold%d 完成: n=%d EM=%.2f%% EvRecall=%.2f%% BrowsedRecall=%.2f%%",
            fi,
            summ["n"],
            100 * summ["em"],
            100 * (summ["retrieval"].get("evidence_recall_macro") or 0.0),
            100 * (summ["retrieval"].get("evidence_recall_browsed") or 0.0),
        )

    # 合并所有已完成的折写出到 args.out_dir（看板可直接查看）
    by_qid: dict[str, dict] = {}
    for fm in folds_info["folds"]:
        fi = int(fm["fold"])
        tpath = os.path.join(args.out_dir, f"fold{fi}", "trajectories.jsonl")
        if os.path.isfile(tpath):
            with open(tpath, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        rec = json.loads(line)
                        by_qid[str(rec["query_id"])] = rec

    all_recs = [by_qid[k] for k in sorted(by_qid.keys())]
    if all_recs:
        merged_summary = summarize_records(
            all_recs,
            elapsed=total_elapsed,
            workers=args.workers,
            batch_size=args.batch_size,
            per_worker=max(1, args.batch_size // max(args.workers, 1)),
            concurrency=args.max_concurrency or max(1, args.batch_size // max(args.workers, 1)),
            config_meta={"method": args.name, "kind": args.kind, "folds_done": len(all_recs)},
        )
        with open(os.path.join(args.out_dir, "trajectories.jsonl"), "w", encoding="utf-8") as f:
            for r in all_recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(merged_summary, f, ensure_ascii=False, indent=2)
        write_report(merged_summary, os.path.join(args.out_dir, "report.md"))
        logger.info(
            "===== 合并报告 (%s, %d 题): EM=%.2f%% ContainsGold=%.2f%% EvRecallMacro=%.2f%% BrowsedRecall=%.2f%% =====",
            args.name,
            merged_summary["n"],
            100 * merged_summary["em"],
            100 * merged_summary["contains_gold"],
            100 * (merged_summary["retrieval"].get("evidence_recall_macro") or 0.0),
            100 * (merged_summary["retrieval"].get("evidence_recall_browsed") or 0.0),
        )


def main() -> None:
    load_env()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    ap = argparse.ArgumentParser(description="5 折冻结索引训练与在线评测统一工具")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("train-adapters")
    p1.add_argument("--trajectories", default="runs/bc_base_830/trajectories.jsonl")
    p1.add_argument("--folds-path", default="runs/cv5_830/folds.json")
    p1.add_argument("--data-dir", default="runs/cv5_830/data")
    p1.add_argument("--qrels-dir", default="data/browsecomp_plus/processed")
    p1.add_argument("--index-glob", default=env("ISP_INDEX_GLOB"))
    p1.add_argument("--model-path", default=env("ISP_MODEL_PATH"))
    p1.add_argument("--subq-embs-path", default="/tmp/bc_base_830_subq_embs.pt")
    p1.add_argument("--out-dir", default="runs/cv5_830/adapters")
    p1.add_argument("--rank", type=int, default=16)
    p1.add_argument("--epochs", type=int, default=3)
    p1.add_argument("--lr", type=float, default=3e-4)
    p1.add_argument("--weight-decay", type=float, default=1e-2)
    p1.add_argument("--batch-size", type=int, default=64)
    p1.add_argument("--tau", type=float, default=0.05)
    p1.add_argument("--seed", type=int, default=2025)

    p2 = sub.add_parser("train-m1-frozen")
    p2.add_argument("--tag", default="m1_frozen")
    p2.add_argument("--trajectories", default="runs/bc_base_830/trajectories.jsonl")
    p2.add_argument("--folds-path", default="runs/cv5_830/folds.json")
    p2.add_argument("--data-dir", default="runs/cv5_830/data")
    p2.add_argument("--data-file", default="lrat_filtered_all.jsonl")
    p2.add_argument("--qrels-dir", default="data/browsecomp_plus/processed")
    p2.add_argument("--index-glob", default=env("ISP_INDEX_GLOB"))
    p2.add_argument("--model-path", default=env("ISP_MODEL_PATH"))
    p2.add_argument("--subq-embs-path", default="/tmp/bc_base_830_subq_embs.pt")
    p2.add_argument("--out-dir", default="runs/cv5_830/models/m1_frozen")
    p2.add_argument("--device", default=env("ISP_DEVICE", "auto"))
    p2.add_argument("--train-dtype", default="float32", choices=["bfloat16", "float32"])
    p2.add_argument("--epochs", type=int, default=2)
    p2.add_argument("--lr", type=float, default=1e-6)
    p2.add_argument("--weight-decay", type=float, default=0.0)
    p2.add_argument("--batch-size", type=int, default=32)
    p2.add_argument("--micro-batch", type=int, default=8)
    p2.add_argument("--tau", type=float, default=0.02)
    p2.add_argument("--group-size", type=int, default=10)
    p2.add_argument("--warmup-ratio", type=float, default=0.1)
    p2.add_argument("--max-grad-norm", type=float, default=1.0)
    p2.add_argument("--folds", nargs="*", type=int, default=[])
    p2.add_argument("--resume", action="store_true")
    p2.add_argument("--seed", type=int, default=2025)

    p3 = sub.add_parser("eval-cv5")
    p3.add_argument("--name", required=True)
    p3.add_argument("--kind", required=True, choices=["adapter", "model"])
    p3.add_argument("--ckpt-dir", required=True)
    p3.add_argument("--out-dir", required=True)
    p3.add_argument("--folds", nargs="*", type=int, default=[])
    p3.add_argument("--folds-path", default="runs/cv5_830/folds.json")
    p3.add_argument("--data-dir", default="runs/cv5_830/data")
    p3.add_argument("--queries", default=env("ISP_QUERIES", "data/browsecomp_plus/processed/queries.jsonl"))
    p3.add_argument("--qrels-dir", default=env("ISP_QRELS_DIR", "data/browsecomp_plus/processed"))
    p3.add_argument("--index-glob", default=env("ISP_INDEX_GLOB"))
    p3.add_argument("--corpus-path", default=env("ISP_CORPUS_PATH"))
    p3.add_argument("--base-model-path", default=env("ISP_MODEL_PATH"))
    p3.add_argument("--device", default=env("ISP_DEVICE", "auto"))
    p3.add_argument("--serve-port", type=int, default=0)
    p3.add_argument("--workers", type=int, default=4)
    p3.add_argument("--batch-size", type=int, default=16)
    p3.add_argument("--max-concurrency", type=int, default=4)
    p3.add_argument("--max-turns", type=int, default=50)
    p3.add_argument("--topk", type=int, default=10)
    p3.add_argument("--preview-tokens", type=int, default=64)
    p3.add_argument("--llm-base-url", default=env("ISP_LLM_BASE_URL"))
    p3.add_argument("--llm-model", default=env("ISP_LLM_MODEL", "hy4-flash"))
    p3.add_argument("--harness", default=env("ISP_HARNESS", "auto"))
    p3.add_argument("--llm-api-key", default=env("ISP_LLM_API_KEY"))
    p3.add_argument("--temperature", type=float, default=float(env("ISP_TEMPERATURE", 0.0)))
    p3.add_argument("--max-tokens", type=int, default=int(env("ISP_MAX_TOKENS", 16384)))
    p3.add_argument("--rpm", type=float, default=float(env("ISP_LLM_RPM", 120)))

    args = ap.parse_args()
    if args.cmd == "train-adapters":
        cmd_train_adapters(args)
    elif args.cmd == "train-m1-frozen":
        cmd_train_m1_frozen(args)
    elif args.cmd == "eval-cv5":
        cmd_eval_cv5(args)


if __name__ == "__main__":
    main()
