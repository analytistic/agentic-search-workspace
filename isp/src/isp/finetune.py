"""检索器微调：对齐官方 LRAT (Yuqi-Zhou/LRAT FlagEmbedding) 的加权 In-Batch InfoNCE 训练。

支持两种模式：
  - `doc_from_index=True`（冻结索引 Query-side 全参微调）：文档向量直接从现有索引取，零建库开销；
  - `doc_from_index=False`（原版双塔全参微调）：两侧同时更新，训完必须调用 `reencode_index` 重建全库索引。

训练目标严格对齐官方 LRAT (`FlagEmbedding/finetune/embedder/decoder_only/base/modeling.py`)：
  - 每个 batch 内 `B` 条样本各配 `group_size = 10`（1 正 + 9 局部负例，不足 9 个则有放回补足）；
  - `in_batch_negatives=True` 时打分矩阵为 `(B, B * group_size)`，包含局部负例 + 批内其他样本的正负文档；
  - 温度 `tau = 0.02`，样本权重 `reweight_rate` 按 `(per_sample * w).sum() / w.sum()` 归一；
  - 持久化 AdamW + 线性 warmup (`warmup_ratio=0.1`) + 线性衰减 + 梯度裁剪 (`max_grad_norm=1.0`)。
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
import math
import os
import pickle
import random
from typing import Iterable, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)


def freeze_below(model, n: int) -> int:
    """冻结底部 n 层 transformer 和词嵌入，返回剩余可训参数量。"""
    layers = getattr(model, "layers", None)
    if layers is None:
        layers = model.model.layers
    for i, layer in enumerate(layers):
        if i < n:
            for p in layer.parameters():
                p.requires_grad_(False)
    emb = getattr(model, "embed_tokens", None)
    if emb is None and n > 0:
        emb = model.model.embed_tokens
    if emb is not None and n > 0:
        for p in emb.parameters():
            p.requires_grad_(False)
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _encode(retriever, texts: Sequence[str], *, max_len: int):
    """带梯度的编码（训练不能走 no_grad）。返回已 L2 归一化的 float32 向量。"""
    from .retriever import last_token_pool

    tok, model, device = retriever._tokenizer, retriever._model, retriever._device
    inputs = tok(
        list(texts), max_length=max_len, padding=True, truncation=True, return_tensors="pt"
    ).to(device)
    hidden = model(**inputs).last_hidden_state
    emb = last_token_pool(hidden, inputs["attention_mask"])
    return F.normalize(emb.float(), p=2, dim=-1)


def _sample_group_docids(sample, group_size: int, rng: random.Random) -> list[str]:
    """对齐官方 FlagEmbedding `AbsDataset.py`：1 正 + (group_size - 1) 局部负例，不足则有放回补足。"""
    pos = str(sample.positive)
    negs = [str(d) for d in sample.negatives if str(d) != pos]
    n_neg = max(group_size - 1, 0)
    if n_neg == 0 or not negs:
        return [pos]
    if len(negs) < n_neg:
        num = math.ceil(n_neg / len(negs))
        picked = rng.sample(negs * num, n_neg)
    else:
        picked = rng.sample(negs, n_neg)
    return [pos] + picked


def _prepare_model_dtype(model, train_dtype: str) -> None:
    if train_dtype == "bfloat16":
        if next(model.parameters()).dtype != torch.bfloat16:
            model.to(dtype=torch.bfloat16)
    elif train_dtype == "float32":
        if next(model.parameters()).dtype != torch.float32:
            model.float()
    else:
        raise ValueError(f"不支持的 train_dtype: {train_dtype!r}（仅支持 'bfloat16' / 'float32'）")


def _lr_factor(step: int, total_steps: int, warmup_steps: int) -> float:
    if total_steps <= 0:
        return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(max(warmup_steps, 1))
    rem = max(total_steps - warmup_steps, 1)
    prog = float(step - warmup_steps) / float(rem)
    return max(0.0, 1.0 - prog)


def _compute_contrastive_logits(
    qe: torch.Tensor,
    de: torch.Tensor,
    *,
    tau: float,
    loss_type: str = "cos",
) -> torch.Tensor:
    """计算 L2 归一化 query `(m, D)` 与候选文档 `(M, D)` 的对比 logits。

    - `"cos"`: 余弦相似度 `(qe @ de.T) / tau`
    - `"chord"`: 单位球面弦距离 `-||qe - de||_2 / tau`（与 adapter.py `_pairwise_logits` 严格一致）
    """
    if loss_type == "cos":
        return (qe @ de.T) / tau
    if loss_type == "chord":
        diff = qe.unsqueeze(1) - de.unsqueeze(0)
        dist = torch.sqrt((diff * diff).sum(dim=-1).clamp_min(1e-12))
        return -dist / tau
    raise ValueError(f"未知 loss_type: {loss_type!r}（仅支持 'cos' / 'chord'）")


def _mask_duplicate_positives(
    logits: torch.Tensor,
    micro: Sequence,
    target_cols: Sequence[int],
    col_docids: Sequence[str],
) -> torch.Tensor:
    """屏蔽批内其他位置出现的同组正例重复列，避免 false-negative 冲突或 chord 零距离梯度爆炸。"""
    masked = logits
    need_clone = True
    for r, (s, tgt) in enumerate(zip(micro, target_cols)):
        group_pos = {str(s.positive)} | {str(d) for d in getattr(s, "positives", ()) or ()}
        for c, docid in enumerate(col_docids):
            if c != tgt and docid in group_pos:
                if need_clone:
                    masked = logits.clone()
                    need_clone = False
                masked[r, c] = float("-inf")
    return masked


def finetune_lrat(
    samples: Sequence,
    retriever,
    *,
    epochs: int = 2,
    lr: float = 1e-6,
    weight_decay: float = 0.0,
    batch_size: int = 32,
    micro_batch: int = 8,
    tau: float = 0.02,
    loss_type: str = "cos",
    group_size: int = 10,
    max_query_len: int = 128,
    max_doc_len: int = 512,
    doc_from_index: bool = True,
    in_batch_negatives: bool = True,
    warmup_ratio: float = 0.1,
    max_grad_norm: float = 1.0,
    train_dtype: str = "float32",
    gradient_checkpointing: bool = False,
    seed: int = 2025,
) -> dict:
    """多 epoch 官方 LRAT 风格微调（单一 AdamW + warmup/linear decay + In-Batch InfoNCE）。

    当 `doc_from_index=True` 且 `in_batch_negatives=True` 时，批内所有 `B * group_size` 个文档向量
    直接从冻结索引查表，单次即可与当前 micro-batch 的 query 向量计算完整 `(mb, B * group_size)`
    In-Batch InfoNCE 梯度，数学上严格等价于全 batch 同步计算且显存极低。
    """
    if retriever._model is None:
        raise ValueError("微调需要编码器：构造 FlatRetriever 时给 model_path")
    if not doc_from_index and retriever.corpus is None:
        raise ValueError("文档侧也训练时需要语料：构造 FlatRetriever 时给 corpus_path")
    if not samples:
        raise ValueError("没有样本可训")

    model = retriever._model
    device = retriever._device
    if device.type == "cpu" and train_dtype == "bfloat16":
        train_dtype = "float32"
    _prepare_model_dtype(model, train_dtype)
    if hasattr(model, "config"):
        model.config.use_cache = False
    if gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)

    steps_per_epoch = max(1, math.ceil(len(samples) / max(batch_size, 1)))
    total_steps = steps_per_epoch * max(epochs, 1)
    warmup_steps = int(total_steps * warmup_ratio)
    rng = random.Random(seed)

    global_step = 0
    history = []

    model.train()
    for ep in range(1, epochs + 1):
        order = list(range(len(samples)))
        rng.shuffle(order)

        ep_loss = 0.0
        ep_correct = 0
        ep_total = 0
        ep_steps = 0

        for start in range(0, len(order), batch_size):
            batch = [samples[idx] for idx in order[start : start + batch_size]]
            if not batch:
                continue

            cur_lr = lr * _lr_factor(global_step, total_steps, warmup_steps)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            opt.zero_grad()

            # 为整批采样固定大小的 group_ids（与 FlagEmbedding 一致）
            batch_groups: list[list[str]] = []
            valid_batch: list = []
            for s in batch:
                g = _sample_group_docids(s, group_size=group_size, rng=rng)
                if len(g) >= 2:
                    batch_groups.append(g)
                    valid_batch.append(s)
            if not valid_batch:
                continue

            batch_weights = [float(getattr(s, "weight", 1.0)) for s in valid_batch]
            batch_weight_sum = max(sum(batch_weights), 1e-12)

            if doc_from_index and in_batch_negatives:
                # 冻结索引下的精确全批 In-Batch InfoNCE：所有 B * group_size 文档一次查表
                flat_all = [d for g in batch_groups for d in g]
                offsets = []
                col = 0
                for g in batch_groups:
                    offsets.append(col)
                    col += len(g)
                de_all = F.normalize(retriever.doc_vector(flat_all).to(device=device, dtype=torch.float32), p=2, dim=-1)

                for mstart in range(0, len(valid_batch), micro_batch):
                    mend = min(mstart + micro_batch, len(valid_batch))
                    micro = valid_batch[mstart:mend]
                    q_texts = [f"{retriever.instruction} {s.query}" for s in micro]
                    qe = _encode(retriever, q_texts, max_len=max_query_len)
                    logits = _compute_contrastive_logits(qe, de_all, tau=tau, loss_type=loss_type)
                    tgt_cols = offsets[mstart:mend]
                    logits = _mask_duplicate_positives(logits, micro, tgt_cols, flat_all)
                    targets = torch.tensor(tgt_cols, dtype=torch.long, device=device)
                    per_sample = F.cross_entropy(logits, targets, reduction="none")
                    w = torch.tensor(batch_weights[mstart:mend], dtype=torch.float32, device=device)
                    loss_scaled = (per_sample * w).sum() / batch_weight_sum
                    loss_scaled.backward()

                    with torch.no_grad():
                        ep_correct += int((logits.argmax(dim=1) == targets).sum().item())
                    ep_loss += float(per_sample.sum().item())
                    ep_total += len(micro)
            else:
                # 双塔模式（或关闭 in_batch_negatives 时）：按 micro_batch 计算梯度
                for mstart in range(0, len(valid_batch), micro_batch):
                    mend = min(mstart + micro_batch, len(valid_batch))
                    micro = valid_batch[mstart:mend]
                    mgroups = batch_groups[mstart:mend]
                    q_texts = [f"{retriever.instruction} {s.query}" for s in micro]
                    flat_ids = [d for g in mgroups for d in g]
                    offsets = []
                    col = 0
                    for g in mgroups:
                        offsets.append(col)
                        col += len(g)

                    qe = _encode(retriever, q_texts, max_len=max_query_len)
                    if doc_from_index:
                        de = F.normalize(retriever.doc_vector(flat_ids).to(device=device, dtype=torch.float32), p=2, dim=-1)
                    else:
                        de = _encode(retriever, [retriever.corpus.get(d) for d in flat_ids], max_len=max_doc_len)

                    logits = _compute_contrastive_logits(qe, de, tau=tau, loss_type=loss_type)
                    if not in_batch_negatives:
                        mask = torch.zeros_like(logits, dtype=torch.bool)
                        for r, g in enumerate(mgroups):
                            mask[r, offsets[r] : offsets[r] + len(g)] = True
                        logits = logits.masked_fill(~mask, float("-inf"))
                    else:
                        logits = _mask_duplicate_positives(logits, micro, offsets, flat_ids)

                    targets = torch.tensor(offsets, dtype=torch.long, device=device)
                    per_sample = F.cross_entropy(logits, targets, reduction="none")
                    w = torch.tensor(batch_weights[mstart:mend], dtype=torch.float32, device=device)
                    loss_scaled = (per_sample * w).sum() / batch_weight_sum
                    loss_scaled.backward()

                    with torch.no_grad():
                        ep_correct += int((logits.argmax(dim=1) == targets).sum().item())
                    ep_loss += float(per_sample.sum().item())
                    ep_total += len(micro)

            if max_grad_norm and max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm)
            opt.step()
            opt.zero_grad()
            global_step += 1
            ep_steps += 1

        ep_stat = {
            "epoch": ep,
            "n": ep_total,
            "steps": ep_steps,
            "loss": round(ep_loss / max(ep_total, 1), 4),
            "acc": round(ep_correct / max(ep_total, 1), 4),
        }
        history.append(ep_stat)
        logger.info("LRAT finetune epoch %d/%d: %s", ep, epochs, ep_stat)

    model.eval()
    return {
        "epochs": epochs,
        "total_steps": global_step,
        "doc_from_index": doc_from_index,
        "in_batch_negatives": in_batch_negatives,
        "train_dtype": train_dtype,
        "loss_type": loss_type,
        "lr": lr,
        "tau": tau,
        "batch_size": batch_size,
        "group_size": group_size,
        "final": history[-1] if history else {},
        "history": history,
    }


def finetune_epoch(
    samples: Sequence,
    retriever,
    *,
    lr: float = 1e-6,
    weight_decay: float = 0.0,
    batch_size: int = 32,
    micro_batch: int = 8,
    tau: float = 0.02,
    loss_type: str = "cos",
    max_query_len: int = 128,
    max_doc_len: int = 512,
    max_negatives: int = 9,
    doc_from_index: bool = True,
    in_batch_negatives: bool = True,
    train_dtype: str = "float32",
) -> dict:
    """单 epoch 入口（向后兼容旧调用方）。"""
    res = finetune_lrat(
        samples,
        retriever,
        epochs=1,
        lr=lr,
        weight_decay=weight_decay,
        batch_size=batch_size,
        micro_batch=micro_batch,
        tau=tau,
        loss_type=loss_type,
        group_size=max_negatives + 1,
        max_query_len=max_query_len,
        max_doc_len=max_doc_len,
        doc_from_index=doc_from_index,
        in_batch_negatives=in_batch_negatives,
        warmup_ratio=0.0,
        train_dtype=train_dtype,
    )
    fin = res.get("final") or {}
    return {
        "n": fin.get("n", 0),
        "steps": fin.get("steps", 0),
        "loss": fin.get("loss", 0.0),
        "acc": fin.get("acc", 0.0),
    }


def save_model(retriever, out_dir: str, half: bool = True) -> str:
    """把微调后的编码器落盘，目录结构和原始 Qwen3-Embedding 一致，可直接被加载。"""
    os.makedirs(out_dir, exist_ok=True)
    model = retriever._model
    if half and next(model.parameters()).dtype == torch.float32:
        model.to(dtype=torch.bfloat16)
    model.save_pretrained(out_dir)
    retriever._tokenizer.save_pretrained(out_dir)
    logger.info("编码器已保存: %s (%s)", out_dir, next(model.parameters()).dtype)
    return out_dir


def reencode_index(
    retriever,
    out_dir: str,
    *,
    shard_size: int = 25049,
    batch_size: int = 32,
    max_doc_len: Optional[int] = None,
) -> list[str]:
    """用当前编码器重编码整个语料，写成 Tevatron 分片 pkl。"""
    import pyarrow.parquet as pq

    if retriever._model is None or retriever.corpus is None:
        raise ValueError("重建索引需要编码器和语料")
    os.makedirs(out_dir, exist_ok=True)
    retriever._model.eval()

    path = os.path.abspath(retriever.corpus.path)
    files = (
        sorted(glob.glob(os.path.join(path, "**", "*.parquet"), recursive=True))
        if os.path.isdir(path)
        else [path]
    )

    buf_vecs: list[np.ndarray] = []
    buf_ids: list[str] = []
    out_paths: list[str] = []
    shard = 1
    total = 0

    def flush() -> None:
        nonlocal buf_vecs, buf_ids, shard
        if not buf_ids:
            return
        p = os.path.join(out_dir, f"corpus.shard{shard}_of_X.pkl")
        with open(p, "wb") as f:
            pickle.dump((np.vstack(buf_vecs), buf_ids), f)
        out_paths.append(p)
        logger.info("写出分片 %s: %d 条", p, len(buf_ids))
        buf_vecs, buf_ids = [], []
        shard += 1

    for fp in files:
        pf = pq.ParquetFile(fp)
        for rb in pf.iter_batches(batch_size=batch_size, columns=["docid", "text"]):
            docids = [str(x) for x in rb.column("docid").to_pylist()]
            texts = [str(x) for x in rb.column("text").to_pylist()]
            with torch.no_grad():
                emb = _encode(retriever, texts, max_len=max_doc_len or retriever.max_length)
            buf_vecs.append(emb.cpu().numpy().astype(np.float32))
            buf_ids.extend(docids)
            total += len(docids)
            if len(buf_ids) >= shard_size:
                flush()
    flush()
    logger.info("索引重建完成: %d 条, %d 个分片", total, len(out_paths))
    return out_paths


def load_samples(paths: Iterable[str]) -> list:
    from .training import QuerySample

    out = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                d = json.loads(line)
                pos = d.get("positive") or d.get("pos_id")
                if isinstance(pos, list):
                    pos = pos[0]
                negs = d.get("negatives") if "negatives" in d else d.get("neg_id", [])
                weight = float(d.get("weight", d.get("reweight_rate", 1.0)))
                out.append(
                    QuerySample(
                        query=d["query"],
                        positive=str(pos),
                        negatives=[str(x) for x in negs],
                        prompt=d.get("prompt", ""),
                        turn=int(d.get("turn", d.get("search_turn", -1))),
                        positives=[str(x) for x in d.get("positives", d.get("group_pos_ids", [pos]))],
                        post_browse_reasoning=d.get("post_browse_reasoning"),
                        weight=weight,
                    )
                )
    return out


def main() -> None:
    from .envfile import env, load_env
    from .eval import resolve_glob, resolve_path
    from .retriever import FlatRetriever
    from .training import apply_length_weights, samples_from_eval

    load_env()
    ap = argparse.ArgumentParser(description="用轨迹正负样本微调检索器（对齐官方 LRAT）")
    ap.add_argument("--samples", nargs="+", default=[], help="samples.jsonl 或 lrat_*.jsonl 文件列表")
    ap.add_argument("--trajectories", nargs="+", default=[], help="直接从 eval 的 trajectories.jsonl 挖样本")
    ap.add_argument("--index-glob", default=env("ISP_INDEX_GLOB"), required=not env("ISP_INDEX_GLOB"))
    ap.add_argument("--corpus-path", default=env("ISP_CORPUS_PATH"))
    ap.add_argument("--model-path", default=env("ISP_MODEL_PATH"), required=not env("ISP_MODEL_PATH"))
    ap.add_argument("--device", default=env("ISP_DEVICE", "auto"))
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--micro-batch", type=int, default=8)
    ap.add_argument("--tau", type=float, default=0.02)
    ap.add_argument("--loss-type", default="cos", choices=["cos", "chord"])
    ap.add_argument("--group-size", type=int, default=10)
    ap.add_argument("--warmup-ratio", type=float, default=0.1)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--train-dtype", default="float32", choices=["bfloat16", "float32"])
    ap.add_argument("--max-doc-len", type=int, default=512)
    ap.add_argument("--freeze-below", type=int, default=0)
    ap.add_argument("--both-towers", action="store_true", help="两侧同时微调（默认仅训 query 侧、冻结索引）")
    ap.add_argument("--no-in-batch", action="store_true", help="关闭 In-Batch 负例（消融用）")
    ap.add_argument("--length-weight", action="store_true", help="按 post-browse reasoning 长度加权")
    ap.add_argument("--gradient-checkpointing", action="store_true")
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--out-model", default=None, help="微调后编码器保存目录")
    ap.add_argument("--out-index-dir", default=None, help="重建索引的输出目录")
    args = ap.parse_args()

    if not args.samples and not args.trajectories:
        raise SystemExit("至少提供 --samples 或 --trajectories 之一")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    doc_from_index = not args.both_towers
    retriever = FlatRetriever(
        index_glob=resolve_glob(args.index_glob),
        corpus_path=resolve_path(args.corpus_path) if args.corpus_path else None,
        model_path=resolve_path(args.model_path),
        device=args.device,
        dtype=args.train_dtype,
        max_length=args.max_doc_len,
    )
    samples = load_samples(args.samples)
    for tpath in args.trajectories:
        samples.extend(samples_from_eval(resolve_path(tpath)))
    if args.length_weight:
        samples = apply_length_weights(samples)
    logger.info(
        "样本 %d 条 (doc_from_index=%s, in_batch=%s, dtype=%s)",
        len(samples),
        doc_from_index,
        not args.no_in_batch,
        args.train_dtype,
    )
    if not samples:
        raise SystemExit("未挖到任何可用样本")

    if args.freeze_below > 0:
        n_train = freeze_below(retriever._model, args.freeze_below)
        logger.info("冻结底部 %d 层，剩余可训参数 %d", args.freeze_below, n_train)

    stats = finetune_lrat(
        samples,
        retriever,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        batch_size=args.batch_size,
        micro_batch=args.micro_batch,
        tau=args.tau,
        loss_type=args.loss_type,
        group_size=args.group_size,
        max_doc_len=args.max_doc_len,
        doc_from_index=doc_from_index,
        in_batch_negatives=not args.no_in_batch,
        warmup_ratio=args.warmup_ratio,
        max_grad_norm=args.max_grad_norm,
        train_dtype=args.train_dtype,
        gradient_checkpointing=args.gradient_checkpointing,
        seed=args.seed,
    )
    logger.info("训练完成: %s", stats)

    if args.out_model:
        save_model(retriever, args.out_model)
    if args.out_index_dir:
        paths = reencode_index(retriever, args.out_index_dir, max_doc_len=args.max_doc_len)
        logger.info("新索引: %s", paths)


if __name__ == "__main__":
    main()
