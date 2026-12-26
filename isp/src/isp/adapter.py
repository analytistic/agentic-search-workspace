"""query 侧 adapter：只改 query 向量，doc 侧和索引全程冻结。

支持两种残差结构（均零初始化输出层，起点与底座检索器完全等价）：
  - `QueryAdapter`：全秩残差线性层 `normalize(e_q + alpha * (W e_q + b))`
  - `LoRAQueryAdapter`：低秩无偏置残差 `normalize(e_q + alpha * up(down(e_q)))`（rank=16 时仅 32K 参数）

支持两种对比目标：
  - `"chord"`（推荐，弦距离 InfoNCE）：`logits = -||q - d||_2 / tau`，球面唯一严格极值在 `q* = d+`，零正交漂移，推理严格等价内积；
  - `"cos"`（标准余弦 InfoNCE）：`logits = (q · d) / tau`。
"""

from __future__ import annotations

import logging
import math
import os
import random
from typing import Callable, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class QueryAdapter(nn.Module):
    """残差式线性 adapter，输入输出同维。"""

    adapter_type = "linear"

    def __init__(self, dim: int = 1024, alpha: float = 1.0) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim, bias=True)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        self.dim = dim
        self.alpha = alpha

    def forward(self, emb: torch.Tensor) -> torch.Tensor:
        delta = self.proj(emb)
        return F.normalize(emb + self.alpha * delta, p=2, dim=-1)

    def extra_repr(self) -> str:
        return f"dim={self.dim}, alpha={self.alpha}"


class LoRAQueryAdapter(nn.Module):
    """低秩无偏置残差 adapter：`normalize(e + alpha * up(down(e)))`，零初始化 `up`。"""

    adapter_type = "lora"

    def __init__(self, dim: int = 1024, rank: int = 16, alpha: float = 1.0) -> None:
        super().__init__()
        self.down = nn.Linear(dim, rank, bias=False)
        self.up = nn.Linear(rank, dim, bias=False)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)
        self.dim = dim
        self.rank = rank
        self.alpha = alpha

    def forward(self, emb: torch.Tensor) -> torch.Tensor:
        delta = self.up(self.down(emb))
        return F.normalize(emb + self.alpha * delta, p=2, dim=-1)

    def extra_repr(self) -> str:
        return f"dim={self.dim}, rank={self.rank}, alpha={self.alpha}"


AdapterModule = Union[QueryAdapter, LoRAQueryAdapter]


def save_adapter(adapter: AdapterModule, path: str, meta: Optional[dict] = None) -> str:
    """落盘：state_dict + 结构类型 + 维度/秩/alpha，供检索服务直接 load。"""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    payload = {
        "adapter_type": getattr(adapter, "adapter_type", "linear"),
        "state_dict": {k: v.detach().cpu() for k, v in adapter.state_dict().items()},
        "dim": adapter.dim,
        "alpha": adapter.alpha,
        "meta": dict(meta or {}),
    }
    if isinstance(adapter, LoRAQueryAdapter):
        payload["rank"] = adapter.rank
    torch.save(payload, path)
    return path


def load_adapter(path: str) -> AdapterModule:
    blob = torch.load(path, map_location="cpu", weights_only=True)
    kind = blob.get("adapter_type", "linear")
    dim = int(blob["dim"])
    alpha = float(blob.get("alpha", 1.0))
    if kind == "lora":
        rank = int(blob["rank"])
        adapter: AdapterModule = LoRAQueryAdapter(dim=dim, rank=rank, alpha=alpha)
    else:
        adapter = QueryAdapter(dim=dim, alpha=alpha)
    adapter.load_state_dict(blob["state_dict"])
    adapter.requires_grad_(False)  # 推理侧只要前向，别带梯度
    return adapter.eval()


def _pairwise_logits(q: torch.Tensor, dv: torch.Tensor, *, tau: float, loss_type: str) -> torch.Tensor:
    """计算单个 query `q` `(D,)` 与候选矩阵 `dv` `(M, D)` 的对比 logits。"""
    if loss_type == "chord":
        # 单位球面上的弦距离 -||q - d||_2 / tau；clamp_min 防止 0 处梯度 NaN
        diff = dv - q.unsqueeze(0)
        dist = torch.sqrt((diff * diff).sum(dim=-1).clamp_min(1e-12))
        return -dist / tau
    if loss_type == "cos":
        return (q @ dv.T) / tau
    raise ValueError(f"未知 loss_type: {loss_type!r}（仅支持 'chord' / 'cos'）")


def train_one_epoch(
    samples: Sequence,
    *,
    encode_queries: Callable[[Sequence[str]], torch.Tensor],
    doc_vectors: Callable[[Sequence[str]], torch.Tensor],
    adapter: AdapterModule,
    lr: float = 3e-4,
    weight_decay: float = 1e-2,
    batch_size: int = 64,
    tau: float = 0.05,
    loss_type: str = "cos",
    in_batch_negatives: bool = True,
    max_negatives: Optional[int] = None,
    device: str = "cpu",
    optimizer: Optional[torch.optim.Optimizer] = None,
    shuffle: bool = False,
    seed: Optional[int] = None,
) -> dict:
    """跑一个 epoch 的加权 listwise 对比学习。

    samples 需有 `.query` / `.positive` / `.negatives` 属性，可选 `.positives` 和 `.weight`。
    `in_batch_negatives=True` 时同一批其他样本的正例会补作当前样本的负例（自动排除同组正例）。
    """
    adapter = adapter.to(device).train()
    opt = optimizer or torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=weight_decay)

    order = list(range(len(samples)))
    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(order)

    total_loss = 0.0
    total_correct = 0
    total = 0
    n_steps = 0

    for start in range(0, len(order), batch_size):
        batch = [samples[idx] for idx in order[start : start + batch_size]]
        q_raw = encode_queries([s.query for s in batch]).to(device=device, dtype=torch.float32)
        q = adapter(q_raw)

        cand_ids: list[list[str]] = []
        weights: list[float] = []
        for k, s in enumerate(batch):
            group_pos = {str(s.positive)} | {str(d) for d in getattr(s, "positives", ()) or ()}
            local_negs = [str(d) for d in s.negatives if str(d) not in group_pos]
            if max_negatives is not None and len(local_negs) > max_negatives:
                local_negs = local_negs[:max_negatives]
            cands = [str(s.positive)] + local_negs
            if in_batch_negatives:
                cand_set = set(cands)
                for j, other in enumerate(batch):
                    if j != k:
                        p = str(other.positive)
                        if p not in cand_set and p not in group_pos:
                            cands.append(p)
                            cand_set.add(p)
            cand_ids.append(cands)
            weights.append(float(getattr(s, "weight", 1.0)))

        flat = list(dict.fromkeys(d for cands in cand_ids for d in cands))
        where = {d: i for i, d in enumerate(flat)}
        dv = doc_vectors(flat).to(device=device, dtype=torch.float32)
        dv = F.normalize(dv, p=2, dim=-1)

        losses = []
        for k in range(len(batch)):
            cols = [where[d] for d in cand_ids[k]]
            logits = _pairwise_logits(q[k], dv[cols], tau=tau, loss_type=loss_type)
            target = torch.zeros(1, dtype=torch.long, device=device)
            losses.append(F.cross_entropy(logits.unsqueeze(0), target))
            total_correct += int(int(logits.argmax().item()) == 0)

        w_tensor = torch.tensor(weights, dtype=torch.float32, device=device)
        per_sample = torch.stack(losses)
        loss = (per_sample * w_tensor).sum() / w_tensor.sum().clamp_min(1e-12)
        opt.zero_grad()
        loss.backward()
        opt.step()

        total_loss += float(per_sample.mean().item()) * len(batch)
        total += len(batch)
        n_steps += 1

    adapter.eval()
    return {
        "n": total,
        "steps": n_steps,
        "loss": round(total_loss / max(total, 1), 4),
        "acc": round(total_correct / max(total, 1), 4),
    }


def train_adapter(
    samples: Sequence,
    *,
    encode_queries: Callable[[Sequence[str]], torch.Tensor],
    doc_vectors: Callable[[Sequence[str]], torch.Tensor],
    adapter: AdapterModule,
    epochs: int = 3,
    lr: float = 3e-4,
    weight_decay: float = 1e-2,
    batch_size: int = 64,
    tau: float = 0.05,
    loss_type: str = "chord",
    in_batch_negatives: bool = True,
    max_negatives: Optional[int] = None,
    device: str = "cpu",
    seed: int = 2025,
) -> dict:
    """多 epoch 训练 query adapter（保持单一 AdamW 优化器状态并确定性打乱每个 epoch）。"""
    adapter = adapter.to(device)
    opt = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=weight_decay)
    history = []
    for ep in range(1, epochs + 1):
        ep_stats = train_one_epoch(
            samples,
            encode_queries=encode_queries,
            doc_vectors=doc_vectors,
            adapter=adapter,
            lr=lr,
            weight_decay=weight_decay,
            batch_size=batch_size,
            tau=tau,
            loss_type=loss_type,
            in_batch_negatives=in_batch_negatives,
            max_negatives=max_negatives,
            device=device,
            optimizer=opt,
            shuffle=True,
            seed=seed + ep,
        )
        history.append({"epoch": ep, **ep_stats})
    return {
        "epochs": epochs,
        "loss_type": loss_type,
        "tau": tau,
        "lr": lr,
        "batch_size": batch_size,
        "in_batch_negatives": in_batch_negatives,
        "final": history[-1] if history else {},
        "history": history,
    }
