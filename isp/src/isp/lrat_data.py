"""官方 LRAT 数据收集管道（对齐 Yuqi-Zhou/LRAT src/data_builder.py）与 5 折数据构建工具。

包含：
1. 官方 LRAT §5.1.2 原文 `JUDGE_PROMPT` 与异步限速可断点续跑的 LLM Judge；
2. 官方 `extract_pairs_with_satisfaction_groups` 状态机（支持 `trajectories.jsonl` 格式）；
3. 官方 §5.2.1 Eq.(3) 指数饱和 token 长度加权 `compute_lrat_reweight_rates`（严格在折内拟合）；
4. 我们的极简数据配方 `D1`（`-TrajFN + 1/L` 浏览前同义改写未命中链）；
5. 分层确定性 5 折切分 `make_stratified_folds` 与 qrels 数据质量诊断。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import os
import random
import statistics
import time
from typing import Any, Callable, Optional, Sequence

import httpx
import torch

from .envfile import env, find_env_file, load_env, read_env_dict, resolve_provider_credentials
from .harness import resolve_harness
from .training import QuerySample

logger = logging.getLogger(__name__)

# Verbatim from Yuqi-Zhou/LRAT src/data_builder.py (lines 110-131).
LRAT_JUDGE_PROMPT = r"""
You are an LLM judge. You will classify whether the AnalysisText suggests the browsing text is relevant or not relevant, using a bias aligned with typical browsing behavior: models often keep searching even when content is relevant, but they only say “not relevant” when it’s clearly off-topic.

Input
AnalysisText: another model’s analysis of a browsing page.
Decision rule (important)
Output NOT_RELEVANT only if the analysis contains a clear negative judgment of relevance (explicit or unmistakable), such as: “not relevant / irrelevant / unrelated / off-topic / doesn’t help / cannot answer / no useful info,” or it clearly concludes the content is about a different topic and provides no value for the task.
Otherwise output RELEVANT.
    - This includes cases where the analysis:
    - extracts useful facts/steps/details from the page,
    - says the page is partially helpful,
    - suggests using it as background/context,
    - recommends continuing to search for more sources (continuing search does not imply irrelevance).
Output (strict)
Return exactly one token:

RELEVANT
NOT_RELEVANT

Classify this:
AnalysisText:
{{ANALYSIS_TEXT}}
""".strip()


def browse_key(query_id: str, call_idx: int, docid: str) -> str:
    return f"{query_id}::{call_idx}::{docid}"


def _unique_preserve_order(seq: Sequence[Optional[str]]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for x in seq:
        if x is None:
            continue
        xs = str(x)
        if xs in seen:
            continue
        seen.add(xs)
        out.append(xs)
    return out


def _post_browse_reasoning_from_record(rec: dict, call_idx: int) -> str:
    """从 trajectories.jsonl 单条记录中提取第 call_idx 次工具调用之后的下一轮思考文本。"""
    calls = rec.get("tool_calls") or []
    rcs = rec.get("reasoning_contents") or []
    nxt = call_idx + 1
    if nxt < len(rcs) and rcs[nxt]:
        return str(rcs[nxt])
    if nxt < len(calls) and calls[nxt].get("reasoning_content"):
        return str(calls[nxt]["reasoning_content"])
    if nxt == len(calls) and rec.get("final_reasoning"):
        return str(rec["final_reasoning"])
    return ""


def _token_len(tokenizer, text: str) -> int:
    text = (text or "").strip()
    if not text:
        return 0
    if tokenizer is None:
        return len(text.split())
    try:
        out = tokenizer(text, add_special_tokens=False)
        if isinstance(out, dict) and "input_ids" in out:
            return len(out["input_ids"])
    except Exception:
        pass
    try:
        return len(tokenizer.encode(text, add_special_tokens=False))
    except Exception:
        return len(text.split())


def parse_judge_verdict(raw_content: str) -> str:
    """严格解析 judge 输出的首个有效标签（兼容多余换行或反引号）。"""
    text = (raw_content or "").strip()
    if not text:
        return "UNKNOWN"
    for line in text.splitlines():
        tok = line.strip().strip("`*\"'.,:;!?()[]{}").upper()
        if not tok:
            continue
        first = tok.split()[0].strip("`*\"'.,:;!?()[]{}")
        if first in ("RELEVANT", "NOT_RELEVANT"):
            return first
    upper = text.upper()
    if "NOT_RELEVANT" in upper:
        return "NOT_RELEVANT"
    if "RELEVANT" in upper:
        return "RELEVANT"
    return "UNKNOWN"


def enumerate_browse_events(records: Sequence[dict]) -> list[dict]:
    """扫描轨迹里所有满足前有 search 的 browse 事件，供 LLM Judge 批量打标。"""
    events: list[dict] = []
    for rec in records:
        qid = str(rec.get("query_id", ""))
        calls = rec.get("tool_calls") or []
        seen_search = False
        cur_query = ""
        for idx, c in enumerate(calls):
            name = c.get("name")
            if name == "search":
                args = c.get("arguments") or {}
                cur_query = str(args.get("query") or args.get("q") or "")
                seen_search = True
                continue
            if name == "browse" and seen_search:
                docs = [str(d) for d in (c.get("documents") or []) if d is not None]
                if not docs:
                    arg_doc = (c.get("arguments") or {}).get("docid")
                    if arg_doc is not None:
                        docs = [str(arg_doc)]
                if not docs:
                    continue
                docid = docs[0]
                reasoning = _post_browse_reasoning_from_record(rec, idx)
                events.append(
                    {
                        "key": browse_key(qid, idx, docid),
                        "query_id": qid,
                        "call_idx": idx,
                        "docid": docid,
                        "query": cur_query,
                        "post_browse_reasoning": reasoning,
                    }
                )
    return events


def load_judge_cache(path: str) -> dict[str, dict]:
    cache: dict[str, dict] = {}
    if not path or not os.path.isfile(path):
        return cache
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            k = row.get("key")
            if k and row.get("verdict") in ("RELEVANT", "NOT_RELEVANT", "EMPTY_REASONING"):
                cache[str(k)] = row
    return cache


async def run_lrat_llm_judge(
    records: Sequence[dict],
    *,
    cache_path: str,
    model: Optional[str] = None,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    harness: str = "auto",
    concurrency: int = 12,
    rpm: float = 120.0,
    temperature: float = 0.0,
    max_tokens: int = 4096,
    timeout: float = 90.0,
    retries: int = 8,
    max_reasoning_chars: int = 12000,
) -> dict[str, dict]:
    """用官方 LRAT_JUDGE_PROMPT 对所有非空 post-browse reasoning 异步打标并实时落盘缓存。"""
    load_env()
    env_file = find_env_file()
    emap = read_env_dict(env_file) if env_file else {}
    resolved_model = model or env("ISP_LLM_MODEL", "hy4-flash")
    _, auto_url, auto_key = resolve_provider_credentials(
        resolved_model,
        harness,
        emap,
        fallback_base_url=base_url or env("ISP_LLM_BASE_URL", ""),
        fallback_api_key=api_key or env("ISP_LLM_API_KEY", ""),
    )
    resolved_url = (base_url or auto_url or "").rstrip("/")
    resolved_key = api_key or auto_key or os.environ.get("OPENAI_API_KEY", "EMPTY")
    if not resolved_url:
        raise ValueError("缺少 LLM judge 的 base_url（请设置 --base-url 或 .env 中的 ISP_LLM_BASE_URL）")

    cur_harness = resolve_harness(harness, resolved_model)
    events = enumerate_browse_events(records)
    cache = load_judge_cache(cache_path)

    os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
    # 先把所有空 reasoning 直接记入缓存，避免浪费 API 调用
    new_empty = []
    pending = []
    for ev in events:
        k = ev["key"]
        if k in cache:
            continue
        rtext = (ev.get("post_browse_reasoning") or "").strip()
        if not rtext:
            row = {
                "key": k,
                "query_id": ev["query_id"],
                "call_idx": ev["call_idx"],
                "docid": ev["docid"],
                "verdict": "EMPTY_REASONING",
                "satisfied": False,
                "raw_content": "",
                "judge_model": "rule:empty_reasoning",
                "elapsed_ms": 0,
            }
            cache[k] = row
            new_empty.append(row)
        else:
            pending.append(ev)

    if new_empty:
        with open(cache_path, "a", encoding="utf-8") as f:
            for row in new_empty:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    logger.info(
        "LRAT LLM Judge: 总 browse 事件 %d | 已缓存 %d (含本次空思考 %d) | 待调 LLM %d | model=%s rpm=%.0f",
        len(events),
        len(cache),
        len(new_empty),
        len(pending),
        resolved_model,
        rpm,
    )
    if not pending:
        return cache

    min_interval = (60.0 / rpm) if rpm > 0 else 0.0
    pace_lock = asyncio.Lock()
    write_lock = asyncio.Lock()
    pace_state = {"next_at": 0.0, "cooldown_until": 0.0}
    done_cnt = {"n": 0, "rel": 0, "nrel": 0, "err": 0}
    t0 = time.time()

    async def _wait_slot() -> None:
        async with pace_lock:
            now = time.monotonic()
            target = max(now, pace_state["next_at"], pace_state["cooldown_until"])
            wait = target - now
            pace_state["next_at"] = target + min_interval
        if wait > 0:
            await asyncio.sleep(wait)

    queue: asyncio.Queue = asyncio.Queue()
    for ev in pending:
        queue.put_nowait(ev)

    async with httpx.AsyncClient(
        timeout=timeout,
        limits=httpx.Limits(max_connections=max(concurrency * 2, 16), max_keepalive_connections=concurrency),
    ) as client:
        async def _worker(wid: int) -> None:
            await asyncio.sleep(wid * 0.08)
            while True:
                try:
                    ev = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                rtext = (ev["post_browse_reasoning"] or "").strip()
                if max_reasoning_chars > 0 and len(rtext) > max_reasoning_chars:
                    rtext = rtext[:max_reasoning_chars]
                prompt = LRAT_JUDGE_PROMPT.replace("{{ANALYSIS_TEXT}}", rtext)
                payload = {
                    "model": resolved_model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                }
                t_call = time.time()
                verdict = "UNKNOWN"
                raw_content = ""
                err_msg = None
                for attempt in range(retries):
                    await _wait_slot()
                    try:
                        resp = await client.post(
                            f"{resolved_url}/chat/completions",
                            json=payload,
                            headers={"Authorization": f"Bearer {resolved_key}"},
                        )
                        resp.raise_for_status()
                        msg = resp.json()["choices"][0]["message"]
                        content, _ = cur_harness.extract_response(msg)
                        raw_content = (content or "").strip()
                        verdict = parse_judge_verdict(raw_content)
                        if verdict in ("RELEVANT", "NOT_RELEVANT"):
                            err_msg = None
                            break
                        err_msg = f"unparsed:{raw_content[:80]}"
                    except Exception as exc:
                        err_msg = f"{type(exc).__name__}: {exc}"
                        delay = min(1.5 * (2 ** attempt), 30.0) * random.uniform(0.8, 1.25)
                        if isinstance(exc, httpx.HTTPStatusError) and exc.response is not None:
                            status = exc.response.status_code
                            if status == 429:
                                ra = exc.response.headers.get("Retry-After")
                                try:
                                    delay = max(float(ra), 2.0) if ra else min(4.0 * (1.8 ** attempt), 60.0)
                                except ValueError:
                                    delay = min(4.0 * (1.8 ** attempt), 60.0)
                                async with pace_lock:
                                    pace_state["cooldown_until"] = max(
                                        pace_state["cooldown_until"], time.monotonic() + min(delay, 20.0)
                                    )
                            elif 400 <= status < 500 and status not in (408, 429):
                                break
                        await asyncio.sleep(delay)

                elapsed_ms = int((time.time() - t_call) * 1000)
                if verdict not in ("RELEVANT", "NOT_RELEVANT"):
                    done_cnt["err"] += 1
                    row = {
                        "key": ev["key"],
                        "query_id": ev["query_id"],
                        "call_idx": ev["call_idx"],
                        "docid": ev["docid"],
                        "verdict": verdict,
                        "satisfied": False,
                        "raw_content": raw_content[:300],
                        "error": err_msg,
                        "judge_model": resolved_model,
                        "elapsed_ms": elapsed_ms,
                    }
                else:
                    if verdict == "RELEVANT":
                        done_cnt["rel"] += 1
                    else:
                        done_cnt["nrel"] += 1
                    row = {
                        "key": ev["key"],
                        "query_id": ev["query_id"],
                        "call_idx": ev["call_idx"],
                        "docid": ev["docid"],
                        "verdict": verdict,
                        "satisfied": verdict == "RELEVANT",
                        "raw_content": raw_content[:120],
                        "judge_model": resolved_model,
                        "elapsed_ms": elapsed_ms,
                    }
                async with write_lock:
                    cache[ev["key"]] = row
                    with open(cache_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    done_cnt["n"] += 1
                    if done_cnt["n"] % 100 == 0 or done_cnt["n"] == len(pending):
                        logger.info(
                            "Judge 进度 %d/%d | RELEVANT=%d NOT_RELEVANT=%d ERR=%d | %.1fs",
                            done_cnt["n"],
                            len(pending),
                            done_cnt["rel"],
                            done_cnt["nrel"],
                            done_cnt["err"],
                            time.time() - t0,
                        )

        await asyncio.gather(*[_worker(w) for w in range(max(1, concurrency))])

    return cache


def _collect_unbrowsed_docs(history_search_results: Sequence[Sequence[str]], browsed_set: set[str]) -> list[str]:
    """与官方 data_builder.py 一致：最近一次 search 的未浏览文档优先，组内保持原召回顺序。"""
    res: list[str] = []
    for docs in reversed(history_search_results):
        for d in docs:
            ds = str(d)
            if ds not in browsed_set:
                res.append(ds)
    return res


def extract_lrat_records(
    records: Sequence[dict],
    *,
    tokenizer=None,
    judge_fn: Optional[Callable[[str, str, int, str], bool]] = None,
    judge_cache: Optional[dict[str, dict]] = None,
    valid_docids: Optional[set[str]] = None,
) -> list[dict]:
    """按官方 Yuqi-Zhou/LRAT `extract_pairs_with_satisfaction_groups` 状态机提取样本字典。

    每条产出字段：
      query_id, query, pos_id, neg_id, same_search_neg_id, group_pos_ids,
      search_turn, browse_idx, reasoning_len, post_browse_reasoning,
      has_reasoning, satisfied, judge_verdict, traj_completed, traj_em, traj_contains_gold
    """
    out: list[dict] = []
    for rec in records:
        qid = str(rec.get("query_id", ""))
        calls = rec.get("tool_calls") or []
        traj_completed = bool(not rec.get("error") and int(rec.get("turns", 50)) < 50 and (rec.get("pred") or "").strip())
        traj_em = bool(rec.get("em"))
        traj_cg = bool(rec.get("contains_gold"))

        current_query: Optional[str] = None
        current_search_docs: list[str] = []
        current_search_turn = -1
        history_search_results: list[list[str]] = []
        history_browsed_unsat: list[str] = []

        i = 0
        n_calls = len(calls)
        while i < n_calls:
            c = calls[i]
            if c.get("name") == "search":
                args = c.get("arguments") or {}
                current_query = str(args.get("query") or args.get("q") or "")
                current_search_docs = _unique_preserve_order([str(d) for d in (c.get("documents") or [])])
                current_search_turn = i
                history_search_results.append(current_search_docs)
                i += 1
                continue

            if c.get("name") == "browse":
                run: list[dict] = []
                j = i
                while j < n_calls and calls[j].get("name") == "browse":
                    st = calls[j]
                    docs = [str(d) for d in (st.get("documents") or []) if d is not None]
                    if not docs:
                        arg_doc = (st.get("arguments") or {}).get("docid")
                        if arg_doc is not None:
                            docs = [str(arg_doc)]
                    if not docs:
                        j += 1
                        continue
                    docid = docs[0]
                    rtext = _post_browse_reasoning_from_record(rec, j)
                    has_r = bool(rtext.strip())
                    rlen = _token_len(tokenizer, rtext)
                    k = browse_key(qid, j, docid)
                    if judge_cache is not None and k in judge_cache:
                        sat = bool(judge_cache[k].get("satisfied"))
                        verdict = str(judge_cache[k].get("verdict", "UNKNOWN"))
                    elif judge_fn is not None:
                        sat = bool(judge_fn(rtext, qid, j, docid))
                        verdict = "RELEVANT" if sat else "NOT_RELEVANT"
                    else:
                        sat = has_r
                        verdict = "HEURISTIC_HAS_REASONING" if has_r else "EMPTY_REASONING"
                    run.append(
                        {
                            "docid": docid,
                            "call_idx": j,
                            "reasoning_text": rtext,
                            "has_reasoning": has_r,
                            "reasoning_len": rlen,
                            "satisfied": sat,
                            "verdict": verdict,
                        }
                    )
                    j += 1

                if not current_query or not history_search_results:
                    i = j
                    continue

                run_sat_docs = [x["docid"] for x in run if x["satisfied"]]
                run_unsat_docs = [x["docid"] for x in run if not x["satisfied"]]
                browsed_set = set(history_browsed_unsat) | set(run_unsat_docs) | set(run_sat_docs)
                unbrowsed_docs = _collect_unbrowsed_docs(history_search_results, browsed_set)

                prev_unsat_near_first = list(reversed(history_browsed_unsat))
                run_unsat_near_first = list(reversed(run_unsat_docs))
                sat_set = set(run_sat_docs)
                all_run_docs = _unique_preserve_order([x["docid"] for x in run])
                all_searched_set = {d for docs in history_search_results for d in docs}
                cur_search_set = set(current_search_docs)

                def _make_neg_sat() -> list[str]:
                    neg = _unique_preserve_order(run_unsat_near_first + prev_unsat_near_first + unbrowsed_docs)
                    return [d for d in neg if d not in sat_set]

                def _make_neg_unsat(pos_doc: str) -> list[str]:
                    p1 = [d for d in run_unsat_near_first if d != pos_doc]
                    neg = _unique_preserve_order(p1 + prev_unsat_near_first + unbrowsed_docs)
                    return [d for d in neg if d not in sat_set and d != pos_doc]

                for x in run:
                    docid = x["docid"]
                    if docid not in all_searched_set:
                        continue
                    if valid_docids is not None and docid not in valid_docids:
                        continue
                    neg_ids = _make_neg_sat() if x["satisfied"] else _make_neg_unsat(docid)
                    if valid_docids is not None:
                        neg_ids = [d for d in neg_ids if d in valid_docids]
                    same_neg = [d for d in current_search_docs if d not in set(all_run_docs) and d != docid]
                    if valid_docids is not None:
                        same_neg = [d for d in same_neg if d in valid_docids]
                    out.append(
                        {
                            "query_id": qid,
                            "prompt": rec.get("query", ""),
                            "query": current_query,
                            "pos_id": docid,
                            "in_current_search": docid in cur_search_set,
                            "neg_id": neg_ids,
                            "same_search_neg_id": same_neg,
                            "group_pos_ids": list(run_sat_docs) if x["satisfied"] else list(all_run_docs),
                            "search_turn": current_search_turn,
                            "browse_idx": x["call_idx"],
                            "reasoning_len": int(x["reasoning_len"]),
                            "post_browse_reasoning": x["reasoning_text"],
                            "has_reasoning": bool(x["has_reasoning"]),
                            "satisfied": bool(x["satisfied"]),
                            "judge_verdict": x["verdict"],
                            "traj_completed": traj_completed,
                            "traj_em": traj_em,
                            "traj_contains_gold": traj_cg,
                        }
                    )

                history_browsed_unsat.extend(run_unsat_docs)
                if run_sat_docs:
                    history_search_results = []
                    history_browsed_unsat = []
                    current_query = None
                    current_search_docs = []
                    current_search_turn = -1

                i = j
                continue

            i += 1
    return out


def compute_lrat_reweight_rates(rows: Sequence[dict]) -> tuple[list[dict], dict]:
    """官方 LRAT §5.2.1 Eq.(3) 指数饱和权重（对齐 Yuqi-Zhou/LRAT `add_reweight_rate`）。

    注意：必须在单个折的训练集内部调用，严禁混入验证折统计量。
    """
    lens = [float(r["reasoning_len"]) for r in rows if isinstance(r.get("reasoning_len"), (int, float)) and r["reasoning_len"] > 0]
    half_life = float(statistics.median(lens)) if lens else 1.0
    ln2 = math.log(2.0)

    raw_vals: list[Optional[float]] = []
    valid_raw: list[float] = []
    for r in rows:
        rl = r.get("reasoning_len")
        if isinstance(rl, (int, float)) and rl > 0:
            w = 1.0 - math.exp(-float(rl) * ln2 / half_life)
            raw_vals.append(w)
            valid_raw.append(w)
        else:
            raw_vals.append(None)

    mean_w = (sum(valid_raw) / len(valid_raw)) if valid_raw else 1.0
    out: list[dict] = []
    for r, raw in zip(rows, raw_vals):
        nr = dict(r)
        nr["reweight_rate"] = round(float(raw / mean_w), 6) if (raw is not None and mean_w > 0) else 1.0
        out.append(nr)
    return out, {
        "n": len(out),
        "n_with_reasoning_len": len(valid_raw),
        "half_life_tokens": round(half_life, 2),
        "mean_raw_weight": round(mean_w, 6),
    }


def lrat_rows_to_query_samples(
    rows: Sequence[dict],
    *,
    use_reweight: bool = True,
    use_same_search_neg: bool = False,
) -> list[QuerySample]:
    samples: list[QuerySample] = []
    for r in rows:
        negs = list(r.get("same_search_neg_id") if use_same_search_neg else r.get("neg_id") or [])
        pos = str(r["pos_id"])
        negs = [str(d) for d in negs if str(d) != pos]
        if not negs:
            continue
        samples.append(
            QuerySample(
                query=str(r["query"]),
                positive=pos,
                negatives=negs,
                prompt=str(r.get("prompt") or r.get("query_id") or ""),
                turn=int(r.get("search_turn", -1)),
                positives=[str(d) for d in (r.get("group_pos_ids") or [pos])],
                post_browse_reasoning=r.get("post_browse_reasoning"),
                weight=float(r.get("reweight_rate", 1.0)) if use_reweight else 1.0,
            )
        )
    return samples


def extract_d1_samples(
    records: Sequence[dict],
    subq_embs: dict[str, torch.Tensor],
    *,
    cos_thresh: float = 0.65,
    valid_docids: Optional[set[str]] = None,
) -> tuple[list[QuerySample], dict]:
    """极简数据配方 D1：
    1. `-TrajFN`：每条样本的局部负例剔除同一条轨迹内任何时刻被浏览过的全部文档 `B_all`；
    2. 浏览前连续同义改写未命中链 + `1/L` 归一：对每个被浏览文档 `d+`，向前扫描紧邻未浏览搜索，
       满足 `cos(q_m, q_t) >= cos_thresh` 且 `d+` 未进入 `q_m` 的 Top-10，共 `L` 条，每条权重 `1/L`。
    """
    samples: list[QuerySample] = []
    n_base = 0
    n_chain = 0
    chain_lens: list[int] = []

    for rec in records:
        qid = str(rec.get("query_id", ""))
        calls = rec.get("tool_calls") or []
        b_all: set[str] = set()
        for c in calls:
            if c.get("name") == "browse":
                for d in c.get("documents") or []:
                    b_all.add(str(d))

        # 拆成有序搜索事件：每个 search 记录其后紧邻的 browse 集合
        searches: list[dict] = []
        i = 0
        while i < len(calls):
            if calls[i].get("name") == "search":
                args = calls[i].get("arguments") or {}
                q = str(args.get("query") or args.get("q") or "")
                recalled = _unique_preserve_order([str(d) for d in (calls[i].get("documents") or [])])
                recalled_set = set(recalled)
                browsed_here: list[str] = []
                j = i + 1
                while j < len(calls) and calls[j].get("name") == "browse":
                    for d in calls[j].get("documents") or []:
                        ds = str(d)
                        if ds in recalled_set and ds not in browsed_here:
                            browsed_here.append(ds)
                    j += 1
                searches.append(
                    {
                        "turn": i,
                        "query": q,
                        "recalled": recalled,
                        "recalled_set": recalled_set,
                        "browsed": browsed_here,
                    }
                )
                i = j
            else:
                i += 1

        for s_idx, s in enumerate(searches):
            if not s["browsed"] or not s["query"]:
                continue
            qt = s["query"]
            vt = subq_embs.get(qt)
            base_negs = [d for d in s["recalled"] if d not in b_all and (valid_docids is None or d in valid_docids)]
            for pos in s["browsed"]:
                if valid_docids is not None and pos not in valid_docids:
                    continue
                if base_negs:
                    samples.append(
                        QuerySample(
                            query=qt,
                            positive=pos,
                            negatives=list(base_negs),
                            prompt=qid,
                            turn=s["turn"],
                            positives=list(s["browsed"]),
                            post_browse_reasoning="base",
                            weight=1.0,
                        )
                    )
                    n_base += 1

                # 向前回溯紧邻的未浏览同义改写搜索
                if vt is None:
                    continue
                chain_nodes: list[dict] = []
                m = s_idx - 1
                while m >= 0:
                    prev = searches[m]
                    if prev["browsed"]:
                        break
                    qm = prev["query"]
                    vm = subq_embs.get(qm)
                    if vm is None:
                        break
                    sim = float(torch.dot(vm, vt).item())
                    if sim < cos_thresh:
                        break
                    if pos not in prev["recalled_set"]:
                        chain_nodes.append(prev)
                    m -= 1

                L = len(chain_nodes)
                if L > 0:
                    chain_lens.append(L)
                    w = 1.0 / float(L)
                    for prev in chain_nodes:
                        c_negs = [
                            d for d in prev["recalled"] if d not in b_all and d != pos and (valid_docids is None or d in valid_docids)
                        ]
                        if not c_negs:
                            continue
                        samples.append(
                            QuerySample(
                                query=prev["query"],
                                positive=pos,
                                negatives=c_negs,
                                prompt=qid,
                                turn=prev["turn"],
                                positives=[pos],
                                post_browse_reasoning="chain",
                                weight=round(w, 6),
                            )
                        )
                        n_chain += 1

    stats = {
        "n_total": len(samples),
        "n_base": n_base,
        "n_chain": n_chain,
        "n_chains": len(chain_lens),
        "avg_chain_len": round(sum(chain_lens) / max(len(chain_lens), 1), 3),
        "cos_thresh": cos_thresh,
    }
    return samples, stats


def make_stratified_folds(
    records: Sequence[dict],
    *,
    n_folds: int = 5,
    seed: int = 2025,
) -> dict:
    """按 (em, traj_completed) 分层确定性切分 5 折，保证每折题数与基线 EM 高度均衡。"""
    rng = random.Random(seed)
    strata: dict[tuple[bool, bool], list[str]] = {}
    for r in sorted(records, key=lambda x: str(x["query_id"])):
        qid = str(r["query_id"])
        em = bool(r.get("em"))
        completed = bool(not r.get("error") and int(r.get("turns", 50)) < 50 and (r.get("pred") or "").strip())
        strata.setdefault((em, completed), []).append(qid)

    folds: list[list[str]] = [[] for _ in range(n_folds)]
    cursor = 0
    for key in sorted(strata.keys()):
        qids = list(strata[key])
        rng.shuffle(qids)
        for qid in qids:
            folds[cursor % n_folds].append(qid)
            cursor += 1

    by_qid = {str(r["query_id"]): r for r in records}
    fold_meta = []
    all_qids = [str(r["query_id"]) for r in records]
    for fi, val_qids in enumerate(folds):
        val_set = set(val_qids)
        train_qids = [q for q in all_qids if q not in val_set]
        em_rate = sum(1 for q in val_qids if by_qid[q].get("em")) / max(len(val_qids), 1)
        comp_rate = sum(
            1 for q in val_qids if not by_qid[q].get("error") and int(by_qid[q].get("turns", 50)) < 50 and (by_qid[q].get("pred") or "").strip()
        ) / max(len(val_qids), 1)
        fold_meta.append(
            {
                "fold": fi,
                "n_val": len(val_qids),
                "n_train": len(train_qids),
                "val_base_em": round(em_rate, 4),
                "val_completed_rate": round(comp_rate, 4),
                "val_qids": sorted(val_qids),
                "train_qids": sorted(train_qids),
            }
        )
    return {
        "n_folds": n_folds,
        "seed": seed,
        "total_queries": len(all_qids),
        "folds": fold_meta,
    }


def summarize_lrat_data_quality(
    lrat_rows: Sequence[dict],
    qrels_evidence: dict[str, set[str]],
    qrels_negative: dict[str, set[str]],
) -> dict:
    """对照 BrowseComp-Plus qrels_evidence / qrels_negative 统计各版 LRAT 数据集的纯度与保留率。"""
    def _stats(rows: Sequence[dict]) -> dict:
        n = len(rows)
        if n == 0:
            return {"n": 0}
        pos_ev = sum(1 for r in rows if str(r["pos_id"]) in qrels_evidence.get(str(r["query_id"]), set()))
        pos_hard_neg = sum(1 for r in rows if str(r["pos_id"]) in qrels_negative.get(str(r["query_id"]), set()))
        tot_neg = 0
        fn_neg = 0
        for r in rows:
            ev = qrels_evidence.get(str(r["query_id"]), set())
            negs = (r.get("neg_id") or [])[:9]
            tot_neg += len(negs)
            fn_neg += sum(1 for d in negs if str(d) in ev)
        rlens = [int(r["reasoning_len"]) for r in rows if int(r.get("reasoning_len", 0)) > 0]
        return {
            "n": n,
            "unique_qids": len({str(r["query_id"]) for r in rows}),
            "pos_evidence_count": pos_ev,
            "pos_evidence_precision": round(pos_ev / n, 4),
            "pos_in_qrels_negative_rate": round(pos_hard_neg / n, 4),
            "neg_top9_fn_rate": round(fn_neg / max(tot_neg, 1), 4),
            "avg_neg_pool": round(sum(len(r.get("neg_id") or []) for r in rows) / n, 2),
            "median_reasoning_tokens": round(float(statistics.median(rlens)), 1) if rlens else 0.0,
        }

    all_s = _stats(lrat_rows)
    sat_rows = [r for r in lrat_rows if r.get("satisfied")]
    sat_s = _stats(sat_rows)
    comp_rows = [r for r in lrat_rows if r.get("traj_completed")]
    comp_sat_rows = [r for r in comp_rows if r.get("satisfied")]
    valid_cg_sat_rows = [r for r in comp_sat_rows if r.get("traj_contains_gold")]
    em_sat_rows = [r for r in lrat_rows if r.get("traj_em") and r.get("satisfied")]

    # Judge 对证据 vs 非证据文档的保留率（直接对齐 LRAT 论文 §5.1.2 的 97.2% / 74.8% 指标）
    has_r_rows = [r for r in lrat_rows if r.get("has_reasoning")]
    hr_ev = [r for r in has_r_rows if str(r["pos_id"]) in qrels_evidence.get(str(r["query_id"]), set())]
    hr_nonev = [r for r in has_r_rows if str(r["pos_id"]) not in qrels_evidence.get(str(r["query_id"]), set())]

    all_ev = [r for r in lrat_rows if str(r["pos_id"]) in qrels_evidence.get(str(r["query_id"]), set())]
    all_nonev = [r for r in lrat_rows if str(r["pos_id"]) not in qrels_evidence.get(str(r["query_id"]), set())]

    return {
        "naive_all": all_s,
        "lrat_filtered_all_trajs": sat_s,
        "lrat_naive_completed_trajs": _stats(comp_rows),
        "lrat_filtered_completed_trajs": _stats(comp_sat_rows),
        "lrat_filtered_valid_contains_gold": _stats(valid_cg_sat_rows),
        "lrat_filtered_em_trajs": _stats(em_sat_rows),
        "judge_retention_on_has_reasoning": {
            "evidence_retained": round(sum(1 for r in hr_ev if r.get("satisfied")) / max(len(hr_ev), 1), 4),
            "non_evidence_retained": round(sum(1 for r in hr_nonev if r.get("satisfied")) / max(len(hr_nonev), 1), 4),
            "n_ev": len(hr_ev),
            "n_non_ev": len(hr_nonev),
        },
        "judge_retention_on_all_browses": {
            "evidence_retained": round(sum(1 for r in all_ev if r.get("satisfied")) / max(len(all_ev), 1), 4),
            "non_evidence_retained": round(sum(1 for r in all_nonev if r.get("satisfied")) / max(len(all_nonev), 1), 4),
            "n_ev": len(all_ev),
            "n_non_ev": len(all_nonev),
        },
    }


def main() -> None:
    from transformers import AutoTokenizer
    from .eval import load_qrels, resolve_path

    load_env()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    ap = argparse.ArgumentParser(description="按官方 LRAT 数据收集方式构建 5 折数据集并做质量诊断")
    ap.add_argument("--trajectories", default="runs/bc_base_830/trajectories.jsonl")
    ap.add_argument("--qrels-dir", default="data/browsecomp_plus/processed")
    ap.add_argument("--tokenizer-path", default=env("ISP_MODEL_PATH", "data/isp/models/Qwen3-Embedding-0.6B"))
    ap.add_argument("--out-dir", default="runs/cv5_830/data")
    ap.add_argument("--folds-path", default="runs/cv5_830/folds.json")
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--judge-model", default=env("ISP_LLM_MODEL", "hy4-flash"))
    ap.add_argument("--judge-base-url", default=env("ISP_LLM_BASE_URL"))
    ap.add_argument("--judge-api-key", default=env("ISP_LLM_API_KEY"))
    ap.add_argument("--concurrency", type=int, default=12)
    ap.add_argument("--rpm", type=float, default=120.0)
    ap.add_argument("--subq-embs-path", default="/tmp/bc_base_830_subq_embs.pt", help="缓存的子查询向量（用于生成 D1 训练集）")
    ap.add_argument("--d1-cos-thresh", type=float, default=0.65)
    ap.add_argument("--skip-judge", action="store_true", help="跳过 LLM 调用，仅复用已有缓存")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    with open(resolve_path(args.trajectories), encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    logger.info("已加载轨迹 %d 条: %s", len(records), args.trajectories)

    # 1. 5 折分层切分
    folds_info = make_stratified_folds(records, n_folds=args.n_folds, seed=args.seed)
    os.makedirs(os.path.dirname(os.path.abspath(args.folds_path)), exist_ok=True)
    with open(args.folds_path, "w", encoding="utf-8") as f:
        json.dump(folds_info, f, ensure_ascii=False, indent=2)
    logger.info("已写出 5 折切分: %s", args.folds_path)

    # 2. 运行 / 复用官方 LRAT LLM Judge
    cache_path = os.path.join(args.out_dir, "lrat_judge_cache.jsonl")
    if args.skip_judge:
        judge_cache = load_judge_cache(cache_path)
    else:
        judge_cache = asyncio.run(
            run_lrat_llm_judge(
                records,
                cache_path=cache_path,
                model=args.judge_model,
                base_url=args.judge_base_url,
                api_key=args.judge_api_key,
                concurrency=args.concurrency,
                rpm=args.rpm,
            )
        )

    # 3. 提取官方 LRAT 状态机样本（带精确 Qwen3 token 长度）
    tok = AutoTokenizer.from_pretrained(resolve_path(args.tokenizer_path))
    lrat_rows = extract_lrat_records(records, tokenizer=tok, judge_cache=judge_cache)
    all_path = os.path.join(args.out_dir, "lrat_all_browses.jsonl")
    with open(all_path, "w", encoding="utf-8") as f:
        for r in lrat_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 4. 逐折写出严格无泄漏的训练集（仅折内拟合 Eq.3 half_life & mean_raw）
    subq_embs = None
    if args.subq_embs_path and os.path.isfile(args.subq_embs_path):
        raw_embs = torch.load(args.subq_embs_path, map_location="cpu", weights_only=False)
        if isinstance(raw_embs, dict) and "queries" in raw_embs and "embs" in raw_embs:
            subq_embs = {str(q): raw_embs["embs"][idx].float() for idx, q in enumerate(raw_embs["queries"])}
        elif isinstance(raw_embs, dict):
            subq_embs = {str(k): torch.as_tensor(v, dtype=torch.float32) for k, v in raw_embs.items()}
        logger.info("已加载缓存子查询向量 %d 条: %s", len(subq_embs or {}), args.subq_embs_path)

    by_qid = {str(r["query_id"]): r for r in records}
    fold_summaries = []
    for fm in folds_info["folds"]:
        fi = fm["fold"]
        train_set = set(fm["train_qids"])
        fdir = os.path.join(args.out_dir, f"fold{fi}")
        os.makedirs(fdir, exist_ok=True)

        # (a) LRAT 全部轨迹 + Judge 过滤 + 折内 Eq.(3) 加权
        f_sat = [r for r in lrat_rows if str(r["query_id"]) in train_set and r.get("satisfied") and r.get("neg_id")]
        f_sat_w, sat_meta = compute_lrat_reweight_rates(f_sat)
        with open(os.path.join(fdir, "lrat_filtered_all.jsonl"), "w", encoding="utf-8") as f:
            for r in f_sat_w:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        # (b) LRAT 仅已完成轨迹 (turns<50, no err) + Judge 过滤 + 折内 Eq.(3) 加权
        f_comp = [r for r in f_sat if r.get("traj_completed")]
        f_comp_w, comp_meta = compute_lrat_reweight_rates(f_comp)
        with open(os.path.join(fdir, "lrat_filtered_completed.jsonl"), "w", encoding="utf-8") as f:
            for r in f_comp_w:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        # (b2) 严格对齐 LRAT 论文 §4.1.4：条件 1 (未超 50 轮、无报错、有预测) + 条件 2 (含标准答案 contains_gold) + Judge + 折内 Eq.(3)
        f_valid = [r for r in f_comp if r.get("traj_contains_gold")]
        f_valid_w, valid_meta = compute_lrat_reweight_rates(f_valid)
        with open(os.path.join(fdir, "lrat_filtered_valid.jsonl"), "w", encoding="utf-8") as f:
            for r in f_valid_w:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        # (c) LRAT Naive（未过滤、等权）
        f_naive = [dict(r, reweight_rate=1.0) for r in lrat_rows if str(r["query_id"]) in train_set and r.get("neg_id")]
        with open(os.path.join(fdir, "lrat_naive_all.jsonl"), "w", encoding="utf-8") as f:
            for r in f_naive:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        # (d) 我们的极简配方 D1 (-TrajFN + 1/L 浏览前未命中同义改写链)
        d1_meta = None
        if subq_embs is not None:
            train_recs = [by_qid[q] for q in fm["train_qids"] if q in by_qid]
            d1_samps, d1_meta = extract_d1_samples(train_recs, subq_embs, cos_thresh=args.d1_cos_thresh)
            with open(os.path.join(fdir, "d1_all.jsonl"), "w", encoding="utf-8") as f:
                for s in d1_samps:
                    f.write(
                        json.dumps(
                            {
                                "query_id": s.prompt,
                                "query": s.query,
                                "positive": s.positive,
                                "positives": s.positives,
                                "negatives": s.negatives,
                                "turn": s.turn,
                                "weight": s.weight,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

        # 同时写出 val_qids.json，供 eval --query-ids-file 直接读取
        with open(os.path.join(fdir, "val_qids.json"), "w", encoding="utf-8") as f:
            json.dump(fm["val_qids"], f, ensure_ascii=False, indent=2)

        fold_summaries.append(
            {
                "fold": fi,
                "n_val_qids": fm["n_val"],
                "val_base_em": fm["val_base_em"],
                "naive_all": len(f_naive),
                "filtered_all": sat_meta,
                "filtered_completed": comp_meta,
                "filtered_valid_contains_gold": valid_meta,
                "d1_all": d1_meta,
            }
        )

    # 5. qrels 数据质量报告
    ev_q = load_qrels(os.path.join(args.qrels_dir, "qrels_evidence.txt"))
    neg_q = load_qrels(os.path.join(args.qrels_dir, "qrels_negative.txt"))
    quality = summarize_lrat_data_quality(lrat_rows, ev_q, neg_q)
    report = {"quality": quality, "folds": fold_summaries}
    report_path = os.path.join(args.out_dir, "lrat_data_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    logger.info("LRAT 数据质量报告已写出: %s\n%s", report_path, json.dumps(quality, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
