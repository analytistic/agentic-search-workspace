"""BrowseComp-Plus 评测：起 N 个 Ray rollout worker，分批跑题，存轨迹，算 EM。

把一批题切成 N 份并行下发（默认 4 个 worker × 每次 64 题），每个 worker 在自己的
进程里建 LLM 客户端和检索工具 —— 构造函数只传可 pickle 的 spec dict，否则闭包传不进
Ray actor。

用法：
    python -m isp.eval --limit 64 --workers 4 \
        --retriever-url http://127.0.0.1:8100 \
        --llm-kind openai --llm-base-url http://127.0.0.1:8000/v1 --llm-model Qwen3-32B \
        --out runs/eval_0001
"""

from __future__ import annotations

import argparse
import asyncio
import contextvars
import glob
import json
import logging
import math
import os
import re
import string
import time
from typing import Any, Optional, Sequence

from .agentworker import LLMResponse, MockLLM, Trajectory
from .envfile import env, find_env_file, load_env, read_env_dict, resolve_provider_credentials
from .harness import AVAILABLE_HARNESSES, resolve_harness
from .training import RolloutActorWorker, RolloutConfig, init_ray, summarize_trajectories

logger = logging.getLogger(__name__)

BROWSECOMP_SYSTEM = """You are a deep research agent. You answer hard multi-hop questions by searching a fixed corpus of web documents.

You have two tools. To call one, output a single JSON object and nothing else:
{"tool": "search", "arguments": {"query": "<keywords>"}}
{"tool": "browse", "arguments": {"docid": "<docid from an earlier search>"}}

How to work:
1. Read the question and list the constraints it imposes (dates, counts, roles, names, places).
2. Search one constraint at a time. Queries must be short keyword phrases, never full sentences.
3. A search returns up to 10 docids with only the first 64 tokens of each document. That snippet is a preview, not the content.
4. Before relying on a document, open it with browse. Never answer from snippets alone, and never answer before you have opened at least one document.
5. If a search is useless, change the constraint or the wording. Do not repeat a query that already failed.
6. Stop as soon as every constraint is satisfied. Do not keep searching once you can answer.

Final answer rules:
- Output one line only: the answer itself (a name, a title, a date, or a number).
- No explanation, no citation, no markdown, no quotes.
- If you are still unsure after exhausting the constraints, output your single best guess."""

DEFAULT_SYSTEM_HINT = ""


# ---------- 数据 ----------
def resolve_path(path: str) -> str:
    """相对路径先按当前目录找，找不到就逐级向上找（在 isp/ 里跑也能定位到仓库根的数据）。"""
    if os.path.isabs(path) or os.path.exists(path):
        return path
    cur = os.path.abspath(os.getcwd())
    while True:
        cand = os.path.join(cur, path)
        if os.path.exists(cand):
            return cand
        parent = os.path.dirname(cur)
        if parent == cur:
            return path
        cur = parent


def resolve_glob(pattern: str) -> str:
    """通配符路径同样逐级向上找：只要在某一层能匹配到文件就返回绝对模式。"""
    if not pattern:
        return pattern
    if os.path.isabs(pattern) or glob.glob(pattern):
        return pattern
    cur = os.path.abspath(os.getcwd())
    while True:
        cand = os.path.join(cur, pattern)
        if glob.glob(cand):
            return cand
        parent = os.path.dirname(cur)
        if parent == cur:
            return pattern
        cur = parent


def load_query_ids(path: str) -> set[str]:
    """读取 query_id 列表（支持 JSON 数组、folds.json 风格 dict 或每行一个 id）。"""
    p = resolve_path(path)
    with open(p, encoding="utf-8") as f:
        text = f.read().strip()
    if not text:
        return set()
    if text[0] in "[{":
        obj = json.loads(text)
        if isinstance(obj, list):
            return {str(x) for x in obj}
        if isinstance(obj, dict) and "val_qids" in obj:
            return {str(x) for x in obj["val_qids"]}
        raise ValueError(f"无法从 JSON 文件解析 query_ids: {path}")
    return {line.strip() for line in text.splitlines() if line.strip()}


def load_queries(
    path: str,
    limit: Optional[int] = None,
    offset: int = 0,
    query_ids: Optional[set[str]] = None,
) -> list[dict]:
    rows: list[dict] = []
    with open(resolve_path(path), encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                if query_ids is not None and str(row.get("query_id")) not in query_ids:
                    continue
                rows.append(row)
    rows = rows[offset:]
    return rows[:limit] if limit else rows


def build_prompt(row: dict) -> str:
    # 题目本身作为 user 消息；答题格式由系统提示约束，这里不要再加"只给答案"之类的话，
    # 否则模型倾向不检索直接猜。
    return row["query"]


# ---------- 判分 ----------
_ARTICLES = re.compile(r"\b(a|an|the)\b", re.I)
_PUNCT = set(string.punctuation)


def normalize_answer(text: str) -> str:
    text = (text or "").lower().strip()
    text = "".join(ch for ch in text if ch not in _PUNCT)
    text = _ARTICLES.sub(" ", text)
    return " ".join(text.split())


def exact_match(pred: str, gold: str) -> bool:
    return bool(normalize_answer(pred)) and normalize_answer(pred) == normalize_answer(gold)


def contains_gold(pred: str, gold: str) -> bool:
    g = normalize_answer(gold)
    return bool(g) and g in normalize_answer(pred)


# ---------- 免 LLM 的检索指标 ----------
def load_qrels(path: str) -> dict[str, set[str]]:
    """读 TREC 格式：qid 0 docid rel。"""
    out: dict[str, set[str]] = {}
    p = resolve_path(path)
    if not os.path.exists(p):
        return out
    with open(p, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 3:
                out.setdefault(str(parts[0]), set()).add(str(parts[2]))
    return out


def _ndcg_at_k(hits: Sequence[str], relevant: set[str], k: int = 10) -> float:
    """二值相关性 nDCG@k：命中证据记 1，未命中记 0。"""
    if not relevant:
        return 0.0
    dcg = 0.0
    for rank, docid in enumerate(hits[:k], start=1):
        if docid in relevant:
            dcg += 1.0 / math.log2(rank + 1)
    ideal = sum(1.0 / math.log2(r + 1) for r in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal else 0.0


def retrieval_metrics(record: dict, evidence: set[str], gold: set[str], negative: set[str]) -> dict:
    """从一条轨迹里算检索类指标，全程不调 LLM。"""
    searched: list[str] = []
    browsed: list[str] = []
    first_search: list[str] = []
    for call in record["tool_calls"]:
        if call["name"] == "search":
            if not first_search:
                first_search = list(call["documents"])
            searched.extend(call["documents"])
        elif call["name"] == "browse":
            browsed.extend(call["documents"])

    searched_set, browsed_set = set(searched), set(browsed)
    n_ev = len(evidence)
    ev_covered = len(searched_set & evidence)

    def recall(hits: set[str], target: set[str]) -> Optional[float]:
        return len(hits & target) / len(target) if target else None

    return {
        "n_evidence": n_ev,
        "n_evidence_covered": ev_covered,
        "evidence_recall": recall(searched_set, evidence),
        "evidence_recall_browsed": recall(browsed_set, evidence),
        "evidence_hit": bool(ev_covered) if n_ev else None,
        "evidence_hit_browsed": bool(browsed_set & evidence) if n_ev else None,
        "gold_recall": recall(searched_set, gold),
        "negative_recall": recall(searched_set, negative),
        "negative_recall_browsed": recall(browsed_set, negative),
        "first_search_ndcg10": _ndcg_at_k(first_search, evidence, 10),
        "first_search_evidence": len(set(first_search) & evidence),
        "unique_docs": len(searched_set),
        "duplicate_rate": round(1 - len(searched_set) / len(searched), 4) if searched else None,
    }


def _mean(values: Sequence[Optional[float]]) -> Optional[float]:
    vals = [v for v in values if v is not None]
    return round(sum(vals) / len(vals), 4) if vals else None


def aggregate_metrics(records: Sequence[dict]) -> dict:
    """逐题指标取平均，另给微平均召回（按证据总数加权）。"""
    m = [r["metrics"] for r in records if r.get("metrics")]
    if not m:
        return {}
    ev_tot = sum(x["n_evidence"] for x in m)
    ev_hit = sum(x["n_evidence_covered"] for x in m)
    return {
        "evidence_recall_macro": _mean([x["evidence_recall"] for x in m]),
        "evidence_recall_micro": round(ev_hit / ev_tot, 4) if ev_tot else None,
        "evidence_recall_browsed": _mean([x["evidence_recall_browsed"] for x in m]),
        "evidence_hit_rate": _mean([float(x["evidence_hit"]) for x in m if x["evidence_hit"] is not None]),
        "evidence_hit_rate_browsed": _mean(
            [float(x["evidence_hit_browsed"]) for x in m if x["evidence_hit_browsed"] is not None]
        ),
        "gold_recall": _mean([x["gold_recall"] for x in m]),
        "negative_recall": _mean([x["negative_recall"] for x in m]),
        "negative_recall_browsed": _mean([x["negative_recall_browsed"] for x in m]),
        "first_search_ndcg10": _mean([x["first_search_ndcg10"] for x in m]),
        "avg_unique_docs": _mean([float(x["unique_docs"]) for x in m]),
        "duplicate_rate": _mean([x["duplicate_rate"] for x in m]),
    }


# ---------- LLM ----------
def _normalize_openai_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """OpenAI 严格校验要求 role='tool' 必须带 tool_call_id 且紧跟含 tool_calls 的 assistant；
    纯文本 JSON 工具协议发送前将无 tool_call_id 的 tool 消息转为 user 结果消息，避免网关 400。"""
    out: list[dict[str, Any]] = []
    for m in messages:
        if m.get("role") == "tool" and not m.get("tool_call_id"):
            name = m.get("name") or "tool"
            content = m.get("content") or ""
            out.append({"role": "user", "content": f"[{name} result]\n{content}"})
        else:
            out.append(m)
    return out


def build_llm(
    spec: dict,
    on_phase: Optional[Any] = None,
    slot_var: Optional[Any] = None,
    runtime_state: Optional[dict[str, Any]] = None,
):
    """返回一个 async 可调用：messages -> 文本。spec 必须是纯 dict（要过 Ray）。"""
    kind = spec.get("kind", "mock")
    if kind == "mock":
        return MockLLM(queries=["transistor history"], answer="unknown")

    import random
    import httpx

    base_url = spec["base_url"].rstrip("/")
    model = spec["model"]
    harness_name = str(spec.get("harness") or "auto")
    api_key = spec.get("api_key") or os.environ.get("OPENAI_API_KEY", "EMPTY")
    temperature = float(spec.get("temperature", 0.0))
    max_tokens = int(spec.get("max_tokens", 1024))
    timeout = float(spec.get("timeout", 120))
    retries = int(spec.get("retries", 12))
    rpm = float(spec.get("rpm", 0) or 0)
    workers = max(int(spec.get("workers", 1) or 1), 1)
    total_rpm = float(spec.get("total_rpm", 0) or (rpm * workers if rpm > 0 else 0.0))
    telemetry_dir = spec.get("telemetry_dir")
    worker_id = int(spec.get("worker_id", 0) or 0)
    control_path = os.path.join(telemetry_dir, "control.json") if telemetry_dir else None
    rate_events_path = os.path.join(telemetry_dir, "rate_events.jsonl") if telemetry_dir else None
    env_file_path = spec.get("env_file") or find_env_file()

    rt = runtime_state if runtime_state is not None else {}
    rt.setdefault("llm_model", model)
    rt.setdefault("llm_base_url", base_url)
    rt.setdefault("harness", harness_name)
    rt.setdefault("api_key", api_key)
    rt.setdefault("custom_base_url", "")

    env_cache: dict[str, Any] = {"mtime": -1.0, "data": {}}

    def _refresh_provider_creds() -> None:
        if env_file_path:
            try:
                st = os.stat(env_file_path)
                if st.st_mtime != env_cache["mtime"]:
                    env_cache["data"] = read_env_dict(env_file_path)
                    env_cache["mtime"] = st.st_mtime
            except OSError:
                pass
        _, resolved_url, resolved_key = resolve_provider_credentials(
            rt.get("llm_model"),
            rt.get("harness"),
            env_cache["data"],
            fallback_base_url=base_url,
            fallback_api_key=api_key,
        )
        rt["llm_base_url"] = (rt.get("custom_base_url") or resolved_url or base_url).rstrip("/")
        rt["api_key"] = resolved_key or api_key

    _refresh_provider_creds()

    client_box: list[Any] = [None]
    pace_state: dict[str, Any] = {
        "next_at": 0.0,
        "cooldown_until": 0.0,
        "min_interval": (60.0 / rpm) if rpm > 0 else 0.0,
        "total_rpm": total_rpm,
        "control_mtime": -1.0,
        "last_check": 0.0,
    }
    pace_lock: list[Optional[asyncio.Lock]] = [None]

    def _refresh_rpm_control(now: float) -> None:
        if (now - pace_state["last_check"]) < 0.35:
            return
        pace_state["last_check"] = now
        if control_path:
            try:
                st = os.stat(control_path)
                if st.st_mtime != pace_state["control_mtime"]:
                    with open(control_path, encoding="utf-8") as f:
                        data = json.load(f)
                    pace_state["control_mtime"] = st.st_mtime
                    if data.get("rpm") is not None:
                        new_total = float(data["rpm"])
                        pace_state["total_rpm"] = max(0.0, new_total)
                        new_worker_rpm = (pace_state["total_rpm"] / workers) if pace_state["total_rpm"] > 0 else 0.0
                        new_interval = (60.0 / new_worker_rpm) if new_worker_rpm > 0 else 0.0
                        pace_state["min_interval"] = new_interval
                        if pace_state["next_at"] > now + new_interval:
                            pace_state["next_at"] = now + new_interval
                    if isinstance(data.get("llm_model"), str) and data["llm_model"].strip():
                        rt["llm_model"] = data["llm_model"].strip()
                    if isinstance(data.get("llm_base_url"), str) and data["llm_base_url"].strip():
                        rt["custom_base_url"] = data["llm_base_url"].strip().rstrip("/")
                    if isinstance(data.get("harness"), str) and data["harness"].strip():
                        rt["harness"] = data["harness"].strip().lower()
            except FileNotFoundError:
                pass
            except Exception:
                pass
        _refresh_provider_creds()

    def _append_rate_event(event_type: str, **extra: Any) -> None:
        if not rate_events_path:
            return
        try:
            os.makedirs(os.path.dirname(rate_events_path), exist_ok=True)
            row = {
                "ts": time.time(),
                "type": event_type,
                "worker_id": worker_id,
                "rpm": round(pace_state["total_rpm"], 2),
                **extra,
            }
            with open(rate_events_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        except Exception:
            pass

    def _notify_phase(phase: str) -> None:
        if on_phase is None or slot_var is None:
            return
        sid = slot_var.get()
        if sid is None:
            return
        try:
            on_phase(sid, phase)
        except Exception:
            pass

    async def _wait_slot() -> None:
        if pace_lock[0] is None:
            pace_lock[0] = asyncio.Lock()
        async with pace_lock[0]:
            now = time.monotonic()
            _refresh_rpm_control(now)
            min_interval = pace_state["min_interval"]
            if min_interval <= 0 and pace_state["cooldown_until"] <= now:
                _notify_phase("llm_infer")
                return
            target = max(now, pace_state["next_at"], pace_state["cooldown_until"])
            wait = target - now
            pace_state["next_at"] = target + min_interval
        if wait > 0.08:
            _notify_phase("rpm_wait")
            await asyncio.sleep(wait)
        elif wait > 0:
            await asyncio.sleep(wait)
        _notify_phase("llm_infer")

    async def llm(messages: list[dict[str, Any]]) -> LLMResponse:
        if client_box[0] is None:
            client_box[0] = httpx.AsyncClient(
                timeout=timeout,
                limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
            )
        client = client_box[0]
        last: Optional[Exception] = None
        for attempt in range(retries):
            await _wait_slot()
            cur_model = rt["llm_model"]
            cur_url = rt["llm_base_url"].rstrip("/")
            cur_key = rt.get("api_key") or api_key
            cur_harness = resolve_harness(rt.get("harness", "auto"), cur_model)
            payload = {
                "model": cur_model,
                "messages": _normalize_openai_messages(messages),
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            try:
                resp = await client.post(
                    f"{cur_url}/chat/completions",
                    json=payload,
                    headers={"Authorization": f"Bearer {cur_key}"},
                )
                resp.raise_for_status()
                message = resp.json()["choices"][0]["message"]
                content, reasoning = cur_harness.extract_response(message)
                return LLMResponse(content=content, reasoning_content=reasoning)
            except Exception as exc:  # 网络抖动或 429 限流：共享冷却 + 带随机抖动的指数退避
                last = exc
                delay = min(1.5 * (2 ** attempt), 30.0) * random.uniform(0.8, 1.25)
                if isinstance(exc, httpx.HTTPStatusError) and exc.response is not None:
                    status = exc.response.status_code
                    if status == 429:
                        ra = exc.response.headers.get("Retry-After")
                        try:
                            delay = max(float(ra), 2.0) * random.uniform(0.95, 1.35) if ra else min(4.0 * (1.8 ** attempt), 65.0) * random.uniform(0.8, 1.3)
                        except ValueError:
                            delay = min(4.0 * (1.8 ** attempt), 65.0) * random.uniform(0.8, 1.3)
                        pace_state["cooldown_until"] = max(
                            pace_state["cooldown_until"],
                            time.monotonic() + min(delay, 20.0),
                        )
                        _append_rate_event(
                            "429",
                            attempt=attempt + 1,
                            delay=round(delay, 2),
                            retry_after=ra,
                        )
                        _notify_phase("rate_limit")
                    elif 400 <= status < 500 and status not in (408, 429):
                        break
                await asyncio.sleep(delay)
        raise RuntimeError(f"LLM 调用失败: {type(last).__name__}: {last}")

    return llm


# ---------- 工具 ----------
def build_tools(spec: dict):
    """返回 (tools, 需要保活的资源)。spec 同样是纯 dict。"""
    from .server import http_browse_tool, http_search_tool

    if spec.get("retriever_url"):
        url = spec["retriever_url"]
        tools = {
            "search": http_search_tool(url, default_topk=spec.get("topk", 10)),
            "browse": http_browse_tool(url),
        }
        return tools, None

    # 进程内检索：带索引和编码器，省掉一层 HTTP，代价是每个 worker 各占一份内存
    from .retriever import FlatRetriever

    retriever = FlatRetriever(
        index_glob=spec["index_glob"],
        corpus_path=spec.get("corpus_path"),
        model_path=spec.get("model_path"),
        device=spec.get("device", "auto"),
        preview_tokens=spec.get("preview_tokens", 64),
    )

    def search(query: str, top_k: int = spec.get("topk", 10)) -> dict:
        hits = retriever.search_text(query, topk=top_k)
        return {
            "text": "\n\n".join(f"[{h.docid}] {h.text}" for h in hits),
            "documents": [h.docid for h in hits],
        }

    def browse(docid: str) -> dict:
        return {"text": retriever.get_document(docid), "documents": [docid]}

    return {"search": search, "browse": browse}, retriever


# ---------- 本地检索服务 ----------
def start_local_server(spec: dict, port: int = 8137, retriever=None):
    """在主进程起一份检索服务（一个索引 + 一个编码器），actor 只连 URL。

    为什么不在 actor 里各建一份：4 个 actor 各加载 1.2G 编码器 + 0.41G 索引会直接把
    内存打爆（实测 worker 被系统杀掉）。支持传入已有 retriever 实例以便多轮复用。
    """
    import socket
    import threading

    import uvicorn

    from .retriever import FlatRetriever
    from .server import create_app

    if retriever is None:
        retriever = FlatRetriever(
            index_glob=spec["index_glob"],
            corpus_path=spec.get("corpus_path"),
            model_path=spec.get("model_path"),
            device=spec.get("device", "auto"),
            preview_tokens=spec.get("preview_tokens", 64),
        )
    if spec.get("adapter_path"):
        retriever.commit_adapter(path=spec["adapter_path"], version=os.path.basename(spec["adapter_path"]))
    if port == 0:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            port = int(s.getsockname()[1])
    server = uvicorn.Server(uvicorn.Config(create_app(retriever), host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(400):
        if server.started:
            break
        time.sleep(0.05)
    if not server.started:
        raise RuntimeError(f"检索服务没起来（端口 {port}）")
    return f"http://127.0.0.1:{port}", (retriever, server, thread)


def stop_local_server(handle) -> None:
    """关闭 start_local_server 起的 uvicorn 线程并释放端口。"""
    if not handle or not isinstance(handle, tuple) or len(handle) < 3:
        return
    _, server, thread = handle
    server.should_exit = True
    thread.join(timeout=5.0)


# ---------- Ray worker ----------
def _atomic_write_json(path: str, payload: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)
    os.replace(tmp, path)


class EvalWorker(RolloutActorWorker):
    """在 actor 进程里按 spec 自建 LLM 与工具，避免把闭包/句柄 pickle 过去。"""

    def __init__(
        self,
        llm_spec: dict,
        tools_spec: dict,
        config: RolloutConfig,
        worker_id: int = 0,
        telemetry_dir: Optional[str] = None,
    ) -> None:
        llm_cfg = dict(llm_spec)
        if telemetry_dir:
            llm_cfg["telemetry_dir"] = telemetry_dir
        llm_cfg["worker_id"] = worker_id
        self.worker_id = worker_id
        self.telemetry_dir = telemetry_dir
        self._slots: dict[str, dict[str, Any]] = {
            str(s): {"slot_id": s, "phase": "idle"} for s in range(max(1, config.max_concurrency))
        }
        self._completed = 0
        self._total_search = 0
        self._total_browse = 0
        self._slot_var = contextvars.ContextVar(f"_active_slot_{worker_id}", default=None)
        self._runtime_state: dict[str, Any] = {
            "llm_model": str(llm_cfg.get("model") or ""),
            "llm_base_url": str(llm_cfg.get("base_url") or "").rstrip("/"),
            "harness": str(llm_cfg.get("harness") or "auto"),
        }
        llm = build_llm(
            llm_cfg,
            on_phase=self._on_llm_phase,
            slot_var=self._slot_var,
            runtime_state=self._runtime_state,
        )
        tools, keepalive = build_tools(tools_spec)
        super().__init__(
            llm=llm,
            tools=tools,
            config=config,
            retriever=keepalive,
            tool_parser=self._parse_tool,
        )
        self._flush_worker_state()

    def _parse_tool(self, text: str) -> Optional[tuple[str, dict[str, Any]]]:
        h = resolve_harness(self._runtime_state.get("harness", "auto"), self._runtime_state.get("llm_model"))
        return h.parse_tool_call(text)

    def _on_llm_phase(self, sid: str, phase: str) -> None:
        cur = self._slots.get(str(sid))
        if cur is None or cur.get("phase") == phase:
            return
        now = time.time()
        cur["phase"] = phase
        cur["phase_since"] = now
        cur["updated_at"] = now
        self._flush_worker_state()

    def _flush_worker_state(self) -> None:
        if not self.telemetry_dir:
            return
        try:
            _atomic_write_json(
                os.path.join(self.telemetry_dir, f"worker_{self.worker_id}.json"),
                {
                    "worker_id": self.worker_id,
                    "pid": os.getpid(),
                    "updated_at": time.time(),
                    "completed": self._completed,
                    "total_search": self._total_search,
                    "total_browse": self._total_browse,
                    "slots": self._slots,
                },
            )
        except Exception:
            pass

    def _append_event(self, ev: dict[str, Any]) -> None:
        if not self.telemetry_dir:
            return
        try:
            os.makedirs(self.telemetry_dir, exist_ok=True)
            with open(os.path.join(self.telemetry_dir, "events.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps({"worker_id": self.worker_id, **ev}, ensure_ascii=False) + "\n")
        except Exception:
            pass

    def _on_event(self, ev: dict[str, Any]) -> None:
        sid = str(ev.get("slot_id", 0))
        self._slot_var.set(sid)
        cur = self._slots.setdefault(sid, {"slot_id": int(sid), "phase": "idle"})
        kind = ev.get("event")
        cur["updated_at"] = ev.get("ts", time.time())
        cur["phase"] = ev.get("phase", cur.get("phase", "idle"))
        if ev.get("query_id") is not None:
            cur["query_id"] = ev["query_id"]
        if ev.get("prompt"):
            cur["prompt"] = ev["prompt"]
        if "turn" in ev:
            cur["turn"] = ev["turn"]
        if kind == "dispatch":
            cur["started_at"] = ev.get("ts", time.time())
            cur["phase_since"] = ev.get("ts", time.time())
            cur["active_tool"] = None
            cur["n_search"] = 0
            cur["n_browse"] = 0
            cur["tool_arg"] = ""
            cur["reasoning_preview"] = ""
            cur["reasoning_chars"] = 0
            cur["llm_ms"] = None
            cur["tool_ms"] = None
            cur["error"] = None
            self._append_event(ev)
        elif kind == "llm_start":
            cur["phase_since"] = ev.get("ts", time.time())
            cur["active_tool"] = None
        elif kind == "tool_start":
            cur["phase_since"] = ev.get("ts", time.time())
            cur["active_tool"] = ev.get("tool_name")
            cur["action"] = ev.get("action")
            cur["tool_arg"] = ev.get("tool_arg", "")
            cur["llm_ms"] = ev.get("llm_ms")
            cur["reasoning_chars"] = ev.get("reasoning_chars", 0)
            cur["reasoning_preview"] = ev.get("reasoning_preview", "")
            if ev.get("tool_name") == "search":
                cur["n_search"] = cur.get("n_search", 0) + 1
                self._total_search += 1
            elif ev.get("tool_name") == "browse":
                cur["n_browse"] = cur.get("n_browse", 0) + 1
                self._total_browse += 1
            self._append_event(ev)
        elif kind == "tool_done":
            cur["tool_ms"] = ev.get("tool_ms")
            cur["top_docs"] = ev.get("top_docs", [])
            self._append_event(ev)
        elif kind == "llm_done":
            cur["llm_ms"] = ev.get("llm_ms")
            cur["action"] = ev.get("action")
            cur["reasoning_chars"] = ev.get("reasoning_chars", 0)
            cur["reasoning_preview"] = ev.get("reasoning_preview", "")
            cur["answer_preview"] = ev.get("answer_preview", "")
            self._append_event(ev)
        elif kind == "done":
            cur["phase"] = "idle"
            cur["last_elapsed"] = ev.get("elapsed")
            cur["last_turns"] = ev.get("turns")
            cur["error"] = ev.get("error")
            self._completed += 1
            self._append_event(ev)
        self._flush_worker_state()

    async def generate_batch(self, prompts: Sequence[str], query_ids: Optional[Sequence[str]] = None) -> list[Trajectory]:
        return await super().generate_batch(prompts, on_event=self._on_event, query_ids=query_ids)

    async def run_one(self, prompt: str, query_id: str, slot_id: int) -> Trajectory:
        """单槽位流式执行一题，由主进程动态派发，消除批内木桶尾延迟。"""
        return await self.agent.agent.run(
            prompt,
            on_event=self._on_event,
            query_id=query_id,
            slot_id=slot_id,
        )


# ---------- 主流程 ----------
def chunk(seq: Sequence, n: int) -> list[list]:
    if n <= 0:
        return [list(seq)]
    size = max(1, (len(seq) + n - 1) // n)
    return [list(seq[i : i + size]) for i in range(0, len(seq), size)]


def build_records(rows: Sequence[dict], trajs: Sequence[Trajectory], qrels: Optional[dict] = None) -> list[dict]:
    qrels = qrels or {}
    ev_q = qrels.get("evidence", {})
    gold_q = qrels.get("gold", {})
    neg_q = qrels.get("negative", {})
    records = []
    for row, traj in zip(rows, trajs):
        pred = traj.final_answer or ""
        gold = row.get("answer", "")
        rec = {
            "query_id": str(row.get("query_id")),
            "query": row["query"],
            "gold": gold,
            "pred": pred,
            "em": exact_match(pred, gold),
            "contains_gold": contains_gold(pred, gold),
            "turns": traj.turns,
            "error": traj.error,
            "elapsed": round(traj.elapsed, 2),
            "n_search": sum(1 for c in traj.tool_calls if c.name == "search"),
            "n_browse": sum(1 for c in traj.tool_calls if c.name == "browse"),
            "final_reasoning": traj.final_reasoning,
            "reasoning_contents": traj.reasoning_contents,
            "tool_calls": [
                {
                    "name": c.name,
                    "arguments": c.arguments,
                    "documents": c.documents,
                    "reasoning_content": c.reasoning_content,
                }
                for c in traj.tool_calls
            ],
        }
        qid = rec["query_id"]
        evidence = ev_q.get(qid, set())
        rec["metrics"] = retrieval_metrics(rec, evidence, gold_q.get(qid, set()), neg_q.get(qid, set()))
        records.append(rec)
    return records


def flush_outputs(out_dir: str, records: Sequence[dict]) -> None:
    """每批结束就把已有记录写盘：中途停止也不会白跑。"""
    if not out_dir:
        return
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "trajectories.jsonl"), "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    partial = {
        "n": len(records),
        "em": round(sum(r["em"] for r in records) / max(len(records), 1), 4),
        "retrieval": aggregate_metrics(records),
        "partial": True,
    }
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(partial, f, ensure_ascii=False, indent=2)


def load_existing_records(out_dir: str) -> dict[str, dict]:
    """从已有 trajectories.jsonl 里加载已完成且无报错的记录，供 --resume 续跑。"""
    if not out_dir:
        return {}
    path = os.path.join(out_dir, "trajectories.jsonl")
    if not os.path.isfile(path):
        return {}
    done: dict[str, dict] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            qid = str(rec.get("query_id", ""))
            if qid and not rec.get("error"):
                done[qid] = rec
    return done


def summarize_records(records: Sequence[dict], *, elapsed: float, workers: int, batch_size: int,
                      per_worker: int, concurrency: int, config_meta: Optional[dict] = None,
                      trajs: Sequence[Trajectory] = ()) -> dict:
    n = max(len(records), 1)
    summary = {
        "n": len(records),
        "workers": workers,
        "batch_size": batch_size,
        "per_worker": per_worker,
        "concurrency_per_worker": concurrency,
        "elapsed_sec": round(elapsed, 1),
        "em": round(sum(r["em"] for r in records) / n, 4),
        "contains_gold": round(sum(r["contains_gold"] for r in records) / n, 4),
        "failed": sum(1 for r in records if r["error"]),
        "avg_turns": round(sum(r["turns"] for r in records) / n, 2),
        "avg_search": round(sum(r["n_search"] for r in records) / n, 2),
        "avg_browse": round(sum(r["n_browse"] for r in records) / n, 2),
        "browse_per_search": round(
            sum(r["n_browse"] for r in records) / max(sum(r["n_search"] for r in records), 1), 3
        ),
        "retrieval": aggregate_metrics(records),
        "trajectory_stats": summarize_trajectories(trajs) if trajs else {"n": len(records)},
    }
    if config_meta:
        summary["config"] = config_meta
    return summary


async def run_eval(args, *, retriever=None) -> dict:
    qid_filter = load_query_ids(args.query_ids_file) if getattr(args, "query_ids_file", None) else None
    rows = load_queries(args.queries, limit=args.limit, offset=args.offset, query_ids=qid_filter)
    if not rows:
        raise SystemExit("没有题目可跑")

    existing = load_existing_records(args.out) if getattr(args, "resume", False) else {}
    pending_rows = [r for r in rows if str(r.get("query_id")) not in existing]
    if existing:
        logger.info("resume: 复用已完成 %d 条，剩余待跑 %d 条", len(rows) - len(pending_rows), len(pending_rows))

    batch_size = min(args.batch_size, max(len(pending_rows), 1))
    per_worker = max(1, -(-batch_size // args.workers))  # 向上取整
    concurrency = args.max_concurrency or per_worker  # 默认让分到的条全部在飞
    logger.info(
        "题目 %d 条（待跑 %d 条） | 每批 %d 条 → %d 个 worker × %d 条并发（每 worker 同时 %d 条）",
        len(rows), len(pending_rows), batch_size, args.workers, per_worker, concurrency,
    )

    total_rpm = float(getattr(args, "rpm", 0) or 0)
    worker_rpm = (total_rpm / max(args.workers, 1)) if total_rpm > 0 else 0.0
    harness_name = str(getattr(args, "harness", "auto") or "auto")
    llm_spec = {
        "kind": args.llm_kind,
        "base_url": args.llm_base_url,
        "model": args.llm_model,
        "harness": harness_name,
        "api_key": args.llm_api_key,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "rpm": worker_rpm,
        "total_rpm": total_rpm,
        "workers": max(args.workers, 1),
        "env_file": find_env_file(),
    }
    config_meta = {
        "llm_kind": args.llm_kind,
        "llm_base_url": args.llm_base_url if args.llm_kind != "mock" else None,
        "llm_model": args.llm_model,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "max_turns": args.max_turns,
        "topk": args.topk,
        "preview_tokens": args.preview_tokens,
        "model_path": args.model_path,
        "adapter_path": getattr(args, "adapter_path", None),
        "index_glob": args.index_glob,
        "queries": args.queries,
        "query_ids_file": getattr(args, "query_ids_file", None),
        "offset": args.offset,
        "limit": args.limit,
    }
    keepalive = None
    tools_spec = {
        "retriever_url": args.retriever_url,
        "topk": args.topk,
        "preview_tokens": args.preview_tokens,
    }

    qrels = {
        "evidence": load_qrels(os.path.join(args.qrels_dir, "qrels_evidence.txt")),
        "gold": load_qrels(os.path.join(args.qrels_dir, "qrels_gold.txt")),
        "negative": load_qrels(os.path.join(args.qrels_dir, "qrels_negative.txt")),
    }
    logger.info(
        "qrels: evidence %d 题 / gold %d 题 / negative %d 题",
        len(qrels["evidence"]), len(qrels["gold"]), len(qrels["negative"]),
    )

    done_by_qid: dict[str, dict] = {
        str(r.get("query_id")): existing[str(r.get("query_id"))]
        for r in rows
        if str(r.get("query_id")) in existing
    }
    trajs: list[Trajectory] = []
    t0 = time.time()

    if pending_rows:
        if not tools_spec["retriever_url"]:
            if not args.index_glob and retriever is None:
                raise SystemExit("要么给 --retriever-url，要么给 --index-glob 让主进程起一个本地检索服务")
            tools_spec["retriever_url"], keepalive = start_local_server(
                {
                    "index_glob": resolve_glob(args.index_glob) if args.index_glob else "",
                    "corpus_path": resolve_path(args.corpus_path) if args.corpus_path else None,
                    "model_path": resolve_path(args.model_path) if args.model_path else None,
                    "adapter_path": resolve_path(args.adapter_path) if getattr(args, "adapter_path", None) else None,
                    "device": args.device,
                    "preview_tokens": args.preview_tokens,
                },
                port=args.serve_port,
                retriever=retriever,
            )
            logger.info("本地检索服务已起: %s", tools_spec["retriever_url"])
        config = RolloutConfig(
            max_concurrency=concurrency, max_turns=args.max_turns, system_prompt=BROWSECOMP_SYSTEM
        )

        init_ray()
        import ray

        telemetry_dir = os.path.join(args.out, "live") if args.out else None
        worker_cls = ray.remote(EvalWorker)
        actor_concurrency = max(concurrency * 2, 16)
        workers = [
            worker_cls.options(max_concurrency=actor_concurrency).remote(
                llm_spec, tools_spec, config, worker_id=wi, telemetry_dir=telemetry_dir
            )
            for wi in range(args.workers)
        ]

        total_slots = args.workers * concurrency
        flush_every = max(8, min(16, batch_size // 2))
        n_batches = max(1, (len(pending_rows) + batch_size - 1) // batch_size)
        queue: asyncio.Queue = asyncio.Queue()
        for r in pending_rows:
            queue.put_nowait(r)
        in_flight: set[str] = set()
        completed_new = 0
        recent_records: list[dict] = []

        def _write_dispatch(status: str) -> None:
            if not telemetry_dir:
                return
            cur_batch = min(n_batches, completed_new // batch_size + (1 if status == "running" else 0))
            _atomic_write_json(
                os.path.join(telemetry_dir, "dispatch.json"),
                {
                    "status": status,
                    "mode": "streaming",
                    "batch": cur_batch,
                    "n_batches": n_batches,
                    "total_queries": len(rows),
                    "completed_queries": len(done_by_qid),
                    "in_flight_qids": sorted(in_flight),
                    "remaining_queries": queue.qsize(),
                    "workers": args.workers,
                    "concurrency_per_worker": concurrency,
                    "total_slots": total_slots,
                    "retriever_url": tools_spec["retriever_url"],
                    "llm_model": args.llm_model,
                    "harness": harness_name,
                    "model_path": args.model_path,
                    "max_tokens": args.max_tokens,
                    "rpm": total_rpm,
                    "started_at": t0,
                    "updated_at": time.time(),
                },
            )

        async def _slot_pump(wi: int, si: int) -> None:
            nonlocal completed_new
            # 轻微错峰起步（每槽位间隔 0.12s），避免首轮 16 路同一毫秒齐射撞 429
            await asyncio.sleep((wi * concurrency + si) * 0.12)
            while True:
                try:
                    row = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                qid = str(row.get("query_id"))
                in_flight.add(qid)
                _write_dispatch("running")
                traj = await workers[wi].run_one.remote(build_prompt(row), qid, si)
                trajs.append(traj)
                rec = build_records([row], [traj], qrels)[0]
                done_by_qid[rec["query_id"]] = rec
                recent_records.append(rec)
                in_flight.discard(qid)
                completed_new += 1
                _write_dispatch("running")

                if completed_new % flush_every == 0 or completed_new == len(pending_rows):
                    ordered = [done_by_qid[str(r.get("query_id"))] for r in rows if str(r.get("query_id")) in done_by_qid]
                    chunk_recs = recent_records[:]
                    recent_records.clear()
                    logger.info(
                        "流式进度 %d/%d (总 %d/%d): 本段 %d 条, 累计 EM %.2f%%, 累计证据召回 %.2f%%, "
                        "本段平均轮数 %.1f, search %.1f, browse %.1f, 在途 %d, 用时 %.0fs",
                        completed_new, len(pending_rows), len(ordered), len(rows), len(chunk_recs),
                        100 * sum(r["em"] for r in ordered) / len(ordered),
                        100 * (aggregate_metrics(ordered).get("evidence_recall_macro") or 0.0),
                        sum(r["turns"] for r in chunk_recs) / max(len(chunk_recs), 1),
                        sum(r["n_search"] for r in chunk_recs) / max(len(chunk_recs), 1),
                        sum(r["n_browse"] for r in chunk_recs) / max(len(chunk_recs), 1),
                        len(in_flight),
                        time.time() - t0,
                    )
                    flush_outputs(args.out, ordered)

        try:
            _write_dispatch("running")
            await asyncio.gather(
                *[_slot_pump(wi, si) for wi in range(args.workers) for si in range(concurrency)]
            )
            _write_dispatch("completed")
        finally:
            for w in workers:
                try:
                    ray.kill(w)
                except Exception:
                    pass
            stop_local_server(keepalive)

    elapsed = time.time() - t0
    records = [done_by_qid[str(r.get("query_id"))] for r in rows if str(r.get("query_id")) in done_by_qid]
    summary = summarize_records(
        records,
        elapsed=elapsed,
        workers=args.workers,
        batch_size=batch_size,
        per_worker=per_worker,
        concurrency=concurrency,
        config_meta=config_meta,
        trajs=trajs,
    )
    return {"summary": summary, "records": records}


def write_report(summary: dict, path: str) -> str:
    """把免 LLM 的指标写成 markdown，方便直接看。"""
    r = summary.get("retrieval", {})

    def pct(v):
        return "—" if v is None else f"{v * 100:.2f}%"

    def num(v):
        return "—" if v is None else f"{v}"

    lines = [
        "# BrowseComp-Plus 评测报告",
        "",
        f"- 题目数：{summary['n']}（每批 {summary['batch_size']}，{summary['workers']} 个 worker × 每批 {summary['per_worker']} 条）",
        f"- 总耗时：{summary['elapsed_sec']} 秒",
        f"- 失败轨迹：{summary['failed']}",
        "",
        "## 任务指标（字符串归一化，不调 LLM）",
        "",
        "| 指标 | 值 | 说明 |",
        "|---|---|---|",
        f"| EM | {pct(summary['em'])} | 归一化后完全匹配 |",
        f"| 含答案 | {pct(summary['contains_gold'])} | 预测里包含标准答案 |",
        "",
        "## 检索指标（qrels 比对，不调 LLM）",
        "",
        "| 指标 | 值 | 说明 |",
        "|---|---|---|",
        f"| 证据召回（宏） | {pct(r.get('evidence_recall_macro'))} | 每题命中证据数 ÷ 该题证据数，再平均 |",
        f"| 证据召回（微） | {pct(r.get('evidence_recall_micro'))} | 全部命中证据数 ÷ 全部证据数 |",
        f"| 证据召回（仅浏览） | {pct(r.get('evidence_recall_browsed'))} | 只算真正打开过的文档 |",
        f"| 证据命中率 | {pct(r.get('evidence_hit_rate'))} | 至少命中一条证据的题占比 |",
        f"| 证据命中率（仅浏览） | {pct(r.get('evidence_hit_rate_browsed'))} | 至少打开一条证据的题占比 |",
        f"| 金文档召回 | {pct(r.get('gold_recall'))} | 对照 qrels_gold |",
        f"| 难负例召回 | {pct(r.get('negative_recall'))} | 召回到的难负例占比，越低越好 |",
        f"| 难负例召回（仅浏览） | {pct(r.get('negative_recall_browsed'))} | 打开过的难负例占比 |",
        f"| 首搜 nDCG@10 | {num(r.get('first_search_ndcg10'))} | 第一次搜索按证据算 |",
        f"| 平均去重文档数 | {num(r.get('avg_unique_docs'))} | 一条轨迹里搜过的不重复文档 |",
        f"| 重复召回率 | {pct(r.get('duplicate_rate'))} | 搜索结果里重复条目的比例 |",
        "",
        "## 执行效率",
        "",
        "| 指标 | 值 |",
        "|---|---|",
        f"| 平均轮数 | {summary['avg_turns']} |",
        f"| 平均 search 次数 | {summary['avg_search']} |",
        f"| 平均 browse 次数 | {summary['avg_browse']} |",
        f"| browse / search | {summary['browse_per_search']} |",
        "",
        "> 未包含需要 LLM 的指标（官方 Accuracy、Calibration Error、Citation Precision/Recall）。",
    ]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return path


def main() -> None:
    loaded = load_env()
    if loaded:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
        logger.info(".env 已加载 %d 个键: %s", len(loaded), sorted(loaded))

    ap = argparse.ArgumentParser(description="BrowseComp-Plus 评测（Ray 多 worker）")
    ap.add_argument("--queries", default=env("ISP_QUERIES", "data/browsecomp_plus/processed/queries.jsonl"))
    ap.add_argument("--query-ids-file", default=None, help="只评测该文件里列出的 query_id（支持 JSON 数组 / folds 字典 / 每行一个 ID）")
    ap.add_argument("--qrels-dir", default=env("ISP_QRELS_DIR", "data/browsecomp_plus/processed"))
    ap.add_argument("--limit", type=int, default=0, help="总共跑多少题，0 表示全部")
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=int(env("ISP_BATCH_SIZE", 64)), help="每次下发的题数，按 worker 数均分")
    ap.add_argument("--workers", type=int, default=int(env("ISP_WORKERS", 4)))
    ap.add_argument("--out", default=env("ISP_OUT", "runs/eval"))
    ap.add_argument("--max-turns", type=int, default=int(env("ISP_MAX_TURNS", 50)))
    ap.add_argument("--max-concurrency", type=int, default=None,
                    help="每个 worker 同时在跑的条数，默认等于 batch/workers")
    ap.add_argument("--topk", type=int, default=int(env("ISP_TOPK", 10)))
    ap.add_argument("--preview-tokens", type=int, default=int(env("ISP_PREVIEW_TOKENS", 64)))

    ap.add_argument("--retriever-url", default=env("ISP_RETRIEVER_URL"), help="给了就连现成服务，否则主进程起一个")
    ap.add_argument("--serve-port", type=int, default=int(env("ISP_SERVE_PORT", 8137)))
    ap.add_argument("--index-glob", default=env("ISP_INDEX_GLOB"))
    ap.add_argument("--corpus-path", default=env("ISP_CORPUS_PATH"))
    ap.add_argument("--model-path", default=env("ISP_MODEL_PATH"))
    ap.add_argument("--adapter-path", default=None, help="挂载冻结索引的 query-side adapter .pt 权重")
    ap.add_argument("--device", default=env("ISP_DEVICE", "auto"))

    ap.add_argument("--llm-kind", default="openai", choices=["openai", "mock"])
    ap.add_argument("--llm-base-url", default=env("ISP_LLM_BASE_URL", "http://127.0.0.1:8000/v1"))
    ap.add_argument("--llm-model", default=env("ISP_LLM_MODEL", "Qwen3-32B"))
    ap.add_argument("--harness", default=env("ISP_HARNESS", "auto"), choices=list(AVAILABLE_HARNESSES),
                    help="工具解析与推理提取 harness（auto / hy / deepseek，可运行期热切换）")
    ap.add_argument("--llm-api-key", default=env("ISP_LLM_API_KEY"))
    ap.add_argument("--temperature", type=float, default=float(env("ISP_TEMPERATURE", 0.0)))
    ap.add_argument("--max-tokens", type=int, default=int(env("ISP_MAX_TOKENS", 16384)))
    ap.add_argument("--rpm", type=float, default=float(env("ISP_LLM_RPM", 120)),
                    help="全局 LLM 每分钟最大请求数（自动均分到各 worker，0 表示不限速）")
    ap.add_argument("--resume", action="store_true", help="跳过 --out/trajectories.jsonl 中已完成且无报错的题目")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    result = asyncio.run(run_eval(args))

    os.makedirs(args.out, exist_ok=True)
    traj_path = os.path.join(args.out, "trajectories.jsonl")
    with open(traj_path, "w", encoding="utf-8") as f:
        for r in result["records"]:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(result["summary"], f, ensure_ascii=False, indent=2)
    report_path = write_report(result["summary"], os.path.join(args.out, "report.md"))

    s = result["summary"]
    r = s.get("retrieval", {})

    def pct(v):
        return "—" if v is None else f"{v * 100:.2f}%"

    print(f"\n题目 {s['n']} | 失败 {s['failed']} | 总耗时 {s['elapsed_sec']}s")
    print(f"并行: {s['workers']} worker × 每批 {s['per_worker']} 条（每 worker 同时 {s['concurrency_per_worker']} 条）")
    print("\n[任务]")
    print(f"  EM {pct(s['em'])} | 含答案 {pct(s['contains_gold'])}")
    print("\n[检索]")
    print(f"  证据召回 宏 {pct(r.get('evidence_recall_macro'))} | 微 {pct(r.get('evidence_recall_micro'))} "
          f"| 仅浏览 {pct(r.get('evidence_recall_browsed'))}")
    print(f"  证据命中率 {pct(r.get('evidence_hit_rate'))} | 仅浏览 {pct(r.get('evidence_hit_rate_browsed'))} "
          f"| 金文档召回 {pct(r.get('gold_recall'))}")
    print(f"  难负例召回 {pct(r.get('negative_recall'))} | 仅浏览 {pct(r.get('negative_recall_browsed'))} "
          f"| 首搜 nDCG@10 {r.get('first_search_ndcg10')}")
    print("\n[效率]")
    print(f"  平均轮数 {s['avg_turns']} | search {s['avg_search']} | browse {s['avg_browse']} "
          f"| browse/search {s['browse_per_search']}")
    print(f"\n轨迹: {traj_path}\n报告: {report_path}")


if __name__ == "__main__":
    main()
