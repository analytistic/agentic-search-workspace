"""ISP Lab 实时监控前端：参考 IoA Lab 拓扑画布与侧栏交互风格，查看任务发放、4 Worker × 16 并发槽位、MPS 检索与 LLM 推理。

启动：
    python -m isp.dashboard --runs-dir runs --port 8188
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from typing import Any, Optional

import httpx
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .envfile import mask_secret, read_env_dict, resolve_provider_credentials, update_env_file
from .eval import aggregate_metrics
from .harness import AVAILABLE_HARNESSES, MODEL_PRESETS


def _pid_alive(pid: Any) -> bool:
    try:
        p = int(pid)
        if p <= 0:
            return False
        os.kill(p, 0)
        return True
    except (ValueError, TypeError, ProcessLookupError):
        return False
    except PermissionError:
        return True


def _safe_read_json(path: str) -> Optional[dict]:
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _tail_lines(path: str, max_lines: int = 80) -> list[str]:
    if not os.path.isfile(path):
        return []
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
        return [line.rstrip("\n") for line in lines[-max_lines:]]
    except Exception:
        return []


def _tail_jsonl(path: str, max_items: int = 120) -> list[dict]:
    out: list[dict] = []
    for line in _tail_lines(path, max_lines=max_items):
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except Exception:
            continue
    return out


def _discover_runs(runs_dir: str) -> list[dict[str, Any]]:
    """扫描 runs/ 下所有包含轨迹、summary 或 live 目录的实验目录。"""
    found: dict[str, dict[str, Any]] = {}
    if not os.path.isdir(runs_dir):
        return []
    for root, dirs, files in os.walk(runs_dir):
        rel = os.path.relpath(root, runs_dir)
        if rel == ".":
            continue
        has_traj = "trajectories.jsonl" in files
        has_sum = "summary.json" in files
        has_live = "live" in dirs
        if has_traj or has_sum or has_live:
            mtime = os.path.getmtime(root)
            for fn in ("trajectories.jsonl", "summary.json"):
                fp = os.path.join(root, fn)
                if os.path.isfile(fp):
                    mtime = max(mtime, os.path.getmtime(fp))
            live_dir = os.path.join(root, "live")
            if os.path.isdir(live_dir):
                for fp in glob.glob(os.path.join(live_dir, "*")):
                    try:
                        mtime = max(mtime, os.path.getmtime(fp))
                    except OSError:
                        pass
            found[rel] = {
                "name": rel,
                "path": root,
                "has_live": has_live,
                "has_trajectories": has_traj,
                "mtime": mtime,
            }
    return sorted(found.values(), key=lambda x: x["mtime"], reverse=True)


def _parse_etime_seconds(etime: str) -> int:
    """把 ps 的 etime（如 12:34、1:02:03、2-03:04:05）转成秒。"""
    s = etime.strip()
    days = 0
    if "-" in s:
        d_part, s = s.split("-", 1)
        days = int(d_part) if d_part.isdigit() else 0
    parts = [int(p) for p in s.split(":") if p.isdigit()]
    if len(parts) == 2:
        return days * 86400 + parts[0] * 60 + parts[1]
    if len(parts) == 3:
        return days * 86400 + parts[0] * 3600 + parts[1] * 60 + parts[2]
    return 0


def _inspect_os_processes() -> dict[str, Any]:
    """读取本机活跃的 isp.eval / Ray EvalWorker / MPS 检索服务进程与 socket 连接。"""
    procs: list[dict[str, Any]] = []
    active_port: Optional[int] = None
    active_out: Optional[str] = None
    active_llm_model: Optional[str] = None
    elapsed_sec = 0
    try:
        out = subprocess.check_output(
            ["ps", "-eo", "pid,ppid,pcpu,rss,etime,command"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        for line in out.splitlines()[1:]:
            parts = line.strip().split(None, 5)
            if len(parts) < 6:
                continue
            pid, ppid, pcpu, rss_kb, etime, cmd = parts
            role = None
            if "isp.eval" in cmd:
                role = "coordinator+mps_retriever"
                elapsed_sec = max(elapsed_sec, _parse_etime_seconds(etime))
                m_port = re.search(r"--serve-port\s+(\d+)", cmd)
                if m_port:
                    active_port = int(m_port.group(1))
                m_out = re.search(r"--out\s+(\S+)", cmd)
                if m_out:
                    active_out = m_out.group(1)
                m_model = re.search(r"--llm-model\s+(\S+)", cmd)
                if m_model:
                    active_llm_model = m_model.group(1)
            elif "isp.finetune" in cmd:
                role = "mps_finetune"
                elapsed_sec = max(elapsed_sec, _parse_etime_seconds(etime))
            elif "ray::EvalWorker" in cmd:
                role = "ray_eval_worker"
            elif "run_baselines_830.sh" in cmd:
                role = "baseline_runner"
            if role:
                procs.append(
                    {
                        "pid": int(pid),
                        "ppid": int(ppid),
                        "role": role,
                        "cpu_pct": float(pcpu),
                        "rss_mb": round(int(rss_kb) / 1024, 1),
                        "etime": etime,
                        "cmd": cmd[:180],
                    }
                )
    except Exception:
        pass

    sockets_by_pid: dict[int, int] = {}
    ports_to_check = [active_port] if active_port else [8137, 8138, 8139, 8140]
    retriever_health: Optional[dict[str, Any]] = None
    retriever_stats: Optional[dict[str, Any]] = None
    detected_port = active_port

    for port in ports_to_check:
        try:
            r = httpx.get(f"http://127.0.0.1:{port}/health", timeout=0.35)
            if r.status_code == 200:
                retriever_health = r.json()
                detected_port = port
                try:
                    rs = httpx.get(f"http://127.0.0.1:{port}/stats", timeout=0.35)
                    if rs.status_code == 200:
                        retriever_stats = rs.json()
                except Exception:
                    pass
                break
        except Exception:
            continue

    if detected_port:
        try:
            lsof_out = subprocess.check_output(
                ["lsof", "-nP", f"-iTCP:{detected_port}"],
                text=True,
                stderr=subprocess.DEVNULL,
            )
            for line in lsof_out.splitlines()[1:]:
                if "ESTABLISHED" in line:
                    cols = line.split()
                    if len(cols) >= 2 and cols[1].isdigit():
                        pid_i = int(cols[1])
                        sockets_by_pid[pid_i] = sockets_by_pid.get(pid_i, 0) + 1
        except Exception:
            pass

    for p in procs:
        p["active_sockets"] = sockets_by_pid.get(p["pid"], 0)

    return {
        "processes": procs,
        "active_port": detected_port,
        "active_out": active_out,
        "active_llm_model": active_llm_model,
        "elapsed_sec": elapsed_sec,
        "retriever_health": retriever_health,
        "retriever_stats": retriever_stats,
    }


def _load_trajectories(run_path: str) -> list[dict]:
    path = os.path.join(run_path, "trajectories.jsonl")
    if not os.path.isfile(path):
        return []
    out: list[dict] = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        out.append(json.loads(line))
                    except Exception:
                        continue
    except Exception:
        return []
    return out


def _compute_run_metrics(records: list[dict], summary: Optional[dict]) -> dict[str, Any]:
    if not records:
        return {
            "n": (summary or {}).get("n", 0),
            "em": (summary or {}).get("em"),
            "contains_gold": (summary or {}).get("contains_gold"),
            "failed": (summary or {}).get("failed", 0),
            "avg_turns": (summary or {}).get("avg_turns"),
            "avg_search": (summary or {}).get("avg_search"),
            "avg_browse": (summary or {}).get("avg_browse"),
            "total_search": 0,
            "total_browse": 0,
            "retrieval": (summary or {}).get("retrieval", {}),
        }
    n = len(records)
    return {
        "n": n,
        "em": round(sum(1 for r in records if r.get("em")) / n, 4),
        "contains_gold": round(sum(1 for r in records if r.get("contains_gold")) / n, 4),
        "failed": sum(1 for r in records if r.get("error")),
        "avg_turns": round(sum(r.get("turns", 0) for r in records) / n, 2),
        "avg_search": round(sum(r.get("n_search", 0) for r in records) / n, 2),
        "avg_browse": round(sum(r.get("n_browse", 0) for r in records) / n, 2),
        "total_search": sum(r.get("n_search", 0) for r in records),
        "total_browse": sum(r.get("n_browse", 0) for r in records),
        "avg_elapsed": round(sum(r.get("elapsed", 0.0) for r in records) / n, 1),
        "retrieval": aggregate_metrics(records),
    }


def _parse_log_dispatch(log_lines: list[str]) -> dict[str, Any]:
    stage = ""
    total = 0
    batch_size = 32
    workers = 4
    concurrency = 4
    batches_done = 0
    n_batches = 0
    for line in log_lines:
        if "===" in line:
            stage = line.split("===", 1)[-1].replace("===", "").strip()
        m = re.search(r"题目\s+(\d+)\s+条.*每批\s+(\d+)\s+条\s*→\s*(\d+)\s+个\s+worker.*同时\s+(\d+)\s+条", line)
        if m:
            total, batch_size, workers, concurrency = map(int, m.groups())
        mb = re.search(r"batch\s+(\d+)/(\d+)\s+完成", line)
        if mb:
            batches_done, n_batches = map(int, mb.groups())
    return {
        "stage": stage,
        "total_queries": total,
        "batch_size": batch_size,
        "workers": workers,
        "concurrency_per_worker": concurrency,
        "total_slots": workers * concurrency,
        "batches_done": batches_done,
        "n_batches": n_batches or ((total + batch_size - 1) // batch_size if total else 0),
    }


_MODEL_PRESETS = {
    "base": "data/isp/models/Qwen3-Embedding-0.6B",
    "lrat": "data/isp/models/LRAT-Qwen3-Embedding-0.6B",
}
_DEFAULT_INDEX_GLOB = "data/isp/indexes/browsecomp-plus-indexes/qwen3-embedding-0.6b/corpus.*.pkl"
_DEFAULT_CORPUS_PATH = "data/browsecomp_plus/raw/corpus"
_RUN_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")


class CreateRunRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)
    llm_model: str = "hy4-flash"
    harness: str = "auto"
    limit: int = Field(default=0, ge=0)
    workers: int = Field(default=4, ge=1, le=16)
    max_concurrency: int = Field(default=4, ge=1, le=32)
    max_tokens: int = Field(default=16384, ge=256, le=65536)
    max_turns: int = Field(default=50, ge=1, le=200)
    rpm: float = Field(default=120.0, ge=0.0, le=10000.0)
    model_preset: str = "base"
    model_path: Optional[str] = None
    resume: bool = False
    launch: bool = True


class UpdateRpmRequest(BaseModel):
    rpm: float = Field(..., ge=0.0, le=600.0)


class UpdateRuntimeRequest(BaseModel):
    llm_model: Optional[str] = None
    harness: Optional[str] = None
    llm_base_url: Optional[str] = None


class ProviderConfigPatch(BaseModel):
    base_url: Optional[str] = None
    model: Optional[str] = None
    api_key: Optional[str] = None


class UpdateConfigRequest(BaseModel):
    hy: Optional[ProviderConfigPatch] = None
    deepseek: Optional[ProviderConfigPatch] = None
    max_tokens: Optional[int] = Field(default=None, ge=256, le=65536)
    rpm: Optional[float] = Field(default=None, ge=0.0, le=10000.0)
    harness: Optional[str] = None


class TestProviderRequest(BaseModel):
    provider: str = "hy"
    base_url: Optional[str] = None
    model: Optional[str] = None
    api_key: Optional[str] = None


def _merge_control_json(live_dir: str, patch: dict[str, Any]) -> dict[str, Any]:
    os.makedirs(live_dir, exist_ok=True)
    ctrl_path = os.path.join(live_dir, "control.json")
    cur = _safe_read_json(ctrl_path) or {}
    cur.update({k: v for k, v in patch.items() if v is not None})
    cur["updated_at"] = time.time()
    tmp_path = f"{ctrl_path}.tmp.{os.getpid()}"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(cur, f, ensure_ascii=False)
    os.replace(tmp_path, ctrl_path)
    return cur


def _load_rate_monitor(
    live_dir: str,
    dispatch: Optional[dict[str, Any]],
    now_ts: float,
    window_sec: int = 1800,
) -> dict[str, Any]:
    """读取最近 30 分钟的 429 限流事件、RPM 调整记录及最近 1 分钟实测 RPM。"""
    cutoff = now_ts - window_sec
    points_429: list[dict[str, Any]] = []
    rpm_changes: list[dict[str, Any]] = []
    if live_dir:
        rate_path = os.path.join(live_dir, "rate_events.jsonl")
        if os.path.isfile(rate_path):
            try:
                with open(rate_path, encoding="utf-8", errors="replace") as f:
                    for line in f:
                        if not line.strip():
                            continue
                        try:
                            ev = json.loads(line)
                        except Exception:
                            continue
                        ts = float(ev.get("ts") or 0)
                        if ts < cutoff or ts > now_ts + 10:
                            continue
                        kind = ev.get("type")
                        if kind == "429":
                            points_429.append(
                                {
                                    "ts": ts,
                                    "worker_id": ev.get("worker_id", 0),
                                    "attempt": ev.get("attempt", 1),
                                    "delay": ev.get("delay"),
                                    "retry_after": ev.get("retry_after"),
                                    "rpm": ev.get("rpm"),
                                }
                            )
                        elif kind == "rpm_change":
                            rpm_changes.append({"ts": ts, "rpm": ev.get("rpm")})
            except Exception:
                pass

    points_429.sort(key=lambda x: x["ts"])
    rpm_changes.sort(key=lambda x: x["ts"])

    actual_rpm_1m = 0
    if live_dir:
        ev_path = os.path.join(live_dir, "events.jsonl")
        if os.path.isfile(ev_path):
            one_min_ago = now_ts - 60.0
            for ev in _tail_jsonl(ev_path, max_items=700):
                ts = float(ev.get("ts") or 0)
                if ts >= one_min_ago and ev.get("event") in ("tool_start", "llm_done"):
                    actual_rpm_1m += 1

    ctrl = _safe_read_json(os.path.join(live_dir, "control.json")) if live_dir else None
    target_rpm: float = 120.0
    if ctrl and ctrl.get("rpm") is not None:
        target_rpm = float(ctrl["rpm"])
    elif dispatch and dispatch.get("rpm") is not None:
        target_rpm = float(dispatch["rpm"])

    workers = int((dispatch or {}).get("workers") or 4)
    total_429 = len(points_429)
    return {
        "window_sec": window_sec,
        "target_rpm": round(target_rpm, 1),
        "actual_rpm_1m": actual_rpm_1m,
        "workers": max(workers, 1),
        "points_429": points_429,
        "rpm_changes": rpm_changes,
        "total_429_30m": total_429,
        "max_429_30m": total_429,
    }


def _resolve_run_path(runs_dir: str, name: str) -> str:
    """安全解析 runs_dir 下的实验子目录，拒绝路径穿越或指向 runs_dir 自身。"""
    clean = (name or "").strip().strip("/")
    if not clean or "\\" in clean or ".." in clean.split("/"):
        raise HTTPException(status_code=400, detail="非法的实验目录名称")
    base = os.path.realpath(runs_dir)
    target = os.path.realpath(os.path.join(base, clean))
    if target == base or not target.startswith(base + os.sep):
        raise HTTPException(status_code=400, detail="实验目录超出允许范围")
    return target


def _stop_run_processes(run_path: str, managed_procs: dict[str, subprocess.Popen]) -> list[int]:
    """停止正在写入该 run_path 的评测进程（含由看板启动的进程组与外部 isp.eval / Ray worker）。"""
    stopped: list[int] = []
    target_abs = os.path.realpath(run_path)

    proc = managed_procs.pop(target_abs, None)
    if proc is not None and proc.poll() is None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            stopped.append(proc.pid)
        except OSError:
            pass

    os_info = _inspect_os_processes()
    eval_pids: set[int] = set()
    eval_ppids: set[int] = set()
    for p in os_info.get("processes", []):
        if p["role"] in ("coordinator+mps_retriever", "mps_finetune"):
            m_out = re.search(r"--out(?:-model)?\s+(\S+)", p["cmd"])
            if m_out:
                cand = os.path.realpath(m_out.group(1))
                # 支持相对路径（相对于 runs_dir 的父目录）
                if not os.path.isabs(m_out.group(1)):
                    parent_dir = os.path.dirname(os.path.dirname(target_abs))
                    cand_rel = os.path.realpath(os.path.join(parent_dir, m_out.group(1)))
                else:
                    cand_rel = cand
                if target_abs in (cand, cand_rel) or cand.startswith(target_abs + os.sep) or cand_rel.startswith(target_abs + os.sep):
                    eval_pids.add(p["pid"])
                    eval_ppids.add(p["ppid"])

    kill_pids = set(eval_pids)
    if eval_pids:
        for p in os_info.get("processes", []):
            if p["role"] == "baseline_runner" and p["pid"] in eval_ppids:
                kill_pids.add(p["pid"])
            elif p["role"] == "ray_eval_worker":
                kill_pids.add(p["pid"])

    for pid in sorted(kill_pids):
        try:
            os.kill(pid, signal.SIGTERM)
            stopped.append(pid)
        except OSError:
            pass

    if kill_pids or proc is not None:
        deadline = time.time() + 2.5
        while time.time() < deadline:
            alive = []
            for pid in kill_pids:
                try:
                    os.kill(pid, 0)
                    alive.append(pid)
                except OSError:
                    pass
            if not alive and (proc is None or proc.poll() is not None):
                break
            time.sleep(0.1)
        for pid in kill_pids:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except OSError:
                pass

    return sorted(set(stopped))


def create_dashboard_app(runs_dir: str, log_file: str) -> FastAPI:
    app = FastAPI(title="ISP Lab · 16并发检索推理网络")
    managed_procs: dict[str, subprocess.Popen] = {}
    workspace_dir = os.path.dirname(os.path.abspath(runs_dir))
    env_path = os.path.join(workspace_dir, ".env")

    def _build_config_view() -> dict[str, Any]:
        emap = read_env_dict(env_path)
        hy_url = emap.get("ISP_HY_BASE_URL") or emap.get("ISP_LLM_BASE_URL") or ""
        hy_model = emap.get("ISP_HY_MODEL") or emap.get("ISP_LLM_MODEL") or "hy4-flash"
        hy_key = emap.get("ISP_HY_API_KEY") or emap.get("ISP_LLM_API_KEY") or ""

        ds_url = emap.get("ISP_DEEPSEEK_BASE_URL") or "https://api.deepseek.com/v1"
        ds_model = emap.get("ISP_DEEPSEEK_MODEL") or "deepseek-reasoner"
        ds_key = emap.get("ISP_DEEPSEEK_API_KEY") or ""
        ds_fallback = bool(not ds_key and emap.get("ISP_LLM_API_KEY"))

        return {
            "env_file": env_path,
            "hy": {
                "base_url": hy_url,
                "model": hy_model,
                "has_api_key": bool(hy_key),
                "api_key_masked": mask_secret(hy_key),
            },
            "deepseek": {
                "base_url": ds_url,
                "model": ds_model,
                "has_api_key": bool(ds_key),
                "api_key_masked": mask_secret(ds_key),
                "uses_fallback_key": ds_fallback,
            },
            "defaults": {
                "max_tokens": int(emap.get("ISP_MAX_TOKENS") or 16384),
                "rpm": float(emap.get("ISP_LLM_RPM") or 120),
                "harness": (emap.get("ISP_HARNESS") or "auto").lower(),
            },
        }

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return DASHBOARD_HTML

    @app.get("/api/overview")
    def overview(run: Optional[str] = Query(default=None)) -> dict[str, Any]:
        runs = _discover_runs(runs_dir)
        os_info = _inspect_os_processes()

        selected_name = run
        if selected_name and not any(r["name"] == selected_name for r in runs):
            selected_name = None
        if not selected_name and os_info.get("active_out"):
            rel_active = os.path.relpath(os.path.abspath(os_info["active_out"]), os.path.abspath(runs_dir))
            if not rel_active.startswith(".."):
                selected_name = rel_active
                if not any(r["name"] == rel_active for r in runs):
                    runs.insert(
                        0,
                        {
                            "name": rel_active,
                            "path": os.path.join(runs_dir, rel_active),
                            "has_live": False,
                            "has_trajectories": False,
                            "mtime": time.time(),
                        },
                    )
        if not selected_name and runs:
            selected_name = runs[0]["name"]

        run_path = os.path.join(runs_dir, selected_name) if selected_name else ""
        per_run_log = os.path.join(run_path, "run.log") if run_path else ""
        effective_log = per_run_log if (per_run_log and os.path.isfile(per_run_log)) else log_file
        log_lines = _tail_lines(effective_log, max_lines=120)
        log_dispatch = _parse_log_dispatch(log_lines)
        summary = _safe_read_json(os.path.join(run_path, "summary.json")) if run_path else None
        records = _load_trajectories(run_path) if run_path else []
        metrics = _compute_run_metrics(records, summary)

        live_dir = os.path.join(run_path, "live") if run_path else ""
        dispatch = _safe_read_json(os.path.join(live_dir, "dispatch.json")) if live_dir else None
        worker_states: list[dict] = []
        if live_dir and os.path.isdir(live_dir):
            for wf in sorted(glob.glob(os.path.join(live_dir, "worker_*.json"))):
                ws = _safe_read_json(wf)
                if ws:
                    worker_states.append(ws)
        events = _tail_jsonl(os.path.join(live_dir, "events.jsonl"), max_items=120) if live_dir else []

        ray_workers = sorted(
            [p for p in os_info["processes"] if p["role"] == "ray_eval_worker"],
            key=lambda x: x["pid"],
        )
        is_active_run = bool(
            os_info.get("active_out")
            and selected_name
            and os.path.abspath(os_info["active_out"]) == os.path.abspath(run_path)
        )
        now_ts = time.time()
        any_worker_alive = any(_pid_alive(ws.get("pid")) for ws in worker_states)
        dispatch_starting = bool(
            dispatch
            and dispatch.get("status") == "running"
            and not worker_states
            and (now_ts - float(dispatch.get("updated_at") or 0)) < 15.0
        )
        is_running = bool(is_active_run or any_worker_alive or dispatch_starting)
        if dispatch and dispatch.get("status") == "running" and not is_running:
            dispatch = {**dispatch, "status": "stopped"}

        slots: list[dict[str, Any]] = []
        telemetry_mode = "live_slots" if worker_states else "process_fallback"
        if worker_states:
            for ws in sorted(worker_states, key=lambda x: x.get("worker_id", 0)):
                wid = ws.get("worker_id", 0)
                ws_alive = is_active_run or _pid_alive(ws.get("pid"))
                slot_map = ws.get("slots", {})
                for sid_str in sorted(slot_map.keys(), key=lambda x: int(x)):
                    st = dict(slot_map[sid_str])
                    if not ws_alive and not is_running:
                        st["phase"] = "idle"
                    st["worker_id"] = wid
                    st["worker_pid"] = ws.get("pid")
                    st["label"] = f"W{wid}-S{sid_str}"
                    st["id"] = f"slot-{wid}-{sid_str}"
                    slots.append(st)
        else:
            recent_recs = records[-16:]
            n_workers = max(len(ray_workers), 4)
            now_s = time.time()
            for wi in range(n_workers):
                proc = ray_workers[wi] if (is_active_run and wi < len(ray_workers)) else None
                for si in range(4):
                    idx = wi * 4 + si
                    rec = recent_recs[idx] if idx < len(recent_recs) else None
                    if proc is not None:
                        # 正在运行中的第 1 阶段：结合真实 socket/CPU 活跃态 + 最近落盘样本信息展示
                        sock_busy = proc["active_sockets"] > 0 and si < proc["active_sockets"]
                        phase = "retrieve" if sock_busy else "llm_infer"
                        last_call = (rec["tool_calls"][-1] if rec and rec.get("tool_calls") else None)
                        last_r = ""
                        if rec:
                            last_r = rec.get("final_reasoning") or ""
                            if not last_r and rec.get("reasoning_contents"):
                                for rc in reversed(rec["reasoning_contents"]):
                                    if rc:
                                        last_r = rc
                                        break
                        slots.append(
                            {
                                "id": f"slot-{wi}-{si}",
                                "label": f"W{wi}-S{si}",
                                "worker_id": wi,
                                "slot_id": si,
                                "worker_pid": proc["pid"],
                                "phase": phase,
                                "query_id": f"B{log_dispatch['batches_done'] + 1}·S{idx + 1}",
                                "last_qid": rec.get("query_id") if rec else None,
                                "prompt": (
                                    f"Batch {log_dispatch['batches_done'] + 1} 并发执行中（上题 #{rec['query_id']} · {rec['turns']}轮）"
                                    if rec
                                    else f"Batch {log_dispatch['batches_done'] + 1} 正在并行推理/检索（PID {proc['pid']}）"
                                ),
                                "turn": rec.get("turns") if rec else "…",
                                "n_search": rec.get("n_search") if rec else "…",
                                "n_browse": rec.get("n_browse") if rec else "…",
                                "tool_arg": (
                                    (last_call.get("arguments") or {}).get("query")
                                    or (last_call.get("arguments") or {}).get("docid")
                                    or ""
                                )
                                if last_call
                                else "",
                                "reasoning_chars": sum(len(x or "") for x in (rec or {}).get("reasoning_contents") or []),
                                "reasoning_preview": last_r[-200:] if last_r else "",
                                "last_elapsed": rec.get("elapsed") if rec else None,
                                "em": rec.get("em") if rec else None,
                                "active_sockets": proc["active_sockets"],
                                "updated_at": now_s,
                            }
                        )
                    elif rec is not None:
                        last_call = rec["tool_calls"][-1] if rec.get("tool_calls") else None
                        last_r = rec.get("final_reasoning") or ""
                        if not last_r and rec.get("reasoning_contents"):
                            for rc in reversed(rec["reasoning_contents"]):
                                if rc:
                                    last_r = rc
                                    break
                        slots.append(
                            {
                                "id": f"slot-{wi}-{si}",
                                "label": f"W{wi}-S{si}",
                                "worker_id": wi,
                                "slot_id": si,
                                "worker_pid": None,
                                "phase": "done_ok" if rec.get("em") else ("error" if rec.get("error") else "done"),
                                "query_id": rec.get("query_id"),
                                "last_qid": rec.get("query_id"),
                                "prompt": (rec.get("query") or "")[:120],
                                "turn": rec.get("turns"),
                                "n_search": rec.get("n_search"),
                                "n_browse": rec.get("n_browse"),
                                "tool_arg": (
                                    (last_call.get("arguments") or {}).get("query")
                                    or (last_call.get("arguments") or {}).get("docid")
                                    or ""
                                )
                                if last_call
                                else "",
                                "reasoning_chars": sum(len(x or "") for x in rec.get("reasoning_contents") or []),
                                "reasoning_preview": last_r[-200:],
                                "last_elapsed": rec.get("elapsed"),
                                "em": rec.get("em"),
                                "pred": rec.get("pred"),
                            }
                        )
                    else:
                        slots.append(
                            {
                                "id": f"slot-{wi}-{si}",
                                "label": f"W{wi}-S{si}",
                                "worker_id": wi,
                                "slot_id": si,
                                "phase": "idle",
                            }
                        )

        # 汇总 4 个 Worker 节点摘要
        workers_summary: list[dict[str, Any]] = []
        for wi in range(4):
            w_slots = [s for s in slots if s.get("worker_id") == wi]
            proc = ray_workers[wi] if (is_active_run and wi < len(ray_workers)) else None
            ws = next((x for x in worker_states if x.get("worker_id") == wi), None)
            busy_count = sum(1 for s in w_slots if s.get("phase") in ("llm_infer", "rpm_wait", "rate_limit", "retrieve", "browse"))
            workers_summary.append(
                {
                    "id": f"worker-{wi}",
                    "worker_id": wi,
                    "label": f"Worker {wi}",
                    "pid": (ws or {}).get("pid") or (proc or {}).get("pid"),
                    "cpu_pct": (proc or {}).get("cpu_pct", 0.0),
                    "rss_mb": (proc or {}).get("rss_mb", 0.0),
                    "active_sockets": (proc or {}).get("active_sockets", 0),
                    "active_slots": busy_count,
                    "capacity": len(w_slots) or 4,
                    "completed": (ws or {}).get("completed", 0),
                }
            )

        # 如果没有 live events.jsonl，从最近完成的轨迹里生成结构化检索/推理事件流供侧栏「消息」浏览
        synthetic_events: list[dict[str, Any]] = []
        if not events and records:
            eid = 1
            for rec in records[-12:]:
                qid = rec.get("query_id")
                for ti, c in enumerate(rec.get("tool_calls") or []):
                    arg = (c.get("arguments") or {}).get("query") or (c.get("arguments") or {}).get("docid") or ""
                    docs = c.get("documents") or []
                    synthetic_events.append(
                        {
                            "id": eid,
                            "ts": time.time(),
                            "event": "tool_done",
                            "worker_id": hash(str(qid)) % 4,
                            "slot_id": ti % 4,
                            "query_id": qid,
                            "tool_name": c.get("name"),
                            "tool_arg": arg,
                            "top_docs": docs[:5],
                            "reasoning_preview": (c.get("reasoning_content") or "")[-140:],
                        }
                    )
                    eid += 1
                synthetic_events.append(
                    {
                        "id": eid,
                        "ts": time.time(),
                        "event": "done",
                        "worker_id": hash(str(qid)) % 4,
                        "slot_id": 0,
                        "query_id": qid,
                        "final_answer": rec.get("pred") or "",
                        "em": rec.get("em"),
                        "turns": rec.get("turns"),
                        "elapsed": rec.get("elapsed"),
                    }
                )
                eid += 1

        traj_summaries = [
            {
                "query_id": r.get("query_id"),
                "query": (r.get("query") or "")[:140],
                "gold": r.get("gold"),
                "pred": r.get("pred"),
                "em": r.get("em"),
                "contains_gold": r.get("contains_gold"),
                "turns": r.get("turns"),
                "n_search": r.get("n_search"),
                "n_browse": r.get("n_browse"),
                "elapsed": r.get("elapsed"),
                "error": r.get("error"),
                "ev_recall": (r.get("metrics") or {}).get("evidence_recall"),
                "reasoning_chars": sum(len(x or "") for x in r.get("reasoning_contents") or []),
            }
            for r in reversed(records[-250:])
        ]

        now_ts = time.time()
        rate_monitor = _load_rate_monitor(live_dir, dispatch, now_ts)
        ctrl = _safe_read_json(os.path.join(live_dir, "control.json")) if live_dir else None
        active_llm = (
            (ctrl or {}).get("llm_model")
            or (dispatch or {}).get("llm_model")
            or os_info.get("active_llm_model")
            or "hy4-flash"
        )
        active_harness = (
            (ctrl or {}).get("harness")
            or (dispatch or {}).get("harness")
            or "auto"
        )

        cfg_view = _build_config_view()
        model_presets: list[str] = []
        for m_item in (cfg_view["hy"]["model"], cfg_view["deepseek"]["model"], *MODEL_PRESETS):
            if m_item and m_item not in model_presets:
                model_presets.append(m_item)

        return {
            "now": now_ts,
            "status": "running" if is_running else "idle",
            "elapsed_sec": os_info.get("elapsed_sec", 0),
            "runs": [r["name"] for r in runs],
            "selected_run": selected_name,
            "telemetry_mode": telemetry_mode,
            "llm_model": active_llm,
            "harness": active_harness,
            "dispatch": dispatch or log_dispatch,
            "metrics": metrics,
            "workers": workers_summary,
            "slots": slots,
            "events": list(reversed((events or synthetic_events)[-80:])),
            "os": os_info,
            "trajectories": traj_summaries,
            "log_tail": log_lines[-60:],
            "rate_monitor": rate_monitor,
            "runtime_control": {
                "llm_model": active_llm,
                "harness": active_harness,
                "available_harnesses": list(AVAILABLE_HARNESSES),
                "model_presets": model_presets,
            },
        }

    @app.get("/api/config")
    def get_config() -> dict[str, Any]:
        return _build_config_view()

    @app.post("/api/config")
    def save_config(req: UpdateConfigRequest) -> dict[str, Any]:
        updates: dict[str, str] = {}
        if req.hy is not None:
            if req.hy.base_url is not None and req.hy.base_url.strip():
                u = req.hy.base_url.strip().rstrip("/")
                updates["ISP_HY_BASE_URL"] = u
                updates["ISP_LLM_BASE_URL"] = u
            if req.hy.model is not None and req.hy.model.strip():
                m = req.hy.model.strip()
                updates["ISP_HY_MODEL"] = m
                updates["ISP_LLM_MODEL"] = m
            if req.hy.api_key is not None and req.hy.api_key.strip():
                k = req.hy.api_key.strip()
                updates["ISP_HY_API_KEY"] = k
                updates["ISP_LLM_API_KEY"] = k
        if req.deepseek is not None:
            if req.deepseek.base_url is not None and req.deepseek.base_url.strip():
                updates["ISP_DEEPSEEK_BASE_URL"] = req.deepseek.base_url.strip().rstrip("/")
            if req.deepseek.model is not None and req.deepseek.model.strip():
                updates["ISP_DEEPSEEK_MODEL"] = req.deepseek.model.strip()
            if req.deepseek.api_key is not None and req.deepseek.api_key.strip():
                updates["ISP_DEEPSEEK_API_KEY"] = req.deepseek.api_key.strip()
        if req.max_tokens is not None:
            updates["ISP_MAX_TOKENS"] = str(int(req.max_tokens))
        if req.rpm is not None:
            updates["ISP_LLM_RPM"] = str(round(float(req.rpm), 1)).rstrip("0").rstrip(".")
        if req.harness is not None:
            h = req.harness.strip().lower()
            if h not in AVAILABLE_HARNESSES:
                raise HTTPException(status_code=400, detail=f"不支持的 harness: {h}")
            updates["ISP_HARNESS"] = h
        if updates:
            update_env_file(env_path, updates)
        return {"saved": True, "updated_keys": sorted(updates.keys()), "config": _build_config_view()}

    @app.post("/api/config/test")
    def test_provider_config(req: TestProviderRequest) -> dict[str, Any]:
        emap = read_env_dict(env_path)
        prov = (req.provider or "hy").strip().lower()
        default_model = (
            (emap.get("ISP_DEEPSEEK_MODEL") or "deepseek-reasoner")
            if prov == "deepseek"
            else (emap.get("ISP_HY_MODEL") or emap.get("ISP_LLM_MODEL") or "hy4-flash")
        )
        model = (req.model or "").strip() or default_model
        _, resolved_url, resolved_key = resolve_provider_credentials(model, prov, emap)
        base_url = ((req.base_url or "").strip() or resolved_url).rstrip("/")
        api_key = (req.api_key or "").strip() or resolved_key
        if not base_url:
            return {"ok": False, "error": "Base URL 不能为空"}
        t0 = time.perf_counter()
        try:
            resp = httpx.post(
                f"{base_url}/chat/completions",
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": "Reply with OK"}],
                    "temperature": 0.0,
                    "max_tokens": 32,
                },
                headers={"Authorization": f"Bearer {api_key}"},
                timeout=20.0,
            )
            ms = round((time.perf_counter() - t0) * 1000, 1)
            if resp.status_code >= 400:
                return {"ok": False, "status": resp.status_code, "latency_ms": ms, "error": resp.text[:220]}
            data = resp.json()
            msg = ((data.get("choices") or [{}])[0]).get("message") or {}
            preview = (msg.get("content") or msg.get("reasoning_content") or "OK")[:80]
            return {"ok": True, "status": resp.status_code, "latency_ms": ms, "model": model, "reply": preview}
        except Exception as exc:
            ms = round((time.perf_counter() - t0) * 1000, 1)
            return {"ok": False, "latency_ms": ms, "error": f"{type(exc).__name__}: {exc}"}

    @app.post("/api/runs/{name:path}/rpm")
    def update_run_rpm(name: str, req: UpdateRpmRequest) -> dict[str, Any]:
        run_path = _resolve_run_path(runs_dir, name)
        if not os.path.exists(run_path):
            raise HTTPException(status_code=404, detail=f"实验 {name} 不存在")
        live_dir = os.path.join(run_path, "live")
        rpm_val = round(float(req.rpm), 1)
        merged = _merge_control_json(live_dir, {"rpm": rpm_val})
        try:
            with open(os.path.join(live_dir, "rate_events.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps({"ts": merged["updated_at"], "type": "rpm_change", "rpm": rpm_val}, ensure_ascii=False) + "\n")
        except Exception:
            pass
        return {"run": name, "rpm": rpm_val, "updated_at": merged["updated_at"]}

    @app.post("/api/runs/{name:path}/runtime")
    def update_run_runtime(name: str, req: UpdateRuntimeRequest) -> dict[str, Any]:
        run_path = _resolve_run_path(runs_dir, name)
        if not os.path.exists(run_path):
            raise HTTPException(status_code=404, detail=f"实验 {name} 不存在")
        patch: dict[str, Any] = {}
        if req.llm_model is not None:
            m = req.llm_model.strip()
            if not m:
                raise HTTPException(status_code=400, detail="LLM 模型名不能为空")
            patch["llm_model"] = m
        if req.harness is not None:
            h = req.harness.strip().lower()
            if h not in AVAILABLE_HARNESSES:
                raise HTTPException(status_code=400, detail=f"不支持的 harness: {h}，可选 {list(AVAILABLE_HARNESSES)}")
            patch["harness"] = h
        if req.llm_base_url is not None and req.llm_base_url.strip():
            patch["llm_base_url"] = req.llm_base_url.strip().rstrip("/")
        if not patch:
            raise HTTPException(status_code=400, detail="至少需要提供 llm_model 或 harness 之一")
        live_dir = os.path.join(run_path, "live")
        merged = _merge_control_json(live_dir, patch)
        try:
            with open(os.path.join(live_dir, "rate_events.jsonl"), "a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {
                            "ts": merged["updated_at"],
                            "type": "runtime_change",
                            "llm_model": merged.get("llm_model"),
                            "harness": merged.get("harness"),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        except Exception:
            pass
        return {
            "run": name,
            "llm_model": merged.get("llm_model"),
            "harness": merged.get("harness"),
            "updated_at": merged["updated_at"],
        }

    @app.get("/api/trajectory")
    def get_trajectory(run: str = Query(...), qid: str = Query(...)) -> dict[str, Any]:
        run_path = _resolve_run_path(runs_dir, run)
        for rec in _load_trajectories(run_path):
            if str(rec.get("query_id")) == str(qid):
                return {"found": True, "record": rec}
        return {"found": False, "record": None}

    @app.post("/api/runs")
    def create_run(req: CreateRunRequest) -> dict[str, Any]:
        name = req.name.strip()
        if not _RUN_NAME_RE.match(name):
            raise HTTPException(
                status_code=400,
                detail="实验名称仅支持字母、数字、点、下划线和连字符（不能含斜杠或空格）",
            )
        run_path = _resolve_run_path(runs_dir, name)
        if os.path.exists(run_path) and not req.resume:
            raise HTTPException(status_code=409, detail=f"实验 {name} 已存在，请换个名称或先删除旧实验")

        live_dir = os.path.join(run_path, "live")
        os.makedirs(live_dir, exist_ok=True)
        model_path = (req.model_path or "").strip() or _MODEL_PRESETS.get(req.model_preset, _MODEL_PRESETS["base"])
        init_dispatch = {
            "status": "running" if req.launch else "idle",
            "mode": "streaming",
            "llm_model": req.llm_model,
            "harness": req.harness if req.harness in AVAILABLE_HARNESSES else "auto",
            "total_queries": req.limit if req.limit > 0 else 830,
            "completed_queries": 0,
            "remaining_queries": req.limit if req.limit > 0 else 830,
            "workers": req.workers,
            "concurrency_per_worker": req.max_concurrency,
            "total_slots": req.workers * req.max_concurrency,
            "in_flight_qids": [],
            "max_tokens": req.max_tokens,
            "rpm": req.rpm,
            "updated_at": time.time(),
        }
        with open(os.path.join(live_dir, "dispatch.json"), "w", encoding="utf-8") as f:
            json.dump(init_dispatch, f, ensure_ascii=False)

        pid: Optional[int] = None
        if req.launch:
            cmd = [
                sys.executable, "-m", "isp.eval",
                "--limit", str(req.limit),
                "--workers", str(req.workers),
                "--batch-size", str(max(req.workers * req.max_concurrency * 2, 16)),
                "--max-concurrency", str(req.max_concurrency),
                "--llm-model", req.llm_model,
                "--harness", init_dispatch["harness"],
                "--max-tokens", str(req.max_tokens),
                "--max-turns", str(req.max_turns),
                "--rpm", str(req.rpm),
                "--index-glob", _DEFAULT_INDEX_GLOB,
                "--corpus-path", _DEFAULT_CORPUS_PATH,
                "--model-path", model_path,
                "--serve-port", "0",
                "--out", run_path,
            ]
            if req.resume:
                cmd.append("--resume")
            run_log = os.path.join(run_path, "run.log")
            log_fh = open(run_log, "a", encoding="utf-8")
            log_fh.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] === Dashboard 启动实验 {name}: {' '.join(cmd)} ===\n")
            log_fh.flush()
            proc = subprocess.Popen(
                cmd,
                cwd=workspace_dir,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                close_fds=True,
            )
            log_fh.close()
            managed_procs[os.path.realpath(run_path)] = proc
            pid = proc.pid

        return {
            "created": name,
            "path": run_path,
            "pid": pid,
            "runs": [r["name"] for r in _discover_runs(runs_dir)],
        }

    @app.delete("/api/runs/{name:path}")
    def delete_run(name: str) -> dict[str, Any]:
        run_path = _resolve_run_path(runs_dir, name)
        if not os.path.exists(run_path):
            raise HTTPException(status_code=404, detail=f"实验 {name} 不存在")
        stopped = _stop_run_processes(run_path, managed_procs)
        shutil.rmtree(run_path)

        # 若是嵌套目录且删除后父目录已空，顺便清理空父目录（不触碰 runs_dir 本身）
        base = os.path.realpath(runs_dir)
        parent = os.path.dirname(run_path)
        while parent != base and parent.startswith(base + os.sep):
            try:
                if not os.listdir(parent):
                    os.rmdir(parent)
                    parent = os.path.dirname(parent)
                else:
                    break
            except OSError:
                break

        # 顺手删掉同名独立日志文件（若存在）
        sidecar_log = os.path.join(base, f"{name}.log")
        if os.path.isfile(sidecar_log) and os.path.realpath(sidecar_log).startswith(base + os.sep):
            try:
                os.remove(sidecar_log)
            except OSError:
                pass

        return {
            "deleted": name,
            "stopped_pids": stopped,
            "runs": [r["name"] for r in _discover_runs(runs_dir)],
        }

    return app


DASHBOARD_HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>ISP Lab · 16 并发检索推理网络</title>
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Cpath d='M7 16L16 7L25 16L16 25Z' fill='none' stroke='%23c7a2ff' stroke-width='2'/%3E%3Ccircle cx='7' cy='16' r='4.5' fill='%23ffc46b'/%3E%3Ccircle cx='25' cy='10' r='4.5' fill='%2372baff'/%3E%3Ccircle cx='25' cy='22' r='4.5' fill='%234cdeb3'/%3E%3C/svg%3E" />
<style>
* { box-sizing: border-box; }
[hidden] { display: none !important; }
body {
  --text: #d6dce5;
  --muted: #7f8a99;
  --line: #ffffff10;
  --panel: #181c23;
  --graph: #13171d;
  --rail: #101318;
  --blue: #609ee8;
  --user-tone: #8e99a8;
  --personal-tone: #7d8aa0;
  --public-tone: #609ee8;
  --individual-tone: #4ba395;
  --browse-tone: #b88c6f;
  --error-tone: #cc6870;
  --pair: #606c7e;
  --path: #5a6a82;
  --side: clamp(304px, 25vw, 372px);
  margin: 0;
  display: grid;
  grid-template-columns: var(--side) minmax(0, 1fr);
  grid-template-rows: 50px minmax(0, 1fr);
  height: 100dvh;
  min-height: 520px;
  color: var(--text);
  background: var(--rail);
  font: 13px/1.55 Inter, -apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", sans-serif;
  color-scheme: dark;
  -webkit-font-smoothing: antialiased;
}

/* 4 Curated Restrained Palettes (Dark) */
:root[data-palette="morandi"] body {
  --text: #d5d7d8;
  --muted: #848a8e;
  --panel: #1b1e21;
  --graph: #151719;
  --rail: #111315;
  --blue: #6d90b0;
  --user-tone: #93999c;
  --personal-tone: #838a96;
  --public-tone: #6d90b0;
  --individual-tone: #6c9b8c;
  --browse-tone: #b5937b;
  --error-tone: #bd6f76;
  --pair: #646a70;
  --path: #64717d;
}
:root[data-palette="obsidian"] body {
  --text: #d8dadf;
  --muted: #80858f;
  --panel: #17181c;
  --graph: #111215;
  --rail: #0d0e11;
  --blue: #d69e5c;
  --user-tone: #878b94;
  --personal-tone: #737882;
  --public-tone: #d69e5c;
  --individual-tone: #5ea3a3;
  --browse-tone: #b38262;
  --error-tone: #c95d5d;
  --pair: #595e68;
  --path: #6e685f;
}
:root[data-palette="ink"] body {
  --text: #d3dce0;
  --muted: #7b8a94;
  --panel: #161d24;
  --graph: #11171d;
  --rail: #0e1318;
  --blue: #5b8fb9;
  --user-tone: #8594a1;
  --personal-tone: #738599;
  --public-tone: #5b8fb9;
  --individual-tone: #529985;
  --browse-tone: #b58563;
  --error-tone: #c46262;
  --pair: #586978;
  --path: #54697d;
}
body.closed { --side: 0px; }

button, select, input {
  border: 0;
  font: inherit;
  color: inherit;
  background: none;
  border-radius: 3px;
  cursor: pointer;
  white-space: nowrap;
  justify-content: center;
  gap: 7px;
  padding: 0 9px;
  height: 29px;
}
input { cursor: text; }
button:hover:not(:disabled), button.selected, button:focus-visible {
  background: #ffffff0d;
  color: white;
}
button:disabled { opacity: 0.38; cursor: default; }
button:focus-visible { outline: 1px solid #89aaff; }
.grow { flex: 1; }
.spacer { flex: 1; }

header, .line, .tools, nav, .foot, button, .stat, .entry {
  display: flex;
  align-items: center;
}
header {
  grid-column: 1 / -1;
  position: relative;
  gap: 12px;
  padding: 0 16px 0 8px;
  background: var(--rail);
  border-bottom: 1px solid var(--line);
}
header b { font-size: 16px; color: #edf1f6; }
h1 {
  font-size: 13px;
  font-weight: 400;
  letter-spacing: 0.4px;
  color: #9da8b8;
  padding-left: 14px;
  border-left: 1px solid #363e49;
  margin: 0;
}
header select {
  width: auto;
  background: #222831;
  border: 1px solid #343b47;
  height: 29px;
  font-size: 12px;
  padding: 0 8px;
}
header button { font-size: 12px; }
#theme { width: 30px; padding: 0; color: var(--text); }
#status { font-size: 12px; }
#link { font-size: 11px; color: #a0aab8; }
#link:before, #status:before, .legend span:before, .key {
  content: "";
  width: 7px;
  height: 7px;
  border-radius: 50%;
  display: inline-block;
  background: var(--tone, #858f9e);
  margin-right: 7px;
  vertical-align: 1px;
  flex-shrink: 0;
}
#link:before, #status.running:before { background: #74c695; }
#link.off:before { background: #db8673; }
time {
  font: 11px ui-monospace, SFMono-Regular, Menlo, monospace;
  color: #9ca4b2;
  font-variant-numeric: tabular-nums;
}
.mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }

aside {
  grid-column: 1;
  grid-row: 2;
  display: flex;
  flex-direction: column;
  background: var(--panel);
  min-width: 0;
  overflow: hidden;
  border-right: 1px solid #ffffff08;
}
nav {
  height: 43px;
  flex-shrink: 0;
  padding: 0 10px;
  gap: 8px;
  border-bottom: 1px solid var(--line);
}
nav button {
  height: 100%;
  border-bottom: 2px solid transparent;
  border-radius: 0;
  color: #919dab;
  font-size: 12px;
  padding: 0 7px;
}
nav button.selected {
  color: #b9d2ff;
  background: none;
  border-bottom-color: #7596d3;
}
#back { font-size: 21px; color: var(--muted); font-weight: 300; padding: 0 4px; }

#intro, #detail {
  overflow-y: auto;
  flex: 1;
  scrollbar-width: thin;
  scrollbar-color: #3d444e transparent;
  padding: 0 15px 15px;
}
#detail { padding-top: 12px; }

h2 {
  font-size: 11px;
  font-weight: 500;
  letter-spacing: 0.8px;
  text-transform: uppercase;
  display: flex;
  align-items: center;
  gap: 8px;
  color: #c0c9d6;
  margin: 19px 0 8px;
}
h2 small {
  margin-left: auto;
  color: #8c96a6;
  font-size: 11px;
  font-weight: 400;
  letter-spacing: 0;
  text-transform: none;
}
p { margin: 0 0 10px; color: #a8b0bd; line-height: 1.75; }

#stats { padding: 6px 0; border-block: 1px solid var(--line); }
.stat { font-size: 12px; color: #a4aeba; gap: 9px; height: 29px; }
.stat svg { width: 15px; flex-shrink: 0; opacity: 0.85; }
.stat strong {
  margin-left: auto;
  font-size: 13px;
  font-weight: 450;
  color: #e1e5ec;
  font-variant-numeric: tabular-nums;
}
.stat small { color: #8b94a2; font-size: 11px; font-weight: 400; }

.entry {
  width: 100%;
  justify-content: flex-start;
  color: #ced4de;
  font-size: 12px;
  height: 33px;
  gap: 6px;
  padding: 0 3px;
}
.entry .key { margin: 0 2px 0 0; }
.entry small { font-size: 11px; color: #97a1b1; min-width: 44px; text-align: right; }
.entry em {
  font-style: normal;
  color: #c7cfdd;
  min-width: 42px;
  text-align: right;
  font-variant-numeric: tabular-nums;
}
.entry .track { width: 28%; margin-left: auto; height: 4px; }
#intro .entry:after {
  content: "›";
  font-size: 15px;
  color: #758190;
  margin-left: 4px;
}

.line, .tools {
  gap: 10px;
  justify-content: space-between;
  color: #aeb8c5;
  font-size: 12px;
}
#detail .line, #detail .tools { margin: 10px 0; }
.tools button, .main, #close, .btn-soft {
  background: #2a313c;
  border: 1px solid #ffffff0d;
  height: 30px;
}
button.main { background: color-mix(in srgb, var(--blue) 72%, #111); color: white; }
button.main:hover:not(:disabled) { background: color-mix(in srgb, var(--blue) 88%, #111); }

#detail select, #detail input {
  background: #141920;
  border: 1px solid #343b47;
  width: 100%;
  height: 32px;
  padding: 0 9px;
  font-size: 12px;
}

.task, .msg {
  padding: 10px 0;
  border-top: 1px solid var(--line);
  overflow-wrap: anywhere;
  color: #aeb7c4;
}
.task {
  display: flex;
  flex-direction: column;
  gap: 3px;
  cursor: pointer;
  border-radius: 3px;
  padding: 9px 6px;
}
.task:hover { background: #ffffff07; }
.task-head { display: flex; align-items: center; gap: 7px; font-size: 12px; }
.task-q { font-size: 12px; color: #d6dce6; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.task-ans { font-size: 11px; color: var(--muted); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.pill {
  font-size: 10px;
  padding: 1px 6px;
  border-radius: 99px;
  border: 1px solid var(--line);
  font-weight: 500;
}
.pill.ok { color: var(--individual-tone); border-color: color-mix(in srgb, var(--individual-tone) 38%, transparent); }
.pill.miss { color: var(--muted); }
.pill.err { color: var(--error-tone); border-color: color-mix(in srgb, var(--error-tone) 40%, transparent); }
.pill.live { color: var(--public-tone); border-color: color-mix(in srgb, var(--public-tone) 40%, transparent); }

.msg b { display: block; font-weight: 450; margin: 3px 0; color: #d8dee8; }
.msg b span { color: var(--tone, var(--text)); }
.msg p { margin: 0; white-space: pre-wrap; font-size: 12px; }

.research {
  margin: 8px 0 12px;
  padding: 8px 11px 10px;
  border-left: 2px solid var(--tone, var(--individual-tone));
  background: var(--rail);
  font-size: 12px;
  border-radius: 0 4px 4px 0;
}
.research p { margin: 4px 0; line-height: 1.55; overflow-wrap: anywhere; white-space: pre-wrap; }
.research summary { margin-top: 6px; color: var(--tone, var(--public-tone)); cursor: pointer; font-size: 11.5px; }
.logbox {
  background: var(--rail);
  border: 1px solid var(--line);
  border-radius: 4px;
  padding: 9px;
  font: 11px/1.55 ui-monospace, SFMono-Regular, Menlo, monospace;
  color: var(--muted);
  white-space: pre-wrap;
  overflow-wrap: anywhere;
  max-height: 68vh;
  overflow-y: auto;
}

.foot {
  justify-content: space-between;
  padding: 6px 12px 6px 16px;
  border-top: 1px solid var(--line);
  flex-shrink: 0;
}

/* Spatial Graph Canvas */
main {
  position: relative;
  grid-column: 2;
  grid-row: 2;
  overflow: hidden;
  background: var(--graph);
}
#canvas, #space, #nodes {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
}
#canvas {
  bottom: 136px;
  height: auto;
  touch-action: none;
  cursor: grab;
}
#canvas:active { cursor: grabbing; }
#nodes { pointer-events: none; }

.rate-dock {
  position: absolute;
  left: 0;
  right: 0;
  bottom: 0;
  height: 136px;
  background: var(--rail);
  border-top: 1px solid var(--line);
  display: flex;
  align-items: stretch;
  gap: 14px;
  padding: 8px 14px;
  z-index: 4;
}
.rate-chart-pane {
  flex: 1;
  min-width: 0;
  display: flex;
  flex-direction: column;
  gap: 4px;
}
.rate-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  font-size: 11.5px;
  color: var(--muted);
  white-space: nowrap;
}
.rate-head-left {
  display: flex;
  align-items: center;
  gap: 6px;
  min-width: 0;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.rate-head-left b {
  color: var(--text);
  font-weight: 550;
  font-size: 12px;
  flex-shrink: 0;
}
.rate-kpis {
  display: flex;
  align-items: center;
  gap: 6px;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
  flex-shrink: 0;
}
.rate-kpi {
  font-size: 11px;
  padding: 1px 7px;
  border-radius: 3px;
  background: #ffffff08;
  border: 1px solid var(--line);
}
.rate-kpi.ok { color: var(--individual-tone); }
.rate-kpi.warn { color: var(--error-tone); border-color: color-mix(in srgb, var(--error-tone) 40%, transparent); }
.rate-kpi.info { color: var(--public-tone); }
.rate-svg-wrap {
  flex: 1;
  min-height: 0;
  position: relative;
}
#rateSvg {
  width: 100%;
  height: 100%;
  display: block;
  overflow: visible;
}
.rate-tooltip {
  position: absolute;
  pointer-events: none;
  background: var(--panel);
  border: 1px solid #3b4350;
  color: var(--text);
  font-size: 11px;
  padding: 3px 7px;
  border-radius: 4px;
  white-space: nowrap;
  z-index: 8;
  display: none;
  box-shadow: 0 4px 16px #0006;
}
.rt-pane {
  width: 204px;
  flex-shrink: 0;
  border-left: 1px solid var(--line);
  padding-left: 12px;
  display: flex;
  flex-direction: column;
  justify-content: center;
  gap: 6px;
}
.rt-title {
  display: flex;
  align-items: center;
  justify-content: space-between;
  font-size: 11px;
  color: var(--muted);
}
.rt-title b { color: var(--text); font-weight: 550; font-size: 11.5px; }
.rt-row {
  display: grid;
  grid-template-columns: 48px 1fr;
  align-items: center;
  gap: 6px;
  font-size: 11px;
  color: var(--muted);
}
.rt-row select {
  width: 100%;
  height: 25px;
  font-size: 11.5px;
  padding: 0 6px;
  background: var(--panel);
  border: 1px solid var(--line);
  color: var(--text);
}
.rpm-pane {
  width: 268px;
  flex-shrink: 0;
  border-left: 1px solid var(--line);
  padding-left: 14px;
  display: flex;
  align-items: center;
  gap: 12px;
}
.rpm-wheel {
  width: 78px;
  height: 78px;
  flex-shrink: 0;
  position: relative;
  cursor: ns-resize;
  user-select: none;
  touch-action: none;
}
.rpm-wheel svg {
  width: 100%;
  height: 100%;
  display: block;
}
.rpm-wheel-val {
  position: absolute;
  inset: 0;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  pointer-events: none;
  font-variant-numeric: tabular-nums;
}
.rpm-wheel-val strong {
  font-size: 17px;
  line-height: 1.05;
  color: var(--text);
}
.rpm-wheel-val small {
  font-size: 9.5px;
  color: var(--muted);
  letter-spacing: 0.4px;
}
.rpm-controls {
  flex: 1;
  min-width: 0;
  display: flex;
  flex-direction: column;
  gap: 5px;
}
.rpm-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
  font-size: 11.5px;
  color: var(--muted);
}
.rpm-row b { color: var(--text); font-weight: 550; }
.rpm-btns {
  display: flex;
  align-items: center;
  gap: 4px;
}
.rpm-btns button {
  height: 22px;
  min-width: 26px;
  padding: 0 6px;
  font-size: 11px;
  background: #ffffff0a;
  border: 1px solid var(--line);
}
#rpmRange {
  width: 100%;
  height: 18px;
  padding: 0;
  margin: 0;
  accent-color: var(--public-tone);
  cursor: pointer;
}
.rpm-meta {
  font-size: 10.5px;
  color: var(--muted);
  display: flex;
  justify-content: space-between;
  font-variant-numeric: tabular-nums;
}
[data-theme="light"] .rate-kpi { background: #eff3f8; }
[data-theme="light"] .rate-tooltip { border-color: var(--line); box-shadow: 0 4px 14px #0001; }
[data-theme="light"] .rpm-btns button { background: #eff3f8; border-color: #d8e0ed; color: #354962; }

.toolsbar {
  position: absolute;
  top: 10px;
  right: 12px;
  background: #22272f;
  border: 1px solid var(--line);
  border-radius: 3px;
  overflow: hidden;
  display: flex;
}
.toolsbar button { width: 28px; height: 28px; padding: 0; border-radius: 0; }
.toolsbar svg { width: 15px; }

.canvas-badge {
  position: absolute;
  top: 10px;
  left: 14px;
  font-size: 11px;
  color: var(--muted);
  background: color-mix(in srgb, var(--panel) 86%, transparent);
  border: 1px solid var(--line);
  padding: 4px 10px;
  border-radius: 4px;
  pointer-events: none;
  display: flex;
  align-items: center;
  gap: 10px;
}

.legend {
  position: absolute;
  left: 14px;
  bottom: 144px;
  display: grid;
  gap: 2px;
  font-size: 11px;
  color: #abb3c0;
  pointer-events: none;
}
.legend span:before { background: var(--tone); margin-right: 6px; }

.user { --tone: var(--user-tone); }
.personal { --tone: var(--personal-tone); }
.public { --tone: var(--public-tone); }
.individual { --tone: var(--individual-tone); }
.browse-tone { --tone: var(--browse-tone); }
.idle-tone { --tone: #6c7789; }
.err-tone { --tone: var(--error-tone); }

.node {
  pointer-events: auto;
  position: absolute;
  transform: translate(-50%, -50%);
  border-radius: 50%;
  height: var(--d);
  width: var(--d);
  background: var(--tone);
  padding: 0;
  box-shadow: 0 0 0 4px color-mix(in srgb, var(--tone) 12%, transparent);
  transition: box-shadow 0.18s, background 0.25s;
}
.node:hover:not(:disabled), .node.chosen {
  background: var(--tone);
  box-shadow: 0 0 0 2px var(--graph), 0 0 0 3.5px var(--tone);
}
.node.busy:before {
  content: "";
  position: absolute;
  inset: -5px;
  border-radius: 50%;
  border: 1px solid var(--tone);
  animation: pulse 1.9s infinite;
}
@keyframes pulse {
  to { transform: scale(1.85); opacity: 0; }
}
.node.failed {
  outline: 2px solid var(--error-tone);
  outline-offset: 3px;
}
.caption {
  position: absolute;
  top: calc(100% + 7px);
  left: 50%;
  transform: translateX(-50%);
  background: color-mix(in srgb, var(--panel) 92%, transparent);
  color: var(--text);
  border-radius: 4px;
  font-size: 12px;
  font-weight: 450;
  line-height: 17px;
  padding: 2px 6px;
  white-space: nowrap;
  pointer-events: none;
}
.node.slot-node .caption {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  font-size: 11px;
  line-height: 16px;
  padding: 2px 7px;
  max-width: 280px;
}
.state-tag {
  display: inline-block;
  font-size: 10px;
  font-weight: 550;
  padding: 0 5px;
  border-radius: 3px;
  background: color-mix(in srgb, var(--tone) 15%, transparent);
  color: var(--tone);
  border: 1px solid color-mix(in srgb, var(--tone) 32%, transparent);
  flex-shrink: 0;
}
.node.slot-node .caption .meta {
  flex-direction: row;
  overflow: hidden;
  max-width: 145px;
}
.node.slot-node .caption .meta small {
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.node[data-above] .caption { bottom: calc(100% + 7px); top: auto; }
.node[data-side] .caption { top: 50%; left: calc(100% + 8px); transform: translateY(-50%); }
.node[data-side][data-west] .caption { left: auto; right: calc(100% + 8px); }

.meta, .meter, .slots {
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 4px;
}
.meta { flex-direction: column; gap: 2px; }
.meta:empty { display: none; }
.meter, .meta small { color: #b4bdca; font-size: 10px; line-height: 13px; }
.track, .slots {
  width: 44px;
  height: 3px;
  border-radius: 2px;
  background: #414857;
  overflow: hidden;
}
.track i { display: block; height: 100%; background: var(--tone); transition: width 0.35s; }
.slots { width: 100%; min-width: 42px; gap: 1.5px; background: none; }
.slots i { flex: 1; height: 100%; background: #464e60; border-radius: 1px; }
.slots i.used { background: var(--tone); }

[data-pair] { transition: opacity 0.18s; }
.pair-link, .service-link {
  stroke-width: 1.1;
  stroke-linecap: round;
  stroke: var(--pair);
  opacity: 0.55;
}
.service-link { opacity: 0.14; stroke-width: 0.9; stroke: var(--path); }
.service-link.wait-llm { opacity: 0.34; stroke-width: 1.1; stroke: var(--user-tone); stroke-dasharray: 4 4; }
.service-link.rl-llm { opacity: 0.82; stroke-width: 1.5; stroke: var(--error-tone); stroke-dasharray: 3 3; }
.service-link.used-llm { opacity: 0.86; stroke-width: 1.75; stroke: var(--public-tone); }
.service-link.used-ret { opacity: 0.88; stroke-width: 1.7; stroke: var(--individual-tone); }
.service-link.used-browse { opacity: 0.88; stroke-width: 1.7; stroke: var(--browse-tone); }

dialog, #toast {
  background: var(--panel);
  color: #d6dce6;
  border: 1px solid #3b4350;
  box-shadow: 0 15px 60px #0007;
  border-radius: 6px;
  max-width: min(94vw, 560px);
  width: min(94vw, 500px);
  padding: 20px;
}
.cfg-section {
  border: 1px solid var(--line);
  border-radius: 5px;
  padding: 10px 12px 12px;
  margin-top: 10px;
  background: color-mix(in srgb, var(--rail) 65%, transparent);
}
.cfg-sec-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 8px;
  font-size: 12px;
}
.cfg-sec-head b { color: var(--text); font-weight: 600; }
.cfg-sec-head .cfg-test-res { font-size: 11px; color: var(--muted); margin-right: 6px; }
.cfg-sec-head button { margin-top: 0; height: 24px; font-size: 11px; padding: 0 8px; }
dialog::backdrop { background: #080b1177; }
dialog h3 { margin: 0 0 10px; font-size: 15px; }
dialog p { margin: 0 0 10px; color: var(--muted); font-size: 12.5px; line-height: 1.6; }
dialog button { margin-top: 14px; }
.dialog-actions {
  display: flex;
  justify-content: flex-end;
  gap: 8px;
  margin-top: 16px;
}
.dialog-actions button { margin-top: 0; }
.form-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 10px 12px;
  margin-top: 8px;
}
.form-grid .full { grid-column: 1 / -1; }
.field {
  display: flex;
  flex-direction: column;
  gap: 4px;
  font-size: 12px;
  color: var(--muted);
}
.field input, .field select {
  width: 100%;
  background: #222831;
  border: 1px solid #343b47;
  color: var(--text);
  height: 31px;
  padding: 0 8px;
  font-size: 12.5px;
  text-align: left;
}
.field-check {
  display: flex;
  align-items: center;
  gap: 7px;
  font-size: 12px;
  color: var(--text);
  cursor: pointer;
}
.field-check input { width: auto; height: auto; margin: 0; }
.btn-danger {
  background: #ff898914;
  border: 1px solid #ff898944;
  color: var(--error-tone);
}
.btn-danger:hover:not(:disabled) {
  background: #ff89892a;
  color: #ffb4b4;
}
.btn-danger-solid {
  background: #c93b4b;
  color: #fff;
}
.btn-danger-solid:hover:not(:disabled) {
  background: #de4859;
  color: #fff;
}
[data-theme="light"] .btn-danger {
  background: #fdeced;
  border-color: #f3c4c9;
  color: #b72e44;
}
[data-theme="light"] .btn-danger:hover:not(:disabled) {
  background: #fbd7db;
  color: #931c30;
}
[data-theme="light"] .field input,
[data-theme="light"] .field select {
  background: #fff;
  border-color: #d8e0ed;
  color: #233348;
}
#toast {
  position: fixed;
  bottom: 24px;
  left: 50%;
  transform: translateX(-50%);
  display: none;
  z-index: 10;
  padding: 8px 14px;
  font-size: 12px;
  width: auto;
}

/* Light Theme (Restrained Nordic Slate default + 3 palettes) */
:root[data-theme="light"] body {
  color-scheme: light;
  --text: #1f2937;
  --muted: #64748b;
  --line: #e2e8f0;
  --graph: #f8fafc;
  --panel: #ffffff;
  --rail: #f1f5f9;
  --blue: #2563eb;
  --user-tone: #64748b;
  --personal-tone: #475569;
  --public-tone: #2563eb;
  --individual-tone: #1f7a6e;
  --browse-tone: #9a6844;
  --error-tone: #b83b47;
  --pair: #94a3b8;
  --path: #64748b;
}
:root[data-theme="light"][data-palette="morandi"] body {
  --graph: #f6f5f2;
  --panel: #fcfbf9;
  --rail: #eeece7;
  --line: #e0ddd6;
  --blue: #4a6b8a;
  --user-tone: #7a7f84;
  --personal-tone: #626975;
  --public-tone: #4a6b8a;
  --individual-tone: #4e7a6c;
  --browse-tone: #8f6e58;
  --error-tone: #a35259;
}
:root[data-theme="light"][data-palette="obsidian"] body {
  --graph: #f8f7f4;
  --panel: #ffffff;
  --rail: #f0eee9;
  --line: #e2dfd8;
  --blue: #b46d22;
  --user-tone: #6e727a;
  --personal-tone: #52565e;
  --public-tone: #b46d22;
  --individual-tone: #2e7575;
  --browse-tone: #8c5c3e;
  --error-tone: #b03a3a;
}
:root[data-theme="light"][data-palette="ink"] body {
  --graph: #f4f6f7;
  --panel: #fbfcfd;
  --rail: #eaefef;
  --line: #d9e1e4;
  --blue: #2f6690;
  --user-tone: #667682;
  --personal-tone: #4c5f70;
  --public-tone: #2f6690;
  --individual-tone: #2e7362;
  --browse-tone: #8c5f41;
  --error-tone: #a84444;
}
[data-theme="light"] :is(h1, #link, .stat, .stat small, .line, .tools, time, .entry small, .task, .msg, p, .legend, h2 small, nav button, .meter, .meta small, .canvas-badge) {
  color: #54647a;
}
[data-theme="light"] :is(header b, h2, .stat strong, .entry, .entry em, dialog, #toast, .task-q, .msg b) {
  color: #233348;
}
[data-theme="light"] nav button.selected { color: #224e9c; border-bottom-color: #224e9c; }
[data-theme="light"] :is(.toolsbar, select, input, .tools button, #close, .btn-soft) {
  background: #eff3f8;
  color: #354962;
  border-color: #d8e0ed;
}
[data-theme="light"] :is(select, input) { background: white; }
[data-theme="light"] :is(aside, h1, dialog, #toast) { border-color: var(--line); }
[data-theme="light"] button:not(.node, .main):is(:hover, :focus-visible, .selected) {
  background: #e3ebf7;
  color: #204b91;
}
[data-theme="light"] button.main { background: var(--blue); color: white; }
[data-theme="light"] .caption { background: #f4f6faee; box-shadow: 0 0 0 1px #e6ebf299; }
[data-theme="light"] :is(.track, .slots i:not(.used)) { background: #d8dfeb; }
[data-theme="light"] #link:not(.off):before, [data-theme="light"] #status.running:before { background: #208568; }
[data-theme="light"] :is(#intro, #detail) { scrollbar-color: #bbc9db transparent; }

@media (max-width: 870px) {
  body { grid-template-columns: 0 minmax(0, 1fr); }
  aside { position: fixed; inset: 50px auto 0 0; width: min(320px, 92vw); z-index: 5; box-shadow: 8px 0 20px #0004; }
  h1 { display: none; }
}
</style>
</head>
<body>
  <header>
    <button id="panel" title="展开或收起侧栏" aria-label="展开或收起侧栏">
      <svg width="18" height="18" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.4">
        <rect x="1.5" y="2.5" width="17" height="15" rx="2" /><path d="M7 3V17" />
      </svg>
    </button>
    <b>ISP Lab</b>
    <h1>16 并发检索推理网络</h1>
    <span class="grow"></span>
    <button id="configBtn" class="btn-soft" title="配置混元 / DeepSeek API Key、Base URL 与默认参数">配置</button>
    <select id="paletteSelect" aria-label="选择色卡" title="切换配色色卡">
      <option value="slate">北欧石板</option>
      <option value="morandi">莫兰迪灰雾</option>
      <option value="obsidian">曜石琥珀</option>
      <option value="ink">松烟水墨</option>
    </select>
    <button id="theme" aria-label="切换主题"></button>
    <span id="status">检测中</span>
    <time id="timer">00:00:00</time>
    <select id="runSelect" aria-label="选择实验目录"></select>
    <button id="newRunBtn" class="btn-soft" title="新建并启动评测实验">+ 新建</button>
    <button id="deleteRunBtn" class="btn-danger" title="彻底删除当前选中的实验（如在运行会先停止）">删除</button>
    <button id="togglePoll" class="btn-soft">暂停刷新</button>
    <button id="refreshNow" class="main">刷新</button>
  </header>

  <aside>
    <nav>
      <button id="tab-home">概览</button>
      <button id="tab-tasks">轨迹</button>
      <button id="tab-feed">事件</button>
      <button id="tab-logs">日志</button>
      <span class="grow"></span>
      <button id="back" aria-label="收起面板">×</button>
    </nav>

    <div id="intro">
      <h2>评测概况 <small id="stageShort"></small></h2>
      <div id="stats"></div>

      <h2>核心服务 <small>状态 / 延迟</small></h2>
      <div id="services"></div>

      <h2>Ray Workers <small>活跃槽位 / CPU</small></h2>
      <div id="workersList"></div>
    </div>

    <div id="detail" hidden></div>

    <div class="foot">
      <span id="link">正在连接</span>
      <button id="help" title="使用说明" aria-label="使用说明"></button>
    </div>
  </aside>

  <main>
    <div id="canvas">
      <svg id="space"></svg>
      <div id="nodes"></div>
    </div>
    <div class="canvas-badge" id="canvasBadge">加载拓扑中…</div>
    <div class="toolsbar">
      <button id="fit" title="适应画布"></button>
      <button id="plus" title="放大"></button>
      <button id="minus" title="缩小"></button>
    </div>
    <div class="legend">
      <span class="user">任务分发 / RPM 排队</span>
      <span class="personal">Ray Worker (4 进程)</span>
      <span class="public">LLM 推理中 (全程高亮)</span>
      <span class="individual">MPS 检索 (search)</span>
      <span class="browse-tone">语料库读取 (browse)</span>
    </div>

    <div class="rate-dock" id="rateDock">
      <div class="rate-chart-pane">
        <div class="rate-head">
          <div class="rate-head-left" title="最近 30 分钟 429 限流累计分布（纵轴上限为 30m 峰值）">
            <b>429 限流</b>
            <span id="rateAxisHint">30m</span>
          </div>
          <div class="rate-kpis">
            <span id="kpi429" class="rate-kpi ok" title="最近 30 分钟 429 累计次数">429: 0</span>
            <span id="kpiActualRpm" class="rate-kpi info" title="近 1 分钟实测请求速率">1m: 0 RPM</span>
          </div>
        </div>
        <div class="rate-svg-wrap" id="rateSvgWrap">
          <svg id="rateSvg"></svg>
          <div class="rate-tooltip" id="rateTooltip"></div>
        </div>
      </div>

      <div class="rt-pane" id="rtPane" title="运行期热切换 LLM 模型与工具解析 Harness（下一轮立即生效）">
        <div class="rt-title">
          <b>LLM &amp; Harness</b>
          <span id="rtSyncState">热切换</span>
        </div>
        <label class="rt-row">
          <span>模型</span>
          <select id="rtModelSelect" aria-label="热切换 LLM 模型">
            <option value="hy4-flash">hy4-flash</option>
            <option value="deepseek-reasoner">deepseek-reasoner</option>
            <option value="deepseek-chat">deepseek-chat</option>
          </select>
        </label>
        <label class="rt-row">
          <span>Harness</span>
          <select id="rtHarnessSelect" aria-label="热切换工具解析 Harness">
            <option value="auto">auto (HY+DS)</option>
            <option value="hy">hy (混元 XML)</option>
            <option value="deepseek">deepseek (DSML)</option>
          </select>
        </label>
      </div>

      <div class="rpm-pane" id="rpmPane" title="悬停滚动鼠标滚轮或拖动旋钮，实时调节全局 RPM">
        <div class="rpm-wheel" id="rpmWheel" role="slider" aria-label="RPM 滚轮控制" tabindex="0">
          <svg viewBox="0 0 84 84">
            <path id="rpmArcBg" fill="none" stroke="var(--line)" stroke-width="6" stroke-linecap="round" />
            <path id="rpmArcFg" fill="none" stroke="var(--public-tone)" stroke-width="6" stroke-linecap="round" />
            <circle id="rpmThumb" r="4.5" fill="var(--public-tone)" stroke="var(--rail)" stroke-width="2" />
          </svg>
          <div class="rpm-wheel-val">
            <strong id="rpmValText">120</strong>
            <small>RPM 滚轮</small>
          </div>
        </div>
        <div class="rpm-controls">
          <div class="rpm-row">
            <b>全局限速</b>
            <div class="rpm-btns">
              <button id="rpmDec" type="button" title="降低 5 RPM">-5</button>
              <button id="rpmInc" type="button" title="提高 5 RPM">+5</button>
            </div>
          </div>
          <input id="rpmRange" type="range" min="10" max="240" step="5" value="120" aria-label="RPM 滑块" />
          <div class="rpm-meta">
            <span id="rpmPerWorker">30/Worker · 2.00s</span>
            <span id="rpmSyncState">实时生效</span>
          </div>
        </div>
      </div>
    </div>
  </main>

  <dialog>
    <div id="dialogbody"></div>
    <button id="close">关闭</button>
  </dialog>
  <div id="toast"></div>

<script>
const $ = (s) => document.getElementById(s);
const esc = (s) => String(s ?? "").replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;").replaceAll('"', "&quot;");
const pct = (v) => (v == null ? "—" : (v * 100).toFixed(2) + "%");

const icons = {
  expand: "M4 9V4H9M15 4H20V9M20 15V20H15M9 20H4V15",
  help: "M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M9 9a3 3 0 1 1 5 2l-2 2v1M12 17h.01",
  nodes: "M9 3h6v6H9zM2 16h6v5H2zM16 16h6v5h-6zM12 9v4M5 16v-3h14v3",
  pulse: "M2 12H7L10 4 14 20 17 12H22",
  search: "M11 19a8 8 0 1 1 0-16 8 8 0 0 1 0 16ZM21 21l-4.35-4.35",
  done: "M21 11a9 9 0 1 1-5-8M8 11l4 4 10-11",
  msg: "M21 15a3 3 0 0 1-3 3H9l-6 3V6a3 3 0 0 1 3-3h12a3 3 0 0 1 3 3z",
  plus: "M5 12h14M12 5v14",
  minus: "M5 12h14",
};
function icon(k, size = 16) {
  return `<svg width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="${icons[k]}"/></svg>`;
}

// Theme toggle (exact IoA Lab pattern)
function setTheme(light) {
  document.documentElement.dataset.theme = light ? "light" : "dark";
  const btn = $("theme");
  btn.title = light ? "切换到深色" : "切换到浅色";
  btn.setAttribute("aria-label", btn.title);
  btn.innerHTML =
    '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linecap="round" stroke-width="1.7">' +
    (light
      ? '<path d="M21 14A9.5 9.5 0 0 1 10 3a9.5 9.5 0 1 0 11 11Z"/>'
      : '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M2 12h2M20 12h2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5"/>') +
    "</svg>";
}
let savedTheme;
try { savedTheme = localStorage.getItem("isp-theme"); } catch {}
setTheme(savedTheme === "light");
$("theme").onclick = () => {
  setTheme(document.documentElement.dataset.theme !== "light");
  try { localStorage.setItem("isp-theme", document.documentElement.dataset.theme); } catch {}
};

// Palette selector
function setPalette(name) {
  const valid = ["slate", "morandi", "obsidian", "ink"].includes(name) ? name : "slate";
  document.documentElement.dataset.palette = valid;
  const ps = $("paletteSelect");
  if (ps) ps.value = valid;
}
let savedPalette;
try { savedPalette = localStorage.getItem("isp-palette"); } catch {}
setPalette(savedPalette || "slate");
$("paletteSelect").onchange = (e) => {
  setPalette(e.target.value);
  try { localStorage.setItem("isp-palette", e.target.value); } catch {}
};

const $dialog = document.querySelector("dialog");
let toastTimer = null;
function showToast(msg, isError = false) {
  const el = $("toast");
  el.textContent = msg;
  el.style.borderColor = isError ? "var(--error-tone)" : "";
  el.style.display = "block";
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.style.display = "none"; }, 3400);
}

$("help").innerHTML = icon("help", 18);
$("close").onclick = () => $dialog.close();
$("help").onclick = () => {
  $("close").hidden = false;
  $("dialogbody").innerHTML =
    "<h3>ISP Lab · 16 并发监控网络</h3>" +
    "<p>画布展示完整的数据流拓扑：左侧 <b>Dispatcher</b> 按流式队列发放任务 → 中间 <b>4 个 Ray Worker 进程</b>各自调度 <b>4 个并发槽位（共 16 槽位）</b> → 右侧分别与 <b>LLM 推理服务</b>、<b>本地 MPS 检索服务</b> 和 <b>语料库读取</b> 交互。</p>" +
    "<p>顶栏支持 <b>+ 新建</b> 直接创建并拉起新实验，或点 <b>删除</b> 彻底清除当前实验目录（若正在运行会自动停止相关进程）。</p>";
  $dialog.showModal();
};

async function openConfigDialog() {
  $("close").hidden = true;
  $("dialogbody").innerHTML = "<h3>配置中心</h3><p>正在读取当前配置…</p>";
  $dialog.showModal();
  try {
    const res = await fetch("/api/config");
    const cfg = await res.json();
    if (!res.ok) throw new Error(cfg.detail || `HTTP ${res.status}`);
    const hy = cfg.hy || {};
    const ds = cfg.deepseek || {};
    const def = cfg.defaults || {};
    const hyKeyPh = hy.has_api_key ? `已配置 (${hy.api_key_masked})，留空保持不变` : "输入 Hunyuan API Key";
    const dsKeyPh = ds.has_api_key
      ? `已配置 (${ds.api_key_masked})，留空保持不变`
      : (ds.uses_fallback_key ? "未单独配置（将回退默认 Key），可填独立 Key" : "输入 DeepSeek API Key");

    $("dialogbody").innerHTML = `
      <h3>模型与服务配置</h3>
      <p>所有配置安全写入本地 <code>.env</code>（权限 0600，绝不回传明文 Key）；运行中的 Ray Worker 会自动热加载新凭证与模型。</p>
      <form id="cfgForm">
        <div class="cfg-section">
          <div class="cfg-sec-head">
            <b>Hunyuan（混元 · hy）</b>
            <span><span id="testResHy" class="cfg-test-res"></span><button type="button" id="testHyBtn" class="btn-soft">测试连通</button></span>
          </div>
          <div class="form-grid">
            <label class="field full">
              Base URL
              <input name="hy_base_url" value="${esc(hy.base_url || "")}" placeholder="http://127.0.0.1:8000/v1" />
            </label>
            <label class="field">
              默认模型名
              <input name="hy_model" value="${esc(hy.model || "hy4-flash")}" placeholder="hy4-flash" />
            </label>
            <label class="field">
              API Key
              <input name="hy_api_key" type="password" autocomplete="off" placeholder="${esc(hyKeyPh)}" />
            </label>
          </div>
        </div>

        <div class="cfg-section">
          <div class="cfg-sec-head">
            <b>DeepSeek（ds）</b>
            <span><span id="testResDs" class="cfg-test-res"></span><button type="button" id="testDsBtn" class="btn-soft">测试连通</button></span>
          </div>
          <div class="form-grid">
            <label class="field full">
              Base URL
              <input name="ds_base_url" value="${esc(ds.base_url || "https://api.deepseek.com/v1")}" placeholder="https://api.deepseek.com/v1" />
            </label>
            <label class="field">
              默认模型名
              <input name="ds_model" value="${esc(ds.model || "deepseek-reasoner")}" placeholder="deepseek-reasoner" />
            </label>
            <label class="field">
              API Key
              <input name="ds_api_key" type="password" autocomplete="off" placeholder="${esc(dsKeyPh)}" />
            </label>
          </div>
        </div>

        <div class="cfg-section">
          <div class="cfg-sec-head"><b>全局默认评测参数</b></div>
          <div class="form-grid">
            <label class="field">
              Max Tokens
              <input name="def_max_tokens" type="number" min="256" max="65536" step="1024" value="${esc(def.max_tokens ?? 16384)}" />
            </label>
            <label class="field">
              全局 RPM
              <input name="def_rpm" type="number" min="0" max="10000" value="${esc(def.rpm ?? 120)}" />
            </label>
            <label class="field full">
              默认 Harness
              <select name="def_harness">
                <option value="auto" ${(def.harness || "auto") === "auto" ? "selected" : ""}>auto (HY + DeepSeek)</option>
                <option value="hy" ${def.harness === "hy" ? "selected" : ""}>hy (混元 XML + JSON)</option>
                <option value="deepseek" ${def.harness === "deepseek" ? "selected" : ""}>deepseek (DSML + JSON)</option>
              </select>
            </label>
          </div>
        </div>

        <div class="dialog-actions">
          <button type="button" id="cancelCfg" class="btn-soft">关闭</button>
          <button type="submit" id="saveCfgBtn" class="main">保存配置</button>
        </div>
      </form>`;

    $("cancelCfg").onclick = () => $dialog.close();

    async function runProbe(provider, outEl, btnEl) {
      const fd = new FormData($("cfgForm"));
      const prefix = provider === "deepseek" ? "ds" : "hy";
      btnEl.disabled = true;
      outEl.style.color = "var(--muted)";
      outEl.textContent = "测试中…";
      try {
        const r = await fetch("/api/config/test", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            provider,
            base_url: String(fd.get(`${prefix}_base_url`) || "").trim(),
            model: String(fd.get(`${prefix}_model`) || "").trim(),
            api_key: String(fd.get(`${prefix}_api_key`) || "").trim(),
          }),
        });
        const d = await r.json();
        if (d.ok) {
          outEl.style.color = "var(--individual-tone)";
          outEl.textContent = `连通成功 · ${d.latency_ms}ms`;
        } else {
          outEl.style.color = "var(--error-tone)";
          outEl.textContent = `失败: ${(d.error || d.status || "error").slice(0, 48)}`;
        }
      } catch (err) {
        outEl.style.color = "var(--error-tone)";
        outEl.textContent = `异常: ${err.message}`;
      } finally {
        btnEl.disabled = false;
      }
    }

    $("testHyBtn").onclick = () => runProbe("hy", $("testResHy"), $("testHyBtn"));
    $("testDsBtn").onclick = () => runProbe("deepseek", $("testResDs"), $("testDsBtn"));

    $("cfgForm").onsubmit = async (e) => {
      e.preventDefault();
      const btn = $("saveCfgBtn");
      const fd = new FormData(e.target);
      const payload = {
        hy: {
          base_url: String(fd.get("hy_base_url") || "").trim(),
          model: String(fd.get("hy_model") || "").trim(),
          api_key: String(fd.get("hy_api_key") || "").trim() || null,
        },
        deepseek: {
          base_url: String(fd.get("ds_base_url") || "").trim(),
          model: String(fd.get("ds_model") || "").trim(),
          api_key: String(fd.get("ds_api_key") || "").trim() || null,
        },
        max_tokens: Number(fd.get("def_max_tokens") || 16384),
        rpm: Number(fd.get("def_rpm") || 120),
        harness: String(fd.get("def_harness") || "auto"),
      };
      btn.disabled = true;
      btn.textContent = "保存中…";
      try {
        const r = await fetch("/api/config", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        const d = await r.json();
        if (!r.ok) throw new Error(d.detail || `HTTP ${r.status}`);
        $dialog.close();
        showToast("配置已保存至 .env（运行中 Worker 自动热加载）");
        await poll();
      } catch (err) {
        showToast(`保存失败：${err.message}`, true);
        btn.disabled = false;
        btn.textContent = "保存配置";
      }
    };
  } catch (err) {
    $("close").hidden = false;
    $("dialogbody").innerHTML = `<h3>配置加载失败</h3><p>${esc(err.message)}</p>`;
  }
}

$("configBtn").onclick = openConfigDialog;

function openNewRunDialog() {
  const stamp = new Date().toISOString().slice(5, 16).replace(/[-:T]/g, "");
  $("close").hidden = true;
  $("dialogbody").innerHTML = `
    <h3>新建并启动评测实验</h3>
    <p>将在 <code>runs/&lt;名称&gt;</code> 下创建独立目录并后台启动 <code>isp.eval</code>，自动分配空闲检索端口。</p>
    <form id="newRunForm">
      <div class="form-grid">
        <label class="field full">
          实验名称
          <input name="name" required pattern="[A-Za-z0-9][A-Za-z0-9._-]{0,79}" value="exp_${stamp}" placeholder="例如 bc_base_16k" />
        </label>
        <label class="field">
          检索模型
          <select name="model_preset">
            <option value="base" selected>Base (Qwen3-0.6B)</option>
            <option value="lrat">LRAT (Frozen Index)</option>
          </select>
        </label>
        <label class="field">
          LLM 模型
          <input name="llm_model" list="llmModelList" value="${esc(state?.llm_model || "hy4-flash")}" required />
          <datalist id="llmModelList">
            <option value="hy4-flash"></option>
            <option value="deepseek-reasoner"></option>
            <option value="deepseek-chat"></option>
          </datalist>
        </label>
        <label class="field">
          Harness（工具解析）
          <select name="harness">
            <option value="auto" selected>auto (HY + DeepSeek)</option>
            <option value="hy">hy (混元 XML + JSON)</option>
            <option value="deepseek">deepseek (DSML + JSON)</option>
          </select>
        </label>
        <label class="field">
          题量（0 = 全量 830）
          <input name="limit" type="number" min="0" value="0" />
        </label>
        <label class="field">
          Max Tokens
          <input name="max_tokens" type="number" min="256" max="65536" step="1024" value="16384" />
        </label>
        <label class="field">
          全局 RPM 上限
          <input name="rpm" type="number" min="0" max="10000" value="120" />
        </label>
        <label class="field">
          最大轮数 (max_turns)
          <input name="max_turns" type="number" min="1" max="200" value="50" />
        </label>
        <label class="field">
          Ray Workers
          <input name="workers" type="number" min="1" max="16" value="4" />
        </label>
        <label class="field">
          每 Worker 并发槽位
          <input name="max_concurrency" type="number" min="1" max="32" value="4" />
        </label>
        <label class="field-check full">
          <input name="resume" type="checkbox" />
          若目录已存在则断点续跑（--resume）
        </label>
      </div>
      <div class="dialog-actions">
        <button type="button" id="cancelNewRun" class="btn-soft">取消</button>
        <button type="submit" id="submitNewRun" class="main">创建并启动</button>
      </div>
    </form>`;
  $("cancelNewRun").onclick = () => $dialog.close();
  $("newRunForm").onsubmit = async (e) => {
    e.preventDefault();
    const btn = $("submitNewRun");
    const fd = new FormData(e.target);
    const payload = {
      name: String(fd.get("name") || "").trim(),
      model_preset: String(fd.get("model_preset") || "base"),
      llm_model: String(fd.get("llm_model") || "hy4-flash").trim(),
      harness: String(fd.get("harness") || "auto"),
      limit: Number(fd.get("limit") || 0),
      max_tokens: Number(fd.get("max_tokens") || 16384),
      rpm: Number(fd.get("rpm") || 120),
      max_turns: Number(fd.get("max_turns") || 50),
      workers: Number(fd.get("workers") || 4),
      max_concurrency: Number(fd.get("max_concurrency") || 4),
      resume: Boolean(fd.get("resume")),
      launch: true,
    };
    btn.disabled = true;
    btn.textContent = "启动中…";
    try {
      const res = await fetch("/api/runs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
      selectedRun = data.created;
      selectedRecord = null;
      $dialog.close();
      showToast(`已创建并启动实验 ${data.created} (PID ${data.pid ?? "-"})`);
      await poll();
    } catch (err) {
      showToast(`创建失败：${err.message}`, true);
      btn.disabled = false;
      btn.textContent = "创建并启动";
    }
  };
  $dialog.showModal();
}

function openDeleteRunDialog() {
  if (!selectedRun) return;
  const target = selectedRun;
  $("close").hidden = true;
  $("dialogbody").innerHTML = `
    <h3>彻底删除实验</h3>
    <p>确认删除 <b><code>runs/${esc(target)}</code></b>？</p>
    <p>该操作会<b>永久删除该实验目录下的所有文件</b>（轨迹、summary、报告、实时埋点与日志），不可恢复；若该实验当前正在运行，会先自动终止其评测进程。</p>
    <div class="dialog-actions">
      <button type="button" id="cancelDelRun" class="btn-soft">取消</button>
      <button type="button" id="confirmDelRun" class="btn-danger-solid">确认彻底删除</button>
    </div>`;
  $("cancelDelRun").onclick = () => $dialog.close();
  $("confirmDelRun").onclick = async () => {
    const btn = $("confirmDelRun");
    btn.disabled = true;
    btn.textContent = "删除中…";
    try {
      const encoded = target.split("/").map(encodeURIComponent).join("/");
      const res = await fetch(`/api/runs/${encoded}`, { method: "DELETE" });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
      selectedRun = (data.runs && data.runs[0]) ? data.runs[0] : "";
      selectedRecord = null;
      $dialog.close();
      const stoppedNote = (data.stopped_pids && data.stopped_pids.length)
        ? `（已停止 ${data.stopped_pids.length} 个进程）`
        : "";
      showToast(`已彻底删除实验 ${target}${stoppedNote}`);
      await poll();
    } catch (err) {
      showToast(`删除失败：${err.message}`, true);
      btn.disabled = false;
      btn.textContent = "确认彻底删除";
    }
  };
  $dialog.showModal();
}

const $aside = document.querySelector("aside");
function setPanel(show) {
  $aside.hidden = !show;
  document.body.classList.toggle("closed", !show);
}
$("panel").onclick = () => setPanel($aside.hidden);
$("back").onclick = () => setPanel(false);
setPanel(innerWidth > 870);

// App state
let state = null;
let selectedRun = "";
let tab = "home";
let focusNode = "";
let selectedQid = "";
let selectedRecord = null;
let searchFilter = "";
let paused = false;
let coords = {};
let zoom = 1;
let pan = [0, 0];
let drag = null;
let builtTopology = false;

function effectiveSlot(s) {
  return s;
}

const canvas = $("canvas");

function slotTone(phase) {
  if (phase === "llm_infer") return "public";
  if (phase === "rpm_wait") return "user";
  if (phase === "rate_limit" || phase === "error") return "err-tone";
  if (phase === "retrieve" || phase === "done_ok") return "individual";
  if (phase === "browse") return "browse-tone";
  if (phase === "done") return "personal";
  return "idle-tone";
}
function phaseLabel(phase) {
  return ({
    llm_infer: "LLM 推理中",
    rpm_wait: "RPM 排队中",
    rate_limit: "429 冷却中",
    retrieve: "MPS 检索中",
    browse: "语料库读取中",
    done_ok: "EM 命中",
    done: "已完成",
    error: "异常",
    idle: "空闲",
  })[phase] || "空闲";
}

function topologyNodes() {
  const nodes = [
    { id: "dispatcher", label: "任务分发", kind: "dispatcher", tone: "user" },
    { id: "llm", label: state?.llm_model || "hy4-flash", kind: "llm", tone: "public" },
    { id: "retriever", label: "MPS 检索", kind: "retriever", tone: "individual" },
    { id: "corpus", label: "语料库读取", kind: "corpus", tone: "browse-tone" },
  ];
  for (let wi = 0; wi < 4; wi++) {
    nodes.push({ id: `worker-${wi}`, label: `Worker ${wi}`, kind: "worker", tone: "personal", wi });
    for (let si = 0; si < 4; si++) {
      nodes.push({ id: `slot-${wi}-${si}`, label: `W${wi}-S${si}`, kind: "slot", tone: "idle-tone", wi, si });
    }
  }
  return nodes;
}

function buildTopology() {
  const nodes = topologyNodes();
  $("nodes").innerHTML = nodes.map((n) =>
    `<button class="node ${n.tone}${n.kind === "slot" ? " slot-node" : ""}" id="n-${n.id}" data-node="${n.id}"><span class="caption">${esc(n.label)}<span class="meta"></span></span></button>`
  ).join("");
  builtTopology = true;
  drawTopology();
}

function drawTopology() {
  if (!builtTopology) return;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  const cx = w / 2 + pan[0], cy = h / 2 - 6 + pan[1];
  const rx = Math.min(w * 0.46, 560) * zoom;
  const ry = Math.min(h * 0.45, 410) * zoom;
  const scale = Math.max(0.76, Math.min(1.24, Math.min(w / 920, h / 660))) * Math.sqrt(zoom);

  function put(id, u, v, d, opts = {}) {
    const el = $("n-" + id);
    if (!el) return;
    const x = cx + rx * u, y = cy + ry * v;
    coords[id] = { x, y };
    el.toggleAttribute("data-above", !!opts.above);
    el.toggleAttribute("data-side", !!opts.side);
    el.toggleAttribute("data-west", !!opts.west);
    el.style.cssText = `left:${x}px;top:${y}px;--d:${d * scale}px`;
  }

  // Column 1 (Left): Dispatcher
  put("dispatcher", -0.84, 0.0, 24);

  // Column 2 (Center-Left): 4 Ray Workers + Column 3 (Center): 16 Slots in 4 clean vertical squads (zero overlap!)
  const workerY = [-0.71, -0.24, 0.24, 0.71];
  const squadStep = 0.098;
  for (let wi = 0; wi < 4; wi++) {
    put(`worker-${wi}`, -0.48, workerY[wi], 19, { above: wi === 0 });
    for (let si = 0; si < 4; si++) {
      const sv = workerY[wi] + (si - 1.5) * squadStep;
      put(`slot-${wi}-${si}`, -0.10, sv, 10.5, { side: true });
    }
  }

  // Column 4 (Right): 3 Core Services (LLM top, MPS Retriever mid, Corpus Read bottom)
  put("llm", 0.78, -0.56, 24);
  put("retriever", 0.78, 0.0, 24);
  put("corpus", 0.78, 0.56, 23);

  $("space").innerHTML = '<g id="edges" fill="none"></g>';
  drawLinks();
}

function routeCurve(a, b) {
  const p = coords[a], q = coords[b];
  if (!p || !q) return "";
  const mx = (p.x + q.x) / 2;
  return `M${p.x} ${p.y} C${mx} ${p.y}, ${mx} ${q.y}, ${q.x} ${q.y}`;
}

function drawLinks() {
  const edges = [];
  const slotById = Object.fromEntries((state?.slots || []).map(s => [s.id, effectiveSlot(s)]));

  for (let wi = 0; wi < 4; wi++) {
    const wid = `worker-${wi}`;
    edges.push(`<path data-pair="dispatcher ${wid}" d="${routeCurve("dispatcher", wid)}" class="pair-link"/>`);
    for (let si = 0; si < 4; si++) {
      const sid = `slot-${wi}-${si}`;
      const st = slotById[sid] || {};
      edges.push(`<path data-pair="${wid} ${sid}" d="${routeCurve(wid, sid)}" class="pair-link"/>`);
      const llmUsed = st.phase === "llm_infer";
      const llmWait = st.phase === "rpm_wait";
      const llmRl = st.phase === "rate_limit";
      const retUsed = st.phase === "retrieve";
      const browseUsed = st.phase === "browse";
      const llmCls = llmUsed ? " used-llm" : (llmRl ? " rl-llm" : (llmWait ? " wait-llm" : ""));
      edges.push(`<path data-pair="${sid} llm" d="${routeCurve(sid, "llm")}" class="service-link${llmCls}"/>`);
      edges.push(`<path data-pair="${sid} retriever" d="${routeCurve(sid, "retriever")}" class="service-link${retUsed ? " used-ret" : ""}"/>`);
      edges.push(`<path data-pair="${sid} corpus" d="${routeCurve(sid, "corpus")}" class="service-link${browseUsed ? " used-browse" : ""}"/>`);
    }
  }
  $("edges").innerHTML = edges.join("");
}

function illuminate(id) {
  for (const line of $("space").querySelectorAll("[data-pair]")) {
    line.style.opacity = id
      ? line.dataset.pair.split(" ").includes(id)
        ? ".92"
        : line.classList.contains("pair-link") ? ".22" : ".08"
      : "";
  }
}

$("nodes").onpointerover = (e) => illuminate(e.target.closest("button")?.dataset.node);
$("nodes").onpointerout = (e) => { if (!e.relatedTarget?.closest?.("button")) illuminate(null); };
$("nodes").onclick = (e) => {
  const id = e.target.closest("button")?.dataset.node;
  if (!id) return;
  focusNode = id;
  openTab("feed");
};

new ResizeObserver(drawTopology).observe(canvas);
canvas.onpointerdown = (e) => {
  if (e.target.closest("button")) return;
  canvas.setPointerCapture(e.pointerId);
  drag = [e.clientX - pan[0], e.clientY - pan[1]];
};
canvas.onpointermove = (e) => {
  if (!drag) return;
  pan = [e.clientX - drag[0], e.clientY - drag[1]];
  drawTopology();
};
canvas.onlostpointercapture = () => (drag = null);
canvas.addEventListener("wheel", (e) => {
  e.preventDefault();
  zoom = Math.min(2.1, Math.max(0.7, zoom * Math.exp(-e.deltaY * 0.001)));
  drawTopology();
}, { passive: false });

for (const [id, k] of [["plus", 1.14], ["minus", 1 / 1.14], ["fit", 0]]) {
  $(id).innerHTML = icon(k ? id : "expand", 15);
  $(id).onclick = () => {
    if (!k) { zoom = 1; pan = [0, 0]; }
    else zoom = Math.max(0.7, Math.min(2.1, zoom * k));
    drawTopology();
  };
}

function openTab(t) {
  tab = t;
  setPanel(true);
  $("intro").hidden = t !== "home";
  $("detail").hidden = t === "home";
  for (const name of ["home", "tasks", "feed", "logs"]) {
    $("tab-" + name).classList.toggle("selected", name === t);
  }
  if (state) renderSidebar();
}
for (const name of ["home", "tasks", "feed", "logs"]) {
  $("tab-" + name).onclick = () => {
    if (name === "tasks") selectedRecord = null;
    openTab(name);
  };
}
document.addEventListener("keydown", (e) => { if (e.key === "Escape") setPanel(false); });

function formatTimer(sec) {
  const s = Math.max(0, Math.floor(sec || 0));
  return [Math.floor(s / 3600), Math.floor(s / 60) % 60, s % 60].map(x => String(x).padStart(2, "0")).join(":");
}

function renderNodes() {
  const d = state.dispatch || {};
  const m = state.metrics || {};
  const total = d.total_queries || 830;
  const done = m.n || d.completed_queries || 0;
  const running = state.status === "running";

  // Dispatcher node
  const elDisp = $("n-dispatcher");
  if (elDisp) {
    elDisp.className = `node user${running ? " busy" : ""}${focusNode === "dispatcher" ? " chosen" : ""}`;
    elDisp.querySelector(".meta").innerHTML =
      `<span class="meter"><span class="track"><i style="width:${Math.min(100, (100 * done) / Math.max(1, total))}%"></i></span>${done}/${total}</span>` +
      `<small>Batch ${d.batch || (d.batches_done ?? 0)}/${d.n_batches || "?"}</small>`;
  }

  const effSlots = (state.slots || []).map(effectiveSlot);

  // LLM Engine node
  const elLLM = $("n-llm");
  const inferCount = effSlots.filter(s => s.phase === "llm_infer").length;
  if (elLLM) {
    elLLM.className = `node public${inferCount ? " busy" : ""}${focusNode === "llm" ? " chosen" : ""}`;
    elLLM.querySelector(".caption").firstChild.textContent = state.llm_model || "hy4-flash";
    elLLM.querySelector(".meta").innerHTML =
      `<span class="slots">${Array.from({ length: 16 }, (_, i) => `<i class="${i < inferCount ? "used" : ""}"></i>`).join("")}</span>` +
      `<small>并发推理 ${inferCount}/16</small>`;
  }

  // MPS Retriever node (search only)
  const elRet = $("n-retriever");
  const rh = state.os?.retriever_health;
  const rs = state.os?.retriever_stats;
  const retActive = effSlots.filter(s => s.phase === "retrieve").length;
  if (elRet) {
    elRet.className = `node individual${retActive ? " busy" : ""}${focusNode === "retriever" ? " chosen" : ""}`;
    elRet.querySelector(".meta").innerHTML = rh
      ? `<small>:${state.os.active_port} · ${rs ? `${rs.retrieve_p50_ms ?? "—"}ms · QPS ${rs.retrieve_qps}` : `${(rh.docs / 1000).toFixed(0)}K docs`}</small>`
      : `<small>离线</small>`;
  }

  // Corpus Read node (browse only, no MPS)
  const elCorpus = $("n-corpus");
  const browseActive = effSlots.filter(s => s.phase === "browse").length;
  if (elCorpus) {
    elCorpus.className = `node browse-tone${browseActive ? " busy" : ""}${focusNode === "corpus" ? " chosen" : ""}`;
    elCorpus.querySelector(".meta").innerHTML = rh
      ? `<small>Parquet · ${rs ? `${rs.document_p50_ms ?? "—"}ms · ${rs.n_document}次` : `${m.total_browse || 0}次`}</small>`
      : `<small>离线</small>`;
  }

  // 4 Ray Workers
  for (const w of state.workers || []) {
    const el = $("n-" + w.id);
    if (!el) continue;
    el.className = `node personal${w.active_slots ? " busy" : ""}${focusNode === w.id ? " chosen" : ""}`;
    el.querySelector(".meta").innerHTML =
      `<span class="slots">${Array.from({ length: w.capacity }, (_, i) => `<i class="${i < w.active_slots ? "used" : ""}"></i>`).join("")}</span>` +
      `<small>${w.pid ? `PID ${w.pid} · ${w.cpu_pct}%` : `${w.active_slots}/${w.capacity}`}</small>`;
  }

  // 16 Concurrent Slots
  const nowSec = state.now || (Date.now() / 1000);
  for (const s of effSlots) {
    const el = $("n-" + s.id);
    if (!el) continue;
    const tone = slotTone(s.phase);
    const busy = s.phase === "llm_infer" || s.phase === "rpm_wait" || s.phase === "rate_limit" || s.phase === "retrieve" || s.phase === "browse";
    el.className = `node slot-node ${tone}${busy ? " busy" : ""}${s.phase === "error" || s.phase === "rate_limit" ? " failed" : ""}${focusNode === s.id ? " chosen" : ""}`;
    const shortBadge =
      s.phase === "llm_infer" ? "推理"
      : s.phase === "rpm_wait" ? "排队"
      : s.phase === "rate_limit" ? "429"
      : s.phase === "retrieve" ? "调工具·搜"
      : s.phase === "browse" ? "调工具·看"
      : s.phase === "done_ok" ? "EM"
      : s.phase === "error" ? "异常"
      : s.phase === "done" ? "完成"
      : "空闲";
    const dur = s.phase_since && busy ? ` ${(Math.max(0, nowSec - s.phase_since)).toFixed(1)}s` : "";
    const qTag = s.query_id ? `#${s.query_id}` : "";
    let detail = "";
    if (s.phase === "retrieve" || s.phase === "browse") {
      detail = s.tool_arg ? s.tool_arg.slice(0, 22) : (s.active_tool || "MPS");
    } else if (s.phase === "llm_infer" || s.phase === "rpm_wait" || s.phase === "rate_limit") {
      detail = s.turn != null && s.turn !== "—" ? `T${s.turn}${dur}` : `${shortBadge}${dur}`;
    } else {
      detail = s.tool_arg ? s.tool_arg.slice(0, 18) : (s.turn != null && s.turn !== "—" ? `T${s.turn}` : "");
    }
    el.querySelector(".caption").innerHTML =
      `<span class="state-tag">${shortBadge}</span>` +
      `<span>${esc(s.label)}${qTag ? ` · ${esc(qTag)}` : ""}</span>` +
      (detail ? `<span class="meta"><small>${esc(detail)}</small></span>` : "");
  }

  drawLinks();
  if (focusNode) illuminate(focusNode);
}

function renderOverviewTab() {
  const d = state.dispatch || {};
  const m = state.metrics || {};
  const r = m.retrieval || {};
  const total = d.total_queries || 830;
  const done = m.n || d.completed_queries || 0;
  const activeSlots = (state.slots || []).filter(s => ["llm_infer", "rpm_wait", "rate_limit", "retrieve", "browse"].includes(s.phase)).length;

  $("stageShort").textContent = state.telemetry_mode === "live_slots" ? "实时槽位流" : "进程级监控";
  $("stats").innerHTML = [
    ["done", "已完成题目", done, total],
    ["pulse", "活跃并发槽位", activeSlots, 16],
    ["nodes", "EM / 含标准答案", pct(m.em), pct(m.contains_gold)],
    ["search", "证据召回 (宏 / 浏览)", pct(r.evidence_recall_macro), pct(r.evidence_recall_browsed)],
    ["msg", "平均轮数 / 搜 / 看", m.avg_turns ?? "—", `${m.avg_search ?? "—"} / ${m.avg_browse ?? "—"}`],
  ].map(([k, l, v, t]) =>
    `<div class="stat">${icon(k, 15)}${l}<strong>${v}${t != null ? `<small> · ${t}</small>` : ""}</strong></div>`
  ).join("");

  const rh = state.os?.retriever_health;
  const rs = state.os?.retriever_stats;
  const inferCount = (state.slots || []).filter(s => s.phase === "llm_infer").length;
  $("services").innerHTML = [
    `<button class="entry user" data-focus="dispatcher"><i class="key"></i>任务分发 · Batch ${d.batch || (d.batches_done ?? 0)}/${d.n_batches || "?"}<span class="track"><i style="width:${Math.min(100, (100 * done) / Math.max(1, total))}%"></i></span><em>${done}/${total}</em></button>`,
    `<button class="entry public" data-focus="llm"><i class="key"></i>LLM · ${esc(state.llm_model)}<span class="grow"></span><small>并发推理</small><em>${inferCount} / 16</em></button>`,
    `<button class="entry individual" data-focus="retriever"><i class="key"></i>MPS 检索 ${rh ? `:${state.os.active_port}` : "(离线)"}<span class="grow"></span><small>${rs ? `${rs.retrieve_p50_ms ?? "—"}ms` : (rh ? "100K docs" : "未启动")}</small><em>${rs ? `${rs.n_retrieve}次` : `${m.total_search || 0}次`}</em></button>`,
    `<button class="entry browse-tone" data-focus="corpus"><i class="key"></i>语料库读取 (Parquet)<span class="grow"></span><small>${rs ? `${rs.document_p50_ms ?? "—"}ms` : "无MPS"}</small><em>${rs ? `${rs.n_document}次` : `${m.total_browse || 0}次`}</em></button>`,
  ].join("");

  $("workersList").innerHTML = (state.workers || []).map(w =>
    `<button class="entry personal" data-focus="${w.id}"><i class="key"></i>${esc(w.label)}<span class="grow"></span><small>${w.pid ? `CPU ${w.cpu_pct}% · ${w.rss_mb}M` : "待机"}</small><em>${w.active_slots} / ${w.capacity}</em></button>`
  ).join("");

  for (const btn of document.querySelectorAll("#intro [data-focus]")) {
    btn.onclick = () => { focusNode = btn.dataset.focus; openTab("feed"); };
  }
}

async function openTrajectoryDetail(qid) {
  selectedQid = qid;
  const res = await fetch(`/api/trajectory?run=${encodeURIComponent(selectedRun)}&qid=${encodeURIComponent(qid)}`);
  const data = await res.json();
  if (data.found) {
    selectedRecord = data.record;
    openTab("tasks");
  }
}

function renderTasksTab() {
  const d = $("detail");
  if (selectedRecord) {
    const rec = selectedRecord;
    const reasonings = rec.reasoning_contents || [];
    const calls = rec.tool_calls || [];
    let html = `
      <div class="tools">
        <button id="backToList" class="btn-soft">← 返回轨迹列表</button>
        <span class="pill ${rec.em ? "ok" : (rec.error ? "err" : "miss")}">${rec.em ? "EM 命中" : (rec.error ? "异常" : "未命中")}</span>
      </div>
      <div class="line"><span>QID #${esc(rec.query_id)}</span><span>${rec.turns} 轮 · 搜 ${rec.n_search} · 看 ${rec.n_browse} · ${rec.elapsed}s</span></div>
      <section class="research user">
        <p><strong>问题：</strong>${esc(rec.query)}</p>
        <p><strong>预测：</strong>${esc(rec.pred || "(空)")}</p>
        <p><strong>答案：</strong>${esc(rec.gold)}</p>
      </section>`;
    calls.forEach((c, idx) => {
      const rText = c.reasoning_content || reasonings[idx] || "";
      const isSearch = c.name === "search";
      html += `
        <section class="research ${isSearch ? "individual" : "public"}">
          <div class="line"><strong>Turn ${idx + 1} · ${esc(c.name)}</strong><span>${(c.documents || []).length} docs · 思考 ${rText.length}字</span></div>
          <p class="mono">${esc(JSON.stringify(c.arguments))}</p>
          ${c.documents?.length ? `<p class="mono" style="font-size:11px;color:var(--muted);">docids: ${esc(c.documents.join(", "))}</p>` : ""}
          ${rText ? `<details><summary>展开本轮思考过程 (${rText.length} 字)</summary><p>${esc(rText)}</p></details>` : ""}
        </section>`;
    });
    const finalR = rec.final_reasoning || reasonings[calls.length] || "";
    html += `
      <section class="research individual">
        <div class="line"><strong>Final Answer</strong><span>Turn ${rec.turns}</span></div>
        <p>${esc(rec.pred || "(空)")}</p>
        ${finalR ? `<details open><summary>最终推理 (${finalR.length} 字)</summary><p>${esc(finalR)}</p></details>` : ""}
      </section>`;
    d.innerHTML = html;
    $("backToList").onclick = () => { selectedRecord = null; renderTasksTab(); };
    return;
  }

  const q = searchFilter.trim().toLowerCase();
  const rows = (state.trajectories || []).filter(r =>
    !q || String(r.query_id).toLowerCase().includes(q)
      || (r.query || "").toLowerCase().includes(q)
      || (r.pred || "").toLowerCase().includes(q)
      || (r.gold || "").toLowerCase().includes(q)
  );
  d.innerHTML = `
    <input id="trajFilter" placeholder="筛选 QID / 题目 / 答案…" value="${esc(searchFilter)}" />
    <div class="line" style="margin-top:8px;"><span>已完成轨迹 ${rows.length} 条</span><span>点击展开每轮检索与思考</span></div>
    ${rows.length ? rows.slice(0, 100).map(r => `
      <div class="task" data-qid="${esc(r.query_id)}">
        <div class="task-head">
          <span class="mono" style="color:var(--text);">#${esc(r.query_id)}</span>
          <span class="pill ${r.em ? "ok" : (r.error ? "err" : "miss")}">${r.em ? "EM" : (r.error ? "ERR" : "MISS")}</span>
          <span style="margin-left:auto;font-size:11px;color:var(--muted);">${r.turns}轮 · 搜${r.n_search}/看${r.n_browse} · Ev ${pct(r.ev_recall)}</span>
        </div>
        <div class="task-q">${esc(r.query)}</div>
        <div class="task-ans">预测: ${esc(r.pred || "—")} · 标准: ${esc(r.gold || "")}</div>
      </div>
    `).join("") : '<p style="margin-top:14px;">暂无已完成轨迹，等待当前 Batch 落盘…</p>'}`;

  $("trajFilter").oninput = (e) => { searchFilter = e.target.value; renderTasksTab(); };
  for (const el of d.querySelectorAll(".task[data-qid]")) {
    el.onclick = () => openTrajectoryDetail(el.dataset.qid);
  }
}

function renderFeedTab() {
  const d = $("detail");
  const allNodes = topologyNodes();
  let html = `<select id="nodePick" aria-label="筛选节点"><option value="">全部节点</option>` +
    allNodes.map(n => `<option value="${n.id}" ${focusNode === n.id ? "selected" : ""}>${esc(n.label)}</option>`).join("") +
    `</select>`;

  if (focusNode) {
    const slot = (state.slots || []).find(s => s.id === focusNode);
    const worker = (state.workers || []).find(w => w.id === focusNode);
    if (slot) {
      html += `
        <section class="research ${slotTone(slot.phase)}">
          <div class="line"><strong>${esc(slot.label)} · ${phaseLabel(slot.phase)}</strong><span>#${esc(slot.query_id || "—")}</span></div>
          <p>${esc(slot.prompt || "等待任务发放…")}</p>
          <div class="line"><span>Turn ${esc(slot.turn ?? "—")} · 搜 ${esc(slot.n_search ?? "—")} / 看 ${esc(slot.n_browse ?? "—")}</span><span>${slot.llm_ms ? `LLM ${slot.llm_ms}ms` : ""} ${slot.tool_ms ? `检索 ${slot.tool_ms}ms` : ""}</span></div>
          ${slot.tool_arg ? `<p class="mono">Tool: ${esc(slot.tool_arg)}</p>` : ""}
          ${slot.reasoning_preview ? `<details open><summary>最近思考片段 (${slot.reasoning_chars || slot.reasoning_preview.length} 字)</summary><p>${esc(slot.reasoning_preview)}</p></details>` : ""}
          ${slot.last_qid ? `<div class="tools"><button id="inspectLastQid" class="btn-soft">查看 #${esc(slot.last_qid)} 完整轨迹</button></div>` : ""}
        </section>`;
    } else if (worker) {
      html += `
        <section class="research personal">
          <div class="line"><strong>${esc(worker.label)}</strong><span>PID ${worker.pid || "—"}</span></div>
          <div class="line"><span>活跃槽位 ${worker.active_slots} / ${worker.capacity}</span><span>CPU ${worker.cpu_pct}% · RSS ${worker.rss_mb} MB</span></div>
          <div class="line"><span>当前检索连接数</span><span>${worker.active_sockets}</span></div>
        </section>`;
    } else if (focusNode === "retriever") {
      const rh = state.os?.retriever_health, rs = state.os?.retriever_stats;
      html += `
        <section class="research individual">
          <div class="line"><strong>MPS 本地向量检索 (search)</strong><span>${rh ? `:${state.os.active_port} 在线` : "离线"}</span></div>
          <div class="line"><span>索引文档数</span><span>${rh?.docs ?? "—"}</span></div>
          <div class="line"><span>检索 p50 / p95</span><span>${rs ? `${rs.retrieve_p50_ms ?? "—"}ms / ${rs.retrieve_p95_ms ?? "—"}ms` : "—"}</span></div>
          <div class="line"><span>累计检索 / 预览缓存</span><span>${rs ? `${rs.n_retrieve} 次 / ${rs.preview_cache_size}` : `${state.metrics?.total_search ?? 0} 次`}</span></div>
        </section>`;
    } else if (focusNode === "corpus") {
      const rh = state.os?.retriever_health, rs = state.os?.retriever_stats;
      html += `
        <section class="research browse-tone">
          <div class="line"><strong>语料库全文读取 (browse · 无 MPS)</strong><span>${rh ? "Parquet 在线" : "离线"}</span></div>
          <div class="line"><span>语料文档数</span><span>${rh?.docs ?? "—"}</span></div>
          <div class="line"><span>读原文 p50 延迟</span><span>${rs ? `${rs.document_p50_ms ?? "—"}ms` : "—"}</span></div>
          <div class="line"><span>累计读取次数</span><span>${rs ? `${rs.n_document} 次` : `${state.metrics?.total_browse ?? 0} 次`}</span></div>
        </section>`;
    } else if (focusNode === "llm") {
      html += `
        <section class="research public">
          <div class="line"><strong>LLM 推理接口</strong><span>${esc(state.llm_model)}</span></div>
          <div class="line"><span>当前并发推理槽位</span><span>${(state.slots || []).filter(s => s.phase === "llm_infer").length} / 16</span></div>
        </section>`;
    } else if (focusNode === "dispatcher") {
      const disp = state.dispatch || {};
      html += `
        <section class="research user">
          <div class="line"><strong>任务分发器</strong><span>Batch ${disp.batch || (disp.batches_done ?? 0)} / ${disp.n_batches || "?"}</span></div>
          <div class="line"><span>已完成 / 总题数</span><span>${state.metrics?.n ?? 0} / ${disp.total_queries || 830}</span></div>
          <div class="line"><span>并发配置</span><span>${disp.workers || 4} Workers × ${disp.concurrency_per_worker || 4} = ${disp.total_slots || 16}</span></div>
        </section>`;
    }
  }

  let evs = state.events || [];
  if (focusNode.startsWith("slot-")) {
    const [, wi, si] = focusNode.split("-");
    evs = evs.filter(e => String(e.worker_id) === wi && String(e.slot_id) === si);
  } else if (focusNode.startsWith("worker-")) {
    const wi = focusNode.split("-")[1];
    evs = evs.filter(e => String(e.worker_id) === wi);
  } else if (focusNode === "retriever") {
    evs = evs.filter(e => e.tool_name === "search");
  } else if (focusNode === "corpus") {
    evs = evs.filter(e => e.tool_name === "browse");
  } else if (focusNode === "llm") {
    evs = evs.filter(e => e.event === "llm_done" || e.reasoning_preview);
  }

  html += `<div class="line"><span>最近检索 / 推理事件</span><span>${evs.length} 条</span></div>` +
    (evs.length ? evs.slice(0, 60).map(e => {
      const t = e.ts ? new Date(e.ts * 1000).toTimeString().slice(0, 8) : "";
      const src = `<span class="personal">W${e.worker_id ?? 0}-S${e.slot_id ?? 0}</span>`;
      const dst = e.tool_name === "browse"
        ? `<span class="browse-tone">语料库·browse</span>`
        : e.tool_name === "search"
          ? `<span class="individual">MPS·search</span>`
          : `<span class="public">${esc(state.llm_model)}</span>`;
      const body = e.tool_arg
        ? `${e.tool_arg}${e.tool_ms != null ? ` (${e.tool_ms}ms)` : ""}${e.top_docs?.length ? `\n→ [${e.top_docs.join(", ")}]` : ""}`
        : (e.reasoning_preview || e.final_answer || e.prompt || "");
      return `<div class="msg"><time>${t} · #${esc(e.query_id || "")}</time><b>${src} → ${dst}</b><p>${esc(body)}</p></div>`;
    }).join("") : '<p style="margin-top:10px;">暂无事件流。</p>');

  d.innerHTML = html;
  $("nodePick").onchange = (e) => { focusNode = e.target.value; illuminate(focusNode || null); renderFeedTab(); };
  if ($("inspectLastQid")) {
    const slot = (state.slots || []).find(s => s.id === focusNode);
    $("inspectLastQid").onclick = () => openTrajectoryDetail(slot.last_qid);
  }
}

function renderLogsTab() {
  $("detail").innerHTML =
    `<div class="line"><span>runs/baselines_830.log</span><span>最近 ${(state.log_tail || []).length} 行</span></div>` +
    `<div class="logbox">${esc((state.log_tail || []).join("\n") || "暂无日志")}</div>`;
}

function renderSidebar() {
  if (tab === "home") renderOverviewTab();
  else if (tab === "tasks") renderTasksTab();
  else if (tab === "feed") renderFeedTab();
  else if (tab === "logs") renderLogsTab();
}

function updateCanvasBadge() {
  if (!state) return;
  const disp = state.dispatch || {};
  const effSlots = (state.slots || []).map(effectiveSlot);
  const nInfer = effSlots.filter(s => s.phase === "llm_infer").length;
  const nWait = effSlots.filter(s => s.phase === "rpm_wait").length;
  const nRl = effSlots.filter(s => s.phase === "rate_limit").length;
  const nSearch = effSlots.filter(s => s.phase === "retrieve").length;
  const nBrowse = effSlots.filter(s => s.phase === "browse").length;
  const nIdle = Math.max(0, effSlots.length - nInfer - nWait - nRl - nSearch - nBrowse);
  const modeTag = state.telemetry_mode === "live_slots"
    ? `<span style="color:var(--individual-tone);">● 实时精确埋点</span>`
    : `<span style="color:var(--user-tone);">○ 进程估算（旧进程无槽位埋点）</span>`;
  $("canvasBadge").innerHTML =
    `<span><b>${esc(selectedRun)}</b></span>` +
    `<span style="color:var(--public-tone);">推理 ${nInfer}</span>` +
    (nWait ? `<span style="color:var(--user-tone);">排队 ${nWait}</span>` : "") +
    (nRl ? `<span style="color:var(--error-tone);">429 ${nRl}</span>` : "") +
    `<span style="color:var(--individual-tone);">搜 ${nSearch}</span>` +
    `<span style="color:var(--browse-tone);">看 ${nBrowse}</span>` +
    `<span>空闲 ${nIdle}</span>` +
    `<span>进度 ${state.metrics?.n ?? 0}/${disp.total_queries || 830}</span>` +
    modeTag;
}

// ---------- 30 分钟 429 累计分布图 + RPM 滚轮 ----------
const RPM_MIN = 10;
const RPM_MAX = 240;
let currentRpm = 120;
let rpmEditingUntil = 0;
let rpmCommitTimer = null;

function polarXY(cx, cy, r, deg) {
  const rad = ((deg - 90) * Math.PI) / 180;
  return [cx + r * Math.cos(rad), cy + r * Math.sin(rad)];
}
function arcPath(cx, cy, r, startDeg, endDeg) {
  const [sx, sy] = polarXY(cx, cy, r, startDeg);
  const [ex, ey] = polarXY(cx, cy, r, endDeg);
  const span = endDeg - startDeg;
  const large = Math.abs(span) > 180 ? 1 : 0;
  return `M ${sx.toFixed(2)} ${sy.toFixed(2)} A ${r} ${r} 0 ${large} 1 ${ex.toFixed(2)} ${ey.toFixed(2)}`;
}

function drawRpmWheel(rpmVal) {
  const clamped = Math.max(RPM_MIN, Math.min(RPM_MAX, Math.round(rpmVal)));
  const frac = (clamped - RPM_MIN) / (RPM_MAX - RPM_MIN);
  const startDeg = -135;
  const endDeg = 135;
  const valDeg = startDeg + frac * (endDeg - startDeg);
  $("rpmArcBg").setAttribute("d", arcPath(42, 42, 33, startDeg, endDeg));
  $("rpmArcFg").setAttribute("d", arcPath(42, 42, 33, startDeg, Math.max(startDeg + 1, valDeg)));
  const [tx, ty] = polarXY(42, 42, 33, valDeg);
  $("rpmThumb").setAttribute("cx", tx.toFixed(2));
  $("rpmThumb").setAttribute("cy", ty.toFixed(2));
  $("rpmValText").textContent = String(clamped);
  $("rpmRange").value = String(clamped);
  const workers = state?.rate_monitor?.workers || state?.dispatch?.workers || 4;
  const perW = clamped / Math.max(1, workers);
  const interval = perW > 0 ? (60 / perW).toFixed(2) : "0";
  $("rpmPerWorker").textContent = `${perW.toFixed(1)}/Worker · ${interval}s`;
}

function scheduleRpmCommit(nextRpm) {
  const clamped = Math.max(RPM_MIN, Math.min(RPM_MAX, Math.round(nextRpm / 5) * 5));
  currentRpm = clamped;
  rpmEditingUntil = Date.now() + 2500;
  drawRpmWheel(clamped);
  $("rpmSyncState").textContent = "下发中…";
  clearTimeout(rpmCommitTimer);
  rpmCommitTimer = setTimeout(async () => {
    if (!selectedRun) {
      $("rpmSyncState").textContent = "无实验";
      return;
    }
    try {
      const encoded = selectedRun.split("/").map(encodeURIComponent).join("/");
      const res = await fetch(`/api/runs/${encoded}/rpm`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ rpm: clamped }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
      $("rpmSyncState").textContent = `已生效 (${clamped})`;
      showToast(`全局 RPM 已实时调整为 ${clamped}`);
    } catch (err) {
      $("rpmSyncState").textContent = "下发失败";
      showToast(`RPM 调整失败：${err.message}`, true);
    }
  }, 220);
}

// 滚轮 + 拖拽 + 键盘 + 按钮 + 滑块
$("rpmPane").addEventListener("wheel", (e) => {
  e.preventDefault();
  const delta = e.deltaY < 0 ? 5 : -5;
  scheduleRpmCommit(currentRpm + delta);
}, { passive: false });

let wheelDrag = null;
$("rpmWheel").addEventListener("pointerdown", (e) => {
  $("rpmWheel").setPointerCapture(e.pointerId);
  wheelDrag = { y: e.clientY, x: e.clientX, startRpm: currentRpm };
});
$("rpmWheel").addEventListener("pointermove", (e) => {
  if (!wheelDrag) return;
  const dy = wheelDrag.y - e.clientY;
  const dx = e.clientX - wheelDrag.x;
  const steps = Math.round((dy + dx * 0.6) / 6);
  const next = Math.max(RPM_MIN, Math.min(RPM_MAX, Math.round((wheelDrag.startRpm + steps * 5) / 5) * 5));
  if (next !== currentRpm) scheduleRpmCommit(next);
});
$("rpmWheel").addEventListener("pointerup", () => { wheelDrag = null; });
$("rpmWheel").addEventListener("pointercancel", () => { wheelDrag = null; });
$("rpmWheel").addEventListener("keydown", (e) => {
  if (e.key === "ArrowUp" || e.key === "ArrowRight") { e.preventDefault(); scheduleRpmCommit(currentRpm + 5); }
  else if (e.key === "ArrowDown" || e.key === "ArrowLeft") { e.preventDefault(); scheduleRpmCommit(currentRpm - 5); }
});
$("rpmDec").onclick = () => scheduleRpmCommit(currentRpm - 5);
$("rpmInc").onclick = () => scheduleRpmCommit(currentRpm + 5);
$("rpmRange").oninput = (e) => scheduleRpmCommit(Number(e.target.value));

// ---------- LLM & Harness 运行期热切换 ----------
let rtEditingUntil = 0;
async function commitRuntimeSwitch(patch) {
  if (!selectedRun) return;
  rtEditingUntil = Date.now() + 2500;
  $("rtSyncState").textContent = "切换中…";
  try {
    const encoded = selectedRun.split("/").map(encodeURIComponent).join("/");
    const res = await fetch(`/api/runs/${encoded}/runtime`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(patch),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
    $("rtSyncState").textContent = "已生效";
    showToast(`已热切换 · LLM=${data.llm_model || "-"} · Harness=${data.harness || "auto"}`);
    await poll();
  } catch (err) {
    $("rtSyncState").textContent = "失败";
    showToast(`热切换失败：${err.message}`, true);
  }
}
$("rtModelSelect").onchange = (e) => {
  const m = e.target.value;
  // 切换模型时若当前是显式另一家 harness，顺手对齐对应 harness（auto 则保持）
  const curH = $("rtHarnessSelect").value;
  const nextH = curH === "auto" ? "auto" : (m.includes("deepseek") ? "deepseek" : (m.includes("hy") ? "hy" : "auto"));
  $("rtHarnessSelect").value = nextH;
  commitRuntimeSwitch({ llm_model: m, harness: nextH });
};
$("rtHarnessSelect").onchange = (e) => {
  commitRuntimeSwitch({ harness: e.target.value });
};

function syncRuntimeControls() {
  const rc = state?.runtime_control;
  if (!rc || Date.now() < rtEditingUntil) return;
  const ms = $("rtModelSelect");
  const presets = rc.model_presets || ["hy4-flash", "deepseek-reasoner", "deepseek-chat"];
  const curM = rc.llm_model || presets[0] || "hy4-flash";
  const wanted = presets.includes(curM) ? presets : [curM, ...presets];
  if (ms.options.length !== wanted.length || [...ms.options].some((o, i) => o.value !== wanted[i])) {
    ms.innerHTML = wanted.map(m => `<option value="${esc(m)}">${esc(m)}</option>`).join("");
  }
  ms.value = curM;
  $("rtHarnessSelect").value = rc.harness || "auto";
}

function fmtClock(ts) {
  const d = new Date(ts * 1000);
  return `${String(d.getHours()).padStart(2, "0")}:${String(d.getMinutes()).padStart(2, "0")}`;
}
function fmtClockSec(ts) {
  const d = new Date(ts * 1000);
  return `${String(d.getHours()).padStart(2, "0")}:${String(d.getMinutes()).padStart(2, "0")}:${String(d.getSeconds()).padStart(2, "0")}`;
}

function renderRateMonitor() {
  const rm = state?.rate_monitor;
  if (!rm) return;
  const nowSec = state.now || (Date.now() / 1000);
  const winSec = rm.window_sec || 1800;
  const tStart = nowSec - winSec;
  const pts = rm.points_429 || [];
  const rpmChanges = rm.rpm_changes || [];
  const total429 = rm.total_429_30m || 0;
  const max429 = rm.max_429_30m || 0;

  if (Date.now() > rpmEditingUntil && rm.target_rpm != null) {
    currentRpm = rm.target_rpm;
    drawRpmWheel(currentRpm);
  }

  $("rateAxisHint").textContent = max429 > 0 ? `30m · 峰值 ${max429}` : "30m";
  const k429 = $("kpi429");
  k429.textContent = `429: ${total429}`;
  k429.className = `rate-kpi ${total429 > 0 ? "warn" : "ok"}`;
  $("kpiActualRpm").textContent = `1m: ${rm.actual_rpm_1m ?? 0} RPM`;

  const wrap = $("rateSvgWrap");
  const svg = $("rateSvg");
  const W = Math.max(260, wrap.clientWidth || 640);
  const H = Math.max(70, wrap.clientHeight || 96);
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);

  const padL = 34;
  const padR = 12;
  const padT = 8;
  const padB = 22;
  const chartW = Math.max(40, W - padL - padR);
  const chartH = Math.max(24, H - padT - padB);
  const yMax = Math.max(1, max429);

  const xOf = (ts) => padL + Math.max(0, Math.min(1, (ts - tStart) / winSec)) * chartW;
  const yOf = (val) => padT + chartH - (val / yMax) * chartH;
  const timeBarY = padT + chartH;

  let out = `
    <defs>
      <linearGradient id="rlAreaGrad" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="var(--error-tone)" stop-opacity="0.34" />
        <stop offset="100%" stop-color="var(--error-tone)" stop-opacity="0.02" />
      </linearGradient>
    </defs>`;

  // 纵轴网格与刻度（0、中位、最高 429 次数）
  const yTicks = max429 >= 2 ? [0, Math.round(max429 / 2), max429] : [0, yMax];
  for (const tv of [...new Set(yTicks)]) {
    const yy = yOf(tv);
    out += `<line x1="${padL}" y1="${yy.toFixed(1)}" x2="${W - padR}" y2="${yy.toFixed(1)}" stroke="var(--line)" stroke-width="1" />`;
    out += `<text x="${padL - 6}" y="${(yy + 3.5).toFixed(1)}" text-anchor="end" fill="var(--muted)" font-size="10">${tv}</text>`;
  }

  // 底部 30 分钟时间条底槽 + 每 5 分钟刻度
  out += `<rect x="${padL}" y="${(timeBarY - 2).toFixed(1)}" width="${chartW}" height="4" rx="2" fill="var(--line)" />`;
  for (let i = 0; i <= 6; i++) {
    const ts = tStart + (winSec * i) / 6;
    const xx = xOf(ts);
    out += `<line x1="${xx.toFixed(1)}" y1="${padT}" x2="${xx.toFixed(1)}" y2="${(timeBarY + 3).toFixed(1)}" stroke="var(--line)" stroke-dasharray="2 3" stroke-width="0.9" />`;
    const lbl = i === 6 ? "现在" : fmtClock(ts);
    const anchor = i === 0 ? "start" : (i === 6 ? "end" : "middle");
    out += `<text x="${xx.toFixed(1)}" y="${H - 4}" text-anchor="${anchor}" fill="var(--muted)" font-size="10">${lbl}</text>`;
  }

  // RPM 调节竖线标记（自动防文字重叠）
  let lastRpmLabelX = -999;
  for (const rc of rpmChanges) {
    const xx = xOf(rc.ts);
    const rTip = `${fmtClockSec(rc.ts)} · 调节目标 RPM → ${rc.rpm}`;
    out += `<line class="rl-dot" data-tip="${esc(rTip)}" x1="${xx.toFixed(1)}" y1="${padT}" x2="${xx.toFixed(1)}" y2="${timeBarY}" stroke="var(--public-tone)" stroke-opacity="0.48" stroke-dasharray="3 2" stroke-width="1" />`;
    if (xx - lastRpmLabelX >= 48 && xx < W - padR - 36) {
      out += `<text x="${(xx + 3).toFixed(1)}" y="${padT + 9}" fill="var(--public-tone)" font-size="9.5" opacity="0.82">${rc.rpm}</text>`;
      lastRpmLabelX = xx;
    }
  }

  // 累计分布阶梯曲线 + 填充面积
  let stepD = `M ${padL.toFixed(1)} ${yOf(0).toFixed(1)}`;
  let cum = 0;
  for (const pt of pts) {
    const xx = xOf(pt.ts);
    stepD += ` L ${xx.toFixed(1)} ${yOf(cum).toFixed(1)}`;
    cum += 1;
    stepD += ` L ${xx.toFixed(1)} ${yOf(cum).toFixed(1)}`;
  }
  stepD += ` L ${(padL + chartW).toFixed(1)} ${yOf(cum).toFixed(1)}`;

  if (total429 > 0) {
    const areaD = `${stepD} L ${(padL + chartW).toFixed(1)} ${timeBarY.toFixed(1)} L ${padL.toFixed(1)} ${timeBarY.toFixed(1)} Z`;
    out += `<path d="${areaD}" fill="url(#rlAreaGrad)" />`;
    out += `<path d="${stepD}" fill="none" stroke="var(--error-tone)" stroke-width="1.8" stroke-linejoin="round" />`;
  } else {
    out += `<path d="${stepD}" fill="none" stroke="var(--individual-tone)" stroke-opacity="0.55" stroke-width="1.4" />`;
    out += `<text x="${(padL + chartW / 2).toFixed(1)}" y="${(padT + chartH / 2 + 3).toFixed(1)}" text-anchor="middle" fill="var(--muted)" font-size="11" opacity="0.78">最近 30 分钟内无 429 限流</text>`;
  }

  // 每个 429 点（同时标在底部时间条 + 累计曲线上）
  cum = 0;
  for (const pt of pts) {
    cum += 1;
    const xx = xOf(pt.ts);
    const yy = yOf(cum);
    const tip = `${fmtClockSec(pt.ts)} · W${pt.worker_id ?? 0} · 累计第 ${cum} 次 · 退避 ${pt.delay ?? "?"}s · RPM=${pt.rpm ?? "?"}`;
    // 时间条上的 429 亮点
    out += `<circle class="rl-dot" data-tip="${esc(tip)}" cx="${xx.toFixed(1)}" cy="${timeBarY.toFixed(1)}" r="3.1" fill="var(--error-tone)" stroke="var(--rail)" stroke-width="1" />`;
    // 累计分布曲线上的 429 点
    out += `<circle class="rl-dot" data-tip="${esc(tip)}" cx="${xx.toFixed(1)}" cy="${yy.toFixed(1)}" r="3.3" fill="var(--error-tone)" stroke="var(--rail)" stroke-width="1.1" />`;
  }

  svg.innerHTML = out;
}

$("rateSvg").addEventListener("pointermove", (e) => {
  const dot = e.target.closest?.(".rl-dot");
  const tip = $("rateTooltip");
  if (!dot) { tip.style.display = "none"; return; }
  const rect = $("rateSvgWrap").getBoundingClientRect();
  tip.textContent = dot.dataset.tip || "";
  tip.style.display = "block";
  const left = Math.min(rect.width - tip.offsetWidth - 6, Math.max(6, e.clientX - rect.left + 10));
  const top = Math.max(2, e.clientY - rect.top - 28);
  tip.style.left = `${left}px`;
  tip.style.top = `${top}px`;
});
$("rateSvg").addEventListener("pointerleave", () => { $("rateTooltip").style.display = "none"; });
new ResizeObserver(() => { if (state) renderRateMonitor(); }).observe($("rateSvgWrap"));
drawRpmWheel(currentRpm);

async function poll() {
  try {
    const q = selectedRun ? `?run=${encodeURIComponent(selectedRun)}` : "";
    const res = await fetch("/api/overview" + q);
    if (!res.ok) throw new Error("HTTP " + res.status);
    const data = await res.json();
    state = data;

    const sel = $("runSelect");
    const runs = data.runs || [];
    const cur = (selectedRun && runs.includes(selectedRun)) ? selectedRun : (data.selected_run || runs[0] || "");
    if (!runs.length) {
      sel.innerHTML = '<option value="">暂无实验</option>';
      selectedRun = "";
    } else {
      if (sel.options.length !== runs.length || [...sel.options].some((o, i) => o.value !== runs[i])) {
        sel.innerHTML = runs.map(r => `<option value="${esc(r)}" ${r === cur ? "selected" : ""}>${esc(r)}</option>`).join("");
      } else if (sel.value !== cur) {
        sel.value = cur;
      }
      selectedRun = sel.value || cur;
    }
    $("deleteRunBtn").disabled = !selectedRun;

    $("status").textContent = data.status === "running" ? "运行中" : "已完成 / 空闲";
    $("status").className = data.status;
    $("timer").textContent = formatTimer(data.elapsed_sec);
    $("link").textContent = `已连接 · ${new Date(data.now * 1000).toTimeString().slice(0, 8)}`;
    $("link").className = "";

    if (!builtTopology) buildTopology();
    updateCanvasBadge();
    renderNodes();
    renderRateMonitor();
    syncRuntimeControls();
    renderSidebar();
  } catch (err) {
    $("link").textContent = "连接中断";
    $("link").className = "off";
  }
}

$("runSelect").onchange = (e) => { selectedRun = e.target.value; selectedRecord = null; poll(); };
$("newRunBtn").onclick = openNewRunDialog;
$("deleteRunBtn").onclick = openDeleteRunDialog;
$("refreshNow").onclick = poll;
$("togglePoll").onclick = (e) => {
  paused = !paused;
  e.target.textContent = paused ? "继续刷新" : "暂停刷新";
};

openTab("home");
poll();
setInterval(() => { if (!paused) poll(); }, 350);
</script>
</body>
</html>
"""


def main() -> None:
    ap = argparse.ArgumentParser(description="ISP Lab · 16 并发检索与推理拓扑监控前端")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--log-file", default="runs/baselines_830.log")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8188)
    args = ap.parse_args()

    import uvicorn

    app = create_dashboard_app(os.path.abspath(args.runs_dir), os.path.abspath(args.log_file))
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
