"""汇总在线多轮评测结果：按 Val-166 / Train-Valid-214 / Train-Other-450 / All-830 对比 Base / Cos / Chord。"""

from __future__ import annotations

import json
import os


def load_trajs(path: str) -> dict[str, dict]:
    if not os.path.isfile(path):
        return {}
    out: dict[str, dict] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out[str(r["query_id"])] = r
    return out


def summarize_subset(name: str, qids: set[str], recs: dict[str, dict], base_recs: dict[str, dict]) -> dict:
    sub = [recs[q] for q in sorted(qids) if q in recs]
    if not sub:
        return {"n": 0}
    n = len(sub)
    em = sum(1 for r in sub if r.get("em"))
    cg = sum(1 for r in sub if r.get("contains_gold"))
    err = sum(1 for r in sub if r.get("error"))
    turns = sum(float(r.get("turns", 0)) for r in sub) / n
    searches = sum(float(r.get("n_search", 0)) for r in sub) / n
    browses = sum(float(r.get("n_browse", 0)) for r in sub) / n
    # Flip stats vs Base on overlapping qids
    win, lose, both_ok, both_no = 0, 0, 0, 0
    for r in sub:
        q = str(r["query_id"])
        b_ok = bool(base_recs.get(q, {}).get("em"))
        m_ok = bool(r.get("em"))
        if m_ok and b_ok:
            both_ok += 1
        elif m_ok and not b_ok:
            win += 1
        elif not m_ok and b_ok:
            lose += 1
        else:
            both_no += 1
    return {
        "n": n,
        "em": round(em / n, 4),
        "em_cnt": em,
        "contains_gold": round(cg / n, 4),
        "failed": err,
        "avg_turns": round(turns, 2),
        "avg_search": round(searches, 2),
        "avg_browse": round(browses, 2),
        "vs_base": {"win": win, "lose": lose, "net": win - lose, "both_ok": both_ok, "both_no": both_no},
    }


def main() -> None:
    with open("runs/cv5_830/folds.json", encoding="utf-8") as f:
        val_qids = {str(q) for q in json.load(f)["folds"][0]["val_qids"]}
    tr_valid_qids = set()
    with open("runs/cv5_830/data/fold0/lrat_filtered_valid.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                tr_valid_qids.add(str(json.loads(line)["query_id"]))

    base = load_trajs("runs/bc_base_830/trajectories.jsonl")
    if not base or not val_qids.issubset(base):
        raise ValueError("Base 轨迹缺失或未覆盖验证折，无法做配对比较")
    all_qids = set(base.keys())
    tr_other_qids = all_qids - val_qids - tr_valid_qids

    models = {
        "base": base,
        "cos_lr3e-6": load_trajs("runs/fold0_valid_fullft/eval_cos_lr3e-6/trajectories.jsonl"),
        "chord_lr3e-6": load_trajs("runs/fold0_valid_fullft/eval_chord_lr3e-6/trajectories.jsonl"),
    }
    subsets = {
        "val_166": val_qids,
        "train_valid_214": tr_valid_qids,
        "train_other_450": tr_other_qids,
        "all_830": all_qids,
    }

    report = {}
    for mname, mrecs in models.items():
        if not mrecs:
            continue
        report[mname] = {sname: summarize_subset(sname, sqids, mrecs, base) for sname, sqids in subsets.items()}

    out_path = "runs/fold0_valid_fullft/online_eval_summary.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
