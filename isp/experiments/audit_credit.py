"""Count later positives among same-search negative candidates, once per search."""

import argparse
import json
from collections import defaultdict
from pathlib import Path


def audit(samples: Path, qrels: Path) -> dict[str, int]:
    evidence = defaultdict(set)
    for line in qrels.read_text(encoding="utf-8").splitlines():
        if line.strip():
            qid, _, docid, rel = line.split()
            if float(rel) > 0:
                evidence[qid].add(docid)

    positives = defaultdict(lambda: defaultdict(set))
    negatives = defaultdict(set)
    n = outside = 0
    with samples.open(encoding="utf-8") as rows:
        for line in rows:
            if not line.strip():
                continue
            row = json.loads(line)
            qid, turn = str(row["query_id"]), int(row["search_turn"])
            positives[qid][turn].add(str(row["pos_id"]))
            # Candidate pool only. The trainer samples from this pool later.
            negatives[qid, turn].update(
                set(map(str, row["same_search_neg_id"])) & set(map(str, row["neg_id"]))
            )
            n += 1
            outside += int(not row["in_current_search"])

    conflicts = verified = 0
    for qid, turns in positives.items():
        later = set()
        for turn in sorted(turns, reverse=True):
            overlap = later & negatives[qid, turn]
            conflicts += int(bool(overlap))
            verified += int(bool(overlap & evidence[qid]))
            later.update(turns[turn])
    return {
        "training_samples": n,
        "questions": len(positives),
        "search_steps": len(negatives),
        "steps_with_later_positive": conflicts,
        "steps_with_later_evidence_positive": verified,
        "samples_positive_outside_current_search": outside,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path,
                        default=Path("runs/cv5_830/data/fold0/lrat_filtered_valid.jsonl"))
    parser.add_argument("--qrels", type=Path,
                        default=Path("data/browsecomp_plus/processed/qrels_evidence.txt"))
    args = parser.parse_args()
    print(json.dumps(audit(args.samples, args.qrels), indent=2))
