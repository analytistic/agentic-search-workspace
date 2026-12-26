#!/usr/bin/env bash
# 依次测两个模型。val 只跑留出折，all 复用同配置的 val 结果并跑其余题目。
set -euo pipefail
cd "$(dirname "$0")/../.."
PY="${PY:-isp/.venv/bin/python}"
out=runs/fold0_valid_fullft
case "${1:-val}" in
  val) subset=(--query-ids-file runs/cv5_830/data/fold0/val_qids.json) ;;
  all) subset=() ;;
  *) echo "Usage: $0 [val|all]" >&2; exit 2 ;;
esac
for model in chord_lr3e-6 cos_lr3e-6; do
  if [[ ! -f "$out/$model/config.json" ]]; then
    echo "Missing checkpoint: $out/$model" >&2
    exit 1
  fi
  if [[ "${1:-val}" == val && -f "$out/eval_$model/trajectories.jsonl" ]]; then
    "$PY" - "$out/eval_$model/trajectories.jsonl" "${subset[1]}" <<'PY'
import json
import sys
with open(sys.argv[2]) as f:
    ids = set(map(str, json.load(f)))
with open(sys.argv[1]) as f:
    if any(str(json.loads(line)["query_id"]) not in ids for line in f if line.strip()):
        sys.exit("已有全量或其他折的结果。请换独立实验目录，防止验证折覆盖已有轨迹。")
PY
  fi
done
for model in chord_lr3e-6 cos_lr3e-6; do
  "$PY" -m isp.eval --limit 0 --workers 4 --batch-size 32 --max-concurrency 4 \
    --index-glob "${ISP_INDEX_GLOB:-data/isp/indexes/browsecomp-plus-indexes/qwen3-embedding-0.6b/corpus.*.pkl}" \
    --corpus-path "${ISP_CORPUS_PATH:-data/browsecomp_plus/raw/corpus}" \
    --model-path "$out/$model" ${subset[@]+"${subset[@]}"} --resume \
    --serve-port 8141 --out "$out/eval_$model"
done
"$PY" isp/experiments/summarize_online.py
