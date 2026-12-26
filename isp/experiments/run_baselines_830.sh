#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
PY="${PY:-isp/.venv/bin/python}"
INDEX_GLOB="${ISP_INDEX_GLOB:-data/isp/indexes/browsecomp-plus-indexes/qwen3-embedding-0.6b/corpus.*.pkl}"
CORPUS="${ISP_CORPUS_PATH:-data/browsecomp_plus/raw/corpus}"
BASE_MODEL="${ISP_MODEL_PATH:-data/isp/models/Qwen3-Embedding-0.6B}"
LRAT_MODEL="data/isp/models/LRAT-Qwen3-Embedding-0.6B"

case "${1:-base}" in
  base|all) ;;
  *) echo "Usage: $0 [base|all]" >&2; exit 2 ;;
esac

echo "[$(date '+%F %T')] === [1/3] Base Baseline (830 queries, 16 concurrent) ==="
"$PY" -m isp.eval \
  --limit 0 --workers 4 --batch-size 32 --max-concurrency 4 \
  --max-tokens "${ISP_MAX_TOKENS:-16384}" --max-turns "${ISP_MAX_TURNS:-50}" \
  --index-glob "$INDEX_GLOB" --corpus-path "$CORPUS" --model-path "$BASE_MODEL" \
  --serve-port 8137 --resume \
  --out runs/bc_base_830

if [[ "${1:-base}" == base ]]; then exit 0; fi

echo "[$(date '+%F %T')] === [2/3] LRAT Frozen-Index Comparison (830 queries, 16 concurrent) ==="
"$PY" -m isp.eval \
  --limit 0 --workers 4 --batch-size 32 --max-concurrency 4 \
  --max-tokens "${ISP_MAX_TOKENS:-16384}" --max-turns "${ISP_MAX_TURNS:-50}" \
  --index-glob "$INDEX_GLOB" --corpus-path "$CORPUS" --model-path "$LRAT_MODEL" \
  --serve-port 8138 --resume \
  --out runs/bc_lrat_frozen_830

echo "[$(date '+%F %T')] === [3/3] Multi-Round Frozen-Index Continual Learning (Round 1 & Round 2) ==="
if [ ! -d runs/bc_multi_round_830/round_01/model ]; then
  "$PY" -m isp.finetune \
    --trajectories runs/bc_base_830/trajectories.jsonl \
    --index-glob "$INDEX_GLOB" --corpus-path "$CORPUS" --model-path "$BASE_MODEL" \
    --epochs 1 --lr 1e-6 --batch-size 32 --micro-batch 8 --tau 0.02 --length-weight \
    --out-model runs/bc_multi_round_830/round_01/model
fi
"$PY" -m isp.eval \
  --limit 0 --workers 4 --batch-size 32 --max-concurrency 4 \
  --max-tokens "${ISP_MAX_TOKENS:-16384}" --max-turns "${ISP_MAX_TURNS:-50}" \
  --index-glob "$INDEX_GLOB" --corpus-path "$CORPUS" --model-path runs/bc_multi_round_830/round_01/model \
  --serve-port 8139 --resume \
  --out runs/bc_multi_round_830/round_01/eval

if [ ! -d runs/bc_multi_round_830/round_02/model ]; then
  "$PY" -m isp.finetune \
    --trajectories runs/bc_base_830/trajectories.jsonl runs/bc_multi_round_830/round_01/eval/trajectories.jsonl \
    --index-glob "$INDEX_GLOB" --corpus-path "$CORPUS" --model-path runs/bc_multi_round_830/round_01/model \
    --epochs 1 --lr 1e-6 --batch-size 32 --micro-batch 8 --tau 0.02 --length-weight \
    --out-model runs/bc_multi_round_830/round_02/model
fi
"$PY" -m isp.eval \
  --limit 0 --workers 4 --batch-size 32 --max-concurrency 4 \
  --max-tokens "${ISP_MAX_TOKENS:-16384}" --max-turns "${ISP_MAX_TURNS:-50}" \
  --index-glob "$INDEX_GLOB" --corpus-path "$CORPUS" --model-path runs/bc_multi_round_830/round_02/model \
  --serve-port 8140 --resume \
  --out runs/bc_multi_round_830/round_02/eval

echo "[$(date '+%F %T')] === Retrieval-only benchmark across all 4 models ==="
"$PY" -m isp.retriever_bench \
  --index-glob "$INDEX_GLOB" --models \
    base="$BASE_MODEL" \
    lrat_frozen_idx="$LRAT_MODEL" \
    round_01=runs/bc_multi_round_830/round_01/model \
    round_02=runs/bc_multi_round_830/round_02/model \
  --out runs/bc_all_retriever_bench_830.json

echo "[$(date '+%F %T')] === ALL BASELINES COMPLETE ==="
