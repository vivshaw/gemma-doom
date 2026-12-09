#!/bin/bash
set -e
export HF_HOME=/workspace/.hf
export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$(dirname "$0")/.."
OUT=${1:-/workspace/runs/sft_run2}
STEPS=${2:-3000}
BATCH=${3:-2}
mkdir -p "$(dirname "$OUT")"
nohup python -u scripts/train_sft.py \
  --train sft/train.jsonl \
  --val sft/val.jsonl \
  --steps "$STEPS" \
  --batch "$BATCH" \
  --accum 4 \
  --lr 1e-4 \
  --eval-every 250 \
  --eval-n 96 \
  --save-every 250 \
  --out "$OUT" \
  --device cuda \
  > "$OUT.log" 2>&1 &
echo "launched -> $OUT.log"
echo "monitor: tail -f $OUT.log"
