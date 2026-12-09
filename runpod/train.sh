#!/bin/bash
set -e
cd "$(dirname "$0")/.."
OUT=${1:-/workspace/runs/sft_run1}
STEPS=${2:-3000}
mkdir -p "$(dirname "$OUT")"
nohup python -u scripts/train_sft.py \
  --train sft/train.jsonl \
  --val sft/val.jsonl \
  --steps "$STEPS" \
  --accum 8 \
  --lr 1e-4 \
  --eval-every 250 \
  --eval-n 96 \
  --save-every 250 \
  --out "$OUT" \
  --device cuda \
  > "$OUT.log" 2>&1 &
echo "launched -> $OUT.log"
echo "monitor: tail -f $OUT.log"
