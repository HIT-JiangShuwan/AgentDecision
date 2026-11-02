#!/usr/bin/env bash
# 训练场景 on-policy DAgger：采集后与原 JSONL 1:1 混合，再调用 scripts/sft.sh 续训。
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NAV="${INTERNAV_PYTHON:-/home/yinxin/miniconda3/envs/internnav_vlnce/bin/python}"
OUT="${OUT:-$ROOT/outputs/posttrain/dagger}"
GPU="${GPU:-0}"
BETA="${BETA:-0.5}"
ORIGINAL="${ORIGINAL_JSONL:-$ROOT/outputs/dagger_collect/train_clean.jsonl}"
mkdir -p "$OUT"
export JEV_IMAGE_SHM=0
export CUDA_VISIBLE_DEVICES="$GPU"
export INTERN_DECISION_CHECKPOINT="${INTERN_DECISION_CHECKPOINT:-$ROOT/outputs/sft/official-003/20261011192310/hf-870}"
PYTHONPATH="$ROOT/src" "$NAV" -m agentdecision.dagger.onpolicy \
  --output "$OUT" --beta "$BETA" ${LIMIT:+--limit "$LIMIT"}
if [[ ! -s "$ORIGINAL" ]]; then
  echo "找不到原始训练 JSONL: $ORIGINAL" >&2
  echo "采集已写到 $OUT/dagger.jsonl。把 ORIGINAL_JSONL 指到 official-003 的 train_clean.jsonl 后再混合。" >&2
  exit 2
fi
PYTHONPATH="$ROOT/src" "$NAV" -m agentdecision.dagger.onpolicy \
  --mix-dagger "$OUT/dagger.jsonl" --mix-original "$ORIGINAL" --mix-output "$OUT/mixed.jsonl"
export MODEL_PATH="$INTERN_DECISION_CHECKPOINT"
export DATA_PATH="$OUT/mixed.jsonl"
export MEDIA_ROOT=""
export WORK_DIR="${WORK_DIR:-$ROOT/outputs/sft/official-003-dagger}"
export LR=2e-6
export LR_MIN=2e-7
export TOTAL_EPOCH="${TOTAL_EPOCH:-1}"
export CUDA_VISIBLE_DEVICES="${TRAIN_GPUS:-0,1,2,3}"
exec bash "$ROOT/scripts/sft.sh"
