#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
POLICY_PYTHON="${POLICY_PYTHON:-/home/yinxin/miniconda3/envs/intern_decision_cudnn915/bin/python}"
export INTERNAV_PYTHON="${INTERNAV_PYTHON:-/home/yinxin/miniconda3/envs/internnav_vlnce/bin/python}"
CHECKPOINT="${CHECKPOINT:-$ROOT/outputs/sft/official-003/20261011192310/hf-870}"
OUT="${OUT:-$ROOT/outputs/rl-r2r-rxr-870}"
POOL="${POOL:-$OUT/val_unseen-${RXR_LANG:-en}.jsonl}"
RXR_LANG="${RXR_LANG:-en}"
for path in "$POLICY_PYTHON" "$INTERNAV_PYTHON"; do
  if [[ ! -x "$path" ]]; then echo "解释器不可执行: $path" >&2; exit 1; fi
done
if [[ ! -f "$CHECKPOINT/config.json" ]]; then echo "找不到模型: $CHECKPOINT" >&2; exit 1; fi
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export JEV_IMAGE_SHM=0
export CWP_BATCH_RENDER="${CWP_BATCH_RENDER:-1}"
if [[ ! -f "$POOL" ]]; then
  pool_args=(--output "$POOL" --rxr-lang "$RXR_LANG")
  if [[ -f "${R2R_REACHABLE:-$ROOT/outputs/cwp_discrete_paths/val_unseen/success.jsonl}" ]]; then
    pool_args+=(--r2r-reachable "${R2R_REACHABLE:-$ROOT/outputs/cwp_discrete_paths/val_unseen/success.jsonl}")
  fi
  if [[ -n "${RXR_REACHABLE:-}" && -f "$RXR_REACHABLE" ]]; then
    pool_args+=(--rxr-reachable "$RXR_REACHABLE")
  fi
  "$POLICY_PYTHON" -m agentdecision.rl.pool "${pool_args[@]}"
fi
export CUDA_VISIBLE_DEVICES="${TRAIN_GPU:-3}"
exec "$POLICY_PYTHON" -m agentdecision.rl.train \
  --checkpoint "$CHECKPOINT" --progress "$POOL" --output "$OUT" \
  --rxr-lang "$RXR_LANG" --habitat-gpus "${HABITAT_GPUS:-2}" \
  --rounds "${ROUNDS:-100}" --start-round "${START_ROUND:-0}" \
  --limit "${LIMIT:-24}" --epochs "${EPOCHS:-2}" \
  --group-size "${GROUP_SIZE:-16}" --anchors-per-episode "${ANCHORS_PER_EPISODE:-4}" \
  --max-decisions "${MAX_DECISIONS:-50}" \
  --max-approx-kl "${MAX_APPROX_KL:-0.2}" --max-clip-fraction "${MAX_CLIP_FRACTION:-0.5}" \
  --save-every "${SAVE_EVERY:-5}" --seed "${SEED:-0}" --lr "${LR:-2e-8}"
