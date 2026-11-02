#!/usr/bin/env bash
# Habitat VLN-CE 评测：DATASET=r2r|rxr。SFT=1 时走 cwp-sft harness（只问 waypoint、JPEG、1m 截断）。
# R2R/RxR 的 Jev 图默认是前方 224x224 JPEG。JEV_PANO=replace 时只喂 PanoVLN 同款 1280x640 ERP。
# 各 rank 的 stdout 带 [rank N] 前缀写入 OUT/eval.log，不另存 run.log / memory / jev_worker.log。
# 多卡时后台合并 rank*/progress.json，把全体 episode 的 SR/SPL/NE 写成 [all N] 行，结束时再写 OUT/result.json。
# 例：DATASET=r2r GPUS="3" CHECKPOINT=... bash scripts/eval.sh
# 例：DATASET=rxr RXR_LANG=en GPUS="2 3" EPISODES=2 bash scripts/eval.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
NAV="${INTERNAV_PYTHON:-/home/yinxin/miniconda3/envs/internnav_vlnce/bin/python}"
export INTERN_DECISION_PYTHON="${INTERN_DECISION_PYTHON:-/home/yinxin/miniconda3/envs/intern_decision_cudnn915/bin/python}"
DATASET="${DATASET:-r2r}"
SPLIT="${SPLIT:-val_unseen}"
LANG="${RXR_LANG:-en}"
SFT="${SFT:-0}"
CHECKPOINT="${CHECKPOINT:-/data/yinxin/AgentDecision/outputs/rl-r2r-rxr-870-microbatch/hf-round14}"
ID_FILE="${ID_FILE:-}"
EPISODES="${EPISODES:-100000}"
read -r -a GPUS <<< "${GPUS:-0 2 3}"
WORLD_SIZE=${#GPUS[@]}
if [[ "$DATASET" == "rxr" ]]; then
  OUT="${OUT:-$ROOT/outputs/rxr_ce_${SPLIT}_${LANG}}"
else
  OUT="/data/yinxin/AgentDecision/outputs/r2r-hf-round14"
fi
mkdir -p "$OUT"
exec > >(tee -a "$OUT/eval.log") 2>&1

if [[ ! -x "$NAV" ]]; then
  echo "找不到仿真解释器: $NAV" >&2
  exit 1
fi
if [[ ! -x "$INTERN_DECISION_PYTHON" ]]; then
  echo "找不到 Intern-Decision 解释器: $INTERN_DECISION_PYTHON" >&2
  exit 1
fi
if [[ "$DATASET" != "r2r" && "$DATASET" != "rxr" ]]; then
  echo "DATASET 只能是 r2r 或 rxr" >&2
  exit 1
fi

echo "start $(date '+%F %T') dataset=$DATASET split=$SPLIT sft=$SFT gpus=${GPUS[*]} out=$OUT"
pids=()
for rank in "${!GPUS[@]}"; do
  gpu="${GPUS[$rank]}"
  rank_out="$OUT"
  if [[ "$WORLD_SIZE" -gt 1 ]]; then
    rank_out="$OUT/rank$rank"
  fi
  mkdir -p "$rank_out"
  args=(
    -m agentdecision.habitat_eval
    --dataset "$DATASET"
    --split "$SPLIT"
    --episodes "$EPISODES"
    --gpu "$gpu"
    --rank "$rank"
    --world-size "$WORLD_SIZE"
    --output "$rank_out"
  )
  if [[ "$DATASET" == "rxr" ]]; then
    args+=(--rxr-lang "$LANG")
  fi
  if [[ -n "$CHECKPOINT" ]]; then
    args+=(--checkpoint "$CHECKPOINT")
  fi
  if [[ -n "$ID_FILE" ]]; then
    args+=(--id-file "$ID_FILE")
  fi
  if [[ "$SFT" == "1" ]]; then
    args+=(--sft-harness)
  fi
  if [[ "${JEV_PANO:-0}" == "replace" || "${JEV_PANO:-0}" == "only" ]]; then
    args+=(--pano-only)
  fi
  (
    env -u CUDA_VISIBLE_DEVICES \
      PYTHONPATH="$ROOT/src" \
      PYTHONUNBUFFERED=1 \
      MAGNUM_LOG=quiet \
      HABITAT_SIM_LOG=quiet \
      CWP_BATCH_RENDER="${CWP_BATCH_RENDER:-1}" \
      JEV_IMAGE_SHM="${JEV_IMAGE_SHM:-0}" \
      JEV_JPEG_DIR="${JEV_JPEG_DIR:-/dev/shm}" \
      JEV_ATTN="${JEV_ATTN:-sdpa}" \
      JEV_TF32="${JEV_TF32:-0}" \
      JEV_COMPILE="${JEV_COMPILE:-0}" \
      JEV_COMPILE_VISION="${JEV_COMPILE_VISION:-0}" \
      JEV_CPU_THREADS="${JEV_CPU_THREADS:-4}" \
      AGENT_DECISION_SELECT_ATTEMPTS="${AGENT_DECISION_SELECT_ATTEMPTS:-1}" \
      JEV_PANO="${JEV_PANO:-0}" \
      INTERN_DECISION_PYTHON="$INTERN_DECISION_PYTHON" \
      "$NAV" "${args[@]}" 2>&1 | sed -u "s/^/[rank ${rank}] /"
  ) &
  pids+=("$!")
  echo "  rank $rank gpu $gpu pid ${pids[-1]}"
done

watch_pid=""
if [[ "$WORLD_SIZE" -gt 1 ]]; then
  (
    PYTHONPATH="$ROOT/src" PYTHONUNBUFFERED=1 \
      "$NAV" -m agentdecision.habitat_eval --merge --watch --output "$OUT"
  ) &
  watch_pid="$!"
  echo "  merge-watch pid $watch_pid"
fi

fail=0
set +e
for pid in "${pids[@]}"; do
  wait "$pid"
  code=$?
  if [[ "$code" -ne 0 ]]; then
    echo "rank pid $pid exit $code"
    fail=1
  fi
done
if [[ -n "$watch_pid" ]]; then
  kill -TERM "$watch_pid" 2>/dev/null
  wait "$watch_pid" 2>/dev/null
fi
set -e

PYTHONPATH="$ROOT/src" PYTHONUNBUFFERED=1 \
  "$NAV" -m agentdecision.habitat_eval --merge --output "$OUT"

if [[ "$fail" -ne 0 ]]; then
  echo "评测失败 $(date '+%F %T')" >&2
  exit 1
fi
echo "finished $(date '+%F %T')"
