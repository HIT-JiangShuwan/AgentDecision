#!/usr/bin/env bash
# 闭环 CWP 搜索：执行与 habitat_eval 对齐（polar d、1m 截断）。默认 860 步。不调用 Jev。
# 按场景分片。抽查再加 LIMIT，LIMIT 是每张卡的条数。
# 全量 R2R: bash scripts/cwp_search_r2r_unseen.sh
# 全量 RxR: bash scripts/cwp_search_rxr_unseen.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
NAV="${INTERNAV_PYTHON:-/home/yinxin/miniconda3/envs/internnav_vlnce/bin/python}"
DATASET="${DATASET:-r2r}"
SPLIT="${SPLIT:-val_unseen}"
LANG="${RXR_LANG:-en}"
if [[ "$DATASET" == "rxr" ]]; then
  OUT="${OUT:-$ROOT/outputs/cwp_rxr_discrete_paths_860}"
else
  OUT="${OUT:-$ROOT/outputs/cwp_discrete_paths_860}"
fi
read -r -a GPUS <<< "${GPUS:-0 1 2 3}"
WORLD_SIZE=${#GPUS[@]}
MAX_STEPS="${MAX_STEPS:-860}"
mkdir -p "$OUT"
export CWP_BATCH_RENDER=1
export MAGNUM_LOG=quiet
export HABITAT_SIM_LOG=quiet
export PYTHONUNBUFFERED=1

if [[ ! -x "$NAV" ]]; then
  echo "找不到仿真解释器: $NAV" >&2
  exit 1
fi
if [[ "$WORLD_SIZE" -lt 1 ]]; then
  echo "GPUS 不能是空的" >&2
  exit 1
fi
if [[ "$DATASET" != "r2r" && "$DATASET" != "rxr" ]]; then
  echo "DATASET 只能是 r2r 或 rxr" >&2
  exit 1
fi

echo "start $(date '+%F %T') dataset=$DATASET split=$SPLIT lang=$LANG world_size=$WORLD_SIZE gpus=${GPUS[*]} limit=${LIMIT:-all} max_steps=$MAX_STEPS only=${ONLY:-all} out=$OUT"
pids=()
for rank in "${!GPUS[@]}"; do
  gpu="${GPUS[$rank]}"
  shard="$OUT/$SPLIT/shard-$rank"
  mkdir -p "$shard"
  args=(
    -m agentdecision.dagger.discrete_search
    --dataset "$DATASET"
    --split "$SPLIT"
    --output "$OUT"
    --rank "$rank"
    --world-size "$WORLD_SIZE"
    --max-steps "$MAX_STEPS"
  )
  if [[ "$DATASET" == "rxr" ]]; then
    args+=(--rxr-lang "$LANG")
  fi
  CUDA_VISIBLE_DEVICES="$gpu" \
    PYTHONPATH="$ROOT/src" \
    CWP_BATCH_RENDER=1 \
    "$NAV" "${args[@]}" \
    ${ONLY:+--only "$ONLY"} \
    ${LIMIT:+--limit "$LIMIT"} \
    >"$shard/run.log" 2>&1 &
  pids+=("$!")
  echo "  rank $rank gpu $gpu pid ${pids[-1]}"
done

fail=0
set +e
for pid in "${pids[@]}"; do
  wait "$pid"
  code=$?
  if [[ "$code" -ne 0 ]]; then
    echo "rank pid $pid exit $code" >&2
    fail=1
  fi
done
set -e

PYTHONPATH="$ROOT/src" "$NAV" -m agentdecision.dagger.discrete_search \
  --merge --split "$SPLIT" --output "$OUT"
if [[ "$fail" -ne 0 ]]; then
  echo "搜索失败 $(date '+%F %T')，已完成的结果在 $OUT/$SPLIT" >&2
  exit 1
fi
echo "finished $(date '+%F %T')"
