#!/usr/bin/env bash
# R2R-CE val_unseen 闭环 CWP 搜索，860 步、1m 截断，与 habitat_eval 对齐。
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export DATASET=r2r
export SPLIT="${SPLIT:-val_unseen}"
export OUT="${OUT:-$ROOT/outputs/cwp_discrete_paths_860}"
export MAX_STEPS="${MAX_STEPS:-860}"
export GPUS="${GPUS:-0 1 2 3}"
exec bash "$ROOT/scripts/cwp_discrete_search.sh"
