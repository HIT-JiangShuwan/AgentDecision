#!/usr/bin/env bash
# RxR-CE val_unseen 闭环 CWP 搜索，860 步、1m 截断，与 habitat_eval 对齐。默认英语。
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export DATASET=rxr
export SPLIT="${SPLIT:-val_unseen}"
export RXR_LANG="${RXR_LANG:-en}"
export OUT="${OUT:-$ROOT/outputs/cwp_rxr_discrete_paths_860}"
export MAX_STEPS="${MAX_STEPS:-860}"
export GPUS="${GPUS:-0 1 2 3}"
exec bash "$ROOT/scripts/cwp_discrete_search.sh"
