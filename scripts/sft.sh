#!/usr/bin/env bash
# 官方四卡微调。WORK_DIR 必须是新目录。起点默认 Intern-Decision-4B。
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${DATA_PATH:?Set DATA_PATH to the aggregated JSONL}"
: "${WORK_DIR:?Set WORK_DIR to a fresh directory}"
export MODEL_PATH="${MODEL_PATH:-/data/yinxin/models/Intern-Decision-4B}"
export MEDIA_ROOT="${MEDIA_ROOT:-$ROOT/outputs/dagger_collect/images}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export NPROC_PER_NODE="${NPROC_PER_NODE:-4}"
export TOTAL_EPOCH="${TOTAL_EPOCH:-4}"
export GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-32}"
export LR="${LR:-2e-6}"
export LR_MIN="${LR_MIN:-2e-7}"
export SAVE_EACH_EPOCH="${SAVE_EACH_EPOCH:-1}"
export PYTHON_BIN="${PYTHON_BIN:-/data/yinxin/envs/intern_decision_xtuner/bin/python}"
export XTUNER_PATH="${XTUNER_PATH:-/data/yinxin/Intern-Decision/third_party/xtuner}"
cd /data/yinxin/Intern-Decision
exec bash scripts/train.sh
