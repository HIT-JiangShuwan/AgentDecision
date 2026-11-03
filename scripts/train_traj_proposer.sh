#!/usr/bin/env bash
# ERP 短轨迹提案头。默认用合成探针把训练环跑通，不碰 Jev / CWP 权重。
# 服务器上：
#   cd /data/yinxin/AgentDecision
#   TRAJ_PYTHON="$INTERNAV_PYTHON" OUT=outputs/traj_proposer/smoke ./scripts/train_traj_proposer.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:$PYTHONPATH}"
export VLNCE_DATA_ROOT="${VLNCE_DATA_ROOT:-/data/yinxin/VLN-CE/data/datasets}"
export PANOVLN_DATA_ROOT="${PANOVLN_DATA_ROOT:-/data/yinxin/PanoVLN}"
export AGENTDECISION="${AGENTDECISION:-/data/yinxin/AgentDecision}"
PYTHON="${TRAJ_PYTHON:-${INTERNAV_PYTHON:-python3}}"
MODE="${MODE:-smoke}"
OUT="${OUT:-outputs/traj_proposer/smoke}"
LIMIT="${LIMIT:-64}"
EPOCHS="${EPOCHS:-16}"
BATCH_SIZE="${BATCH_SIZE:-8}"
LR="${LR:-3e-3}"
K="${K:-6}"
SEED="${SEED:-0}"
DEVICE="${DEVICE:-cpu}"
if ! "$PYTHON" -c "import numpy" >/dev/null 2>&1; then
  echo "当前解释器缺少 numpy: $PYTHON" >&2
  echo "可设置 TRAJ_PYTHON 或 INTERNAV_PYTHON。训练网络还需要 torch 和 pillow。" >&2
  exit 1
fi
if [[ "$MODE" == "smoke" || "$MODE" == "jsonl" ]]; then
  if ! "$PYTHON" -c "import torch, PIL" >/dev/null 2>&1; then
    echo "模式 ${MODE} 需要 torch 和 pillow。当前解释器: $PYTHON" >&2
    echo "Habitat 的 INTERNAV_PYTHON 若没有 torch，改用带 torch 的解释器，例如 POLICY_PYTHON。" >&2
    exit 1
  fi
fi
exec "$PYTHON" -m agentdecision.traj_train \
  --mode "$MODE" \
  --output "$OUT" \
  --limit "$LIMIT" \
  --epochs "$EPOCHS" \
  --batch-size "$BATCH_SIZE" \
  --lr "$LR" \
  --k "$K" \
  --seed "$SEED" \
  --device "$DEVICE" \
  "$@"
