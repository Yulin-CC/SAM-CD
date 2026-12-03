#!/bin/bash
# Step4 人审落盘（见 0-Agent-demo/SKILL.md §6.1）
set -eo pipefail
SLOT="$(cd "$(dirname "$0")/.." && pwd)"
DATA="${DATA:-}"
[ -n "$DATA" ] || { echo "用法: DATA=<数据根> PHASE=1,2,3 $0"; exit 2; }
PHASE="${PHASE:-1,2,3}"
if [ -x /home/caiyulin/miniconda3/envs/samcd/bin/python ]; then
  PY=/home/caiyulin/miniconda3/envs/samcd/bin/python
elif [ -x /home/ubuntu/miniconda3/envs/samcd/bin/python ]; then
  PY=/home/ubuntu/miniconda3/envs/samcd/bin/python
else
  PY=python3
fi
exec "$PY" "$SLOT/util/apply_qwen_review.py" --dataset "$DATA" --phase "$PHASE" "$@"