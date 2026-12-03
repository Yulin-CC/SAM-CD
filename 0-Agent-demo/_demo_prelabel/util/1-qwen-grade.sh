#!/bin/bash
# Step4：Qwen 只判 fit/wrong，产出 3-qwen/grades.json
set -eo pipefail
SLOT="$(cd "$(dirname "$0")/.." && pwd)"
DATA="${DATA:-}"
[ -n "$DATA" ] || { echo "用法: DATA=<数据根> $0"; exit 2; }

if [ -x /home/caiyulin/miniconda3/envs/samcd/bin/python ]; then
  PY=/home/caiyulin/miniconda3/envs/samcd/bin/python
  DSH="${DSH_ROOT:-/home/caiyulin/1-project/z-OTHERS/Algorithm_Assistant_dsh/.dsh}"
elif [ -x /home/yulin/miniconda3/envs/samcd/bin/python ]; then
  PY=/home/yulin/miniconda3/envs/samcd/bin/python
  DSH="${DSH_ROOT:-/home/yulin/1-project/z-OTHERS/Algorithm_Assistant/.cursor}"
else
  echo "未找到 python"; exit 2
fi

export MODEL_ROOT="$DSH"
mkdir -p "$DATA/_work/prelabel/3-qwen/vismask"

BASE_URL="${QWEN_BASE_URL:-}"
MODEL_NAME="${QWEN_MODEL:-}"
EXTRA=()
[ -n "$BASE_URL" ] && EXTRA+=(--base-url "$BASE_URL")
[ -n "$MODEL_NAME" ] && EXTRA+=(--model "$MODEL_NAME")
[ -n "${LIMIT:-}" ] && EXTRA+=(--limit "$LIMIT")
[ -n "${FORCE:-}" ] && EXTRA+=(--force)
[ -n "${QWEN_WORKERS:-}" ] && EXTRA+=(--workers "$QWEN_WORKERS")

exec "$PY" "$SLOT/util/qwen_prelabel_grade.py" \
  --dataset "$DATA" \
  --dsh "$DSH" \
  "${EXTRA[@]}" "$@"