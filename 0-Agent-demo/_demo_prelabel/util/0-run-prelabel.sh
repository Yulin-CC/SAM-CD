#!/bin/bash
# 预标 Step1–4：CD → SAM → vismask → Qwen fit/wrong
# 用法: DATA=<数据根> [QWEN_BASE_URL=...] [QWEN_MODEL=...] bash 0-run-prelabel.sh
set -eo pipefail
SLOT="$(cd "$(dirname "$0")/.." && pwd)"
DATA="${DATA:-}"
[ -n "$DATA" ] || { echo "用法: DATA=<数据根> $0"; exit 2; }

export DATA
bash "$SLOT/util/0-step123.sh"
bash "$SLOT/util/1-qwen-grade.sh"
echo "DONE prelabel → $DATA/_work/prelabel/{1-samcd-v1.5,2-tritonsam,3-qwen}/"