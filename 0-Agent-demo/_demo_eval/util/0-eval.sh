#!/bin/bash
###
 # @Author: 算法组 蔡雨霖
 # @Date: 2026-08-25
 # @LastEditTime: 2026-08-25
 # @Description: 本槽验证包装。只转发 0-QuickStart/scripts/eval.py，不改源码。
 # @Command: bash 0-Agent-demo/_demo_eval/util/0-eval.sh
###
UTIL_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
DEMO_DIR="$(cd "$UTIL_DIR/.." && pwd)"
PROJECT_ROOT="$(cd "$DEMO_DIR/../.." && pwd)"

#--------------------------------------#
# 需要修改的值（与 Customer.md / customer/datasets.md 对齐后再跑）
#--------------------------------------#
tag=""                                 # 日志名，如 SAMCD-2608-v1.3__citytown
#--------------------------------------#
GT_dir=""                              # Ground Truth 标签目录
pred_dir=""                            # 预测 mask 目录（bcd_map）
#--------------------------------------#
config_path="config/default.yaml"
#--------------------------------------#

while [[ $# -gt 0 ]]; do
  case "$1" in
    --tag)      tag="$2"; shift 2 ;;
    --GT_dir)   GT_dir="$2"; shift 2 ;;
    --pred_dir) pred_dir="$2"; shift 2 ;;
    --config)   config_path="$2"; shift 2 ;;
    *) echo "ERROR: unknown arg $1"; exit 1 ;;
  esac
done

if [ -z "$tag" ] || [ "$tag" = "待确认" ]; then
  echo "ERROR: set tag after Customer.md is confirmed"
  exit 1
fi
if [ -z "$GT_dir" ] || [ ! -d "$GT_dir" ]; then
  echo "ERROR: GT_dir missing: $GT_dir"
  exit 1
fi
if [ -z "$pred_dir" ] || [ ! -d "$pred_dir" ]; then
  echo "ERROR: pred_dir missing: $pred_dir"
  exit 1
fi

#---------------#
# 切换到虚拟环境
#---------------#
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate samcd

#---------------#
# 运行评估程序
#---------------#
cd "$PROJECT_ROOT"
mkdir -p "$DEMO_DIR/logs"
log_file="$DEMO_DIR/logs/${tag}.eval.txt"

python "$PROJECT_ROOT/0-QuickStart/scripts/eval.py" \
  --config  "$config_path" \
  --GT_dir  "$GT_dir" \
  --pred_dir "$pred_dir" \
  | tee "$log_file"

echo "log $log_file"
