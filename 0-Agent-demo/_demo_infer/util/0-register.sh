#!/bin/bash
###
 # @Author: 算法组 蔡雨霖
 # @Date: 2026-08-25
 # @LastEditTime: 2026-08-25
 # @Description: 只对齐：ECC 一次，register/ 精简为 A/ B/ register_B/ roi.json
 # @Command: bash 0-Agent-demo/_demo_infer/util/0-register.sh
###
set -u
UTIL_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
DEMO_DIR="$(cd "$UTIL_DIR/.." && pwd)"
PROJECT_ROOT="$(cd "$DEMO_DIR/../.." && pwd)"
test_dir="${INFER_TEST_DIR:-/home/yulin/0-data/1-ChangeDetect/TestSet/0-Feedback/260825/new}"
register_dir="$test_dir/register"
config_path="$DEMO_DIR/customer/infer_noreg.yaml"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate samcd
cd "$PROJECT_ROOT"
python "$UTIL_DIR/0-register.py" \
  --test_dir "$test_dir" \
  --register_dir "$register_dir" \
  --config "$config_path" \
  --project_root "$PROJECT_ROOT"
