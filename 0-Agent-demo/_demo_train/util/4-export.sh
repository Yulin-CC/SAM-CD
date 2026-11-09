#!/bin/bash
###
 # @Description: 本槽 ONNX 包装。只转发 0-QuickStart/scripts/export_cd_head.py，不改源码。
 # @Command: bash 0-Agent-demo/_demo_train/util/4-export.sh
###
set -u
UTIL_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
DEMO_DIR="$(cd "$UTIL_DIR/.." && pwd)"
PROJECT_ROOT="$(cd "$DEMO_DIR/../.." && pwd)"

#--------------------------------------#
# 与 Customer.md §202611-export 对齐后再跑
#--------------------------------------#
devices="${EXPORT_GPU:-1}"
#--------------------------------------#
project="${EXPORT_PROJECT:-[ChangeDetect]-SAMCD_Building-2611-v1.4}"
#--------------------------------------#
cd_head_weights="${EXPORT_CHKPT:-runs/0-train/$project/checkpoint/best.pth}"
cd_head_onnx_output="${EXPORT_ONNX:-runs/0-train/$project/checkpoint/best.onnx}"
#--------------------------------------#
config_path="${EXPORT_CONFIG:-config/default.yaml}"
#--------------------------------------#

log_file="$DEMO_DIR/logs/${project}.export.log"
mkdir -p "$DEMO_DIR/logs"

if [ -z "$project" ] || [ "$project" = "待确认" ]; then
  echo "ERROR: set project after Customer.md is confirmed"
  exit 1
fi

_conda_sh="${HOME}/miniconda3/etc/profile.d/conda.sh"
if [ ! -f "$_conda_sh" ]; then
  _conda_sh="$(conda info --base)/etc/profile.d/conda.sh"
fi
# shellcheck source=/dev/null
source "$_conda_sh"
conda activate samcd

cd "$PROJECT_ROOT"
if [ ! -f "$cd_head_weights" ]; then
  echo "ERROR: checkpoint not found: $cd_head_weights"
  exit 1
fi

export CUDA_VISIBLE_DEVICES="$devices"
{
  echo "========== CD Head ONNX  project=$project gpu=$devices =========="
  python ./0-QuickStart/scripts/export_cd_head.py \
    --cd_head_weights "$cd_head_weights" \
    -o "$cd_head_onnx_output" \
    --config "$config_path"
} 2>&1 | tee "$log_file"

exit "${PIPESTATUS[0]}"
