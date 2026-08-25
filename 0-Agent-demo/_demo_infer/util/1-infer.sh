#!/bin/bash
###
 # @Author: 算法组 蔡雨霖
 # @Date: 2026-08-25
 # @LastEditTime: 2026-08-25
 # @Description: 先对齐再推理。register/ 复用；repro/<project> 只留 bcd_map、crop、vismask。
 # @Command: bash 0-Agent-demo/_demo_infer/util/1-infer.sh
###
set -u
UTIL_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
DEMO_DIR="$(cd "$UTIL_DIR/.." && pwd)"
PROJECT_ROOT="$(cd "$DEMO_DIR/../.." && pwd)"
SCRIPT_DIR="$PROJECT_ROOT/0-QuickStart"

#--------------------------------------#
# 与 Customer.md §202608 对齐
#--------------------------------------#
devices="${INFER_GPU:-0}"
#--------------------------------------#
project="${INFER_PROJECT:-}"
#--------------------------------------#
test_dir="${INFER_TEST_DIR:-/home/yulin/0-data/1-ChangeDetect/TestSet/0-Feedback/260825/new}"
#--------------------------------------#
register_dir="$test_dir/register"
#--------------------------------------#
chkpt_path=""
#--------------------------------------#
config_path="$DEMO_DIR/customer/infer_noreg.yaml"
#--------------------------------------#

if [ -z "$project" ]; then
  echo "ERROR: set INFER_PROJECT (Customer tag)"
  exit 1
fi
if [ ! -d "$test_dir/A" ] || [ ! -d "$test_dir/B" ]; then
  echo "ERROR: test_dir missing A/B: $test_dir"
  exit 1
fi
if [ -z "$chkpt_path" ]; then
  chkpt_path="runs/0-train/$project/checkpoint/best.pth"
fi

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate samcd

cd "$PROJECT_ROOT"
if [ ! -f "$chkpt_path" ]; then
  echo "ERROR: checkpoint not found: $chkpt_path"
  exit 1
fi

python "$UTIL_DIR/0-register.py" \
  --test_dir "$test_dir" \
  --register_dir "$register_dir" \
  --config "$config_path" \
  --project_root "$PROJECT_ROOT"

n_src=$(ls "$test_dir/A" | wc -l)
n_ab=$(ls "$register_dir/A" 2>/dev/null | wc -l)
if [ "$n_ab" -ne "$n_src" ] || [ ! -d "$register_dir/register_B" ] || [ ! -f "$register_dir/roi.json" ]; then
  echo "ERROR: register/ not ready: $register_dir"
  exit 1
fi

run_dir="$test_dir/repro/$project"
tmp_pred="$run_dir/.tmp_aligned"
mkdir -p "$tmp_pred/bcd_map" "$run_dir/bcd_map" "$run_dir/vismask" "$DEMO_DIR/logs"
log_file="$DEMO_DIR/logs/${project}.infer.log"

echo "[infer] project=$project gpu=$devices  align=$register_dir"
CUDA_VISIBLE_DEVICES="$devices" PYTHONUNBUFFERED=1 python "$SCRIPT_DIR/scripts/inference.py" \
  --config "$config_path" \
  --chkpt_path "$chkpt_path" \
  --test_dir "$register_dir" \
  --pred_dir "$tmp_pred" \
  --dev_id 0 \
  > "$log_file" 2>&1
rc=$?
if [ $rc -ne 0 ]; then
  echo "ERROR: inference failed ($rc), see $log_file"
  tail -n 40 "$log_file"
  exit $rc
fi

python "$UTIL_DIR/2-pasteback.py" \
  --test_dir "$test_dir" \
  --register_dir "$register_dir" \
  --crop_pred_dir "$tmp_pred/bcd_map" \
  --out_bcd "$run_dir/bcd_map" | tee -a "$log_file"
rm -rf "$tmp_pred"

python "$PROJECT_ROOT/1-data-process/utils/mask.py" \
  --data-dir "$test_dir" \
  --pred-dir "$run_dir/bcd_map" \
  --out-dir "$run_dir/vismask" \
  --image-dir A | tee -a "$log_file"

rm -rf "$run_dir/crop"
python "$PROJECT_ROOT/0-QuickStart/utils/crop_mask.py" \
  --pred_dir "$run_dir" --output_dir "$run_dir/crop" \
  --expand 0.8 --imgA_dir "$test_dir/A" --imgB_dir "$register_dir/register_B" \
  --config "$config_path" | tee -a "$log_file"

# repro 只留 bcd_map / crop / vismask
rm -rf "$run_dir/_aligned_crop" "$run_dir/.tmp_aligned"
rm -f "$run_dir/infer.log"
if [ -L "$run_dir/register_B" ] || [ -d "$run_dir/register_B" ]; then
  rm -rf "$run_dir/register_B"
fi

echo "✅ infer done  pred=$run_dir  log=$log_file"
echo "   register=$register_dir  (A/ B/ register_B/)"
echo "   repro=$run_dir  (bcd_map/ crop/ vismask/)"
