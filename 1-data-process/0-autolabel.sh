#!/bin/bash
###
 # @Author: 算法组 蔡雨霖
 # @Date: 2026-08-26
 # @LastEditTime: 2026-08-26
 # @Description: 用 SAM-CD 对 A/B 推理，生成 Labelme JSON 供人工矫正；中间文件用完即删
###
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
UTIL_DIR="${SCRIPT_DIR}/utils"

#--------------------------------------#
# 需要修改的值
#--------------------------------------#
dev_id=0                                                                    # GPU 设备 ID
#--------------------------------------#
project="SAMCD-2608-v1.3"                                                   # 项目名称
#--------------------------------------#
dataset="/path/to/dataset"                                                  # 待标注目录（含 A/ B/）
#--------------------------------------#
chkpt_path="runs/0-train/$project/checkpoint/best.pth"                      # 模型权重
#--------------------------------------#
config_path="config/default.yaml"                                           # 统一配置文件路径
#--------------------------------------#
overwrite=0                                                                 # 1=覆盖已有 json；0=跳过已有
#--------------------------------------#
register=0                                                                  # 1=推理前 ECC 配准；0=已对齐则跳过
#--------------------------------------#

# 固定路径（无需修改）
output="$dataset/json"
tmp_dir="$dataset/_autolabel_tmp"


#---------------#
# 检查输入
#---------------#
if [ ! -d "$dataset/A" ] || [ ! -d "$dataset/B" ]; then
  echo "❌ 需要 $dataset/A 与 $dataset/B"
  exit 1
fi


#---------------#
# 模型推理 → 临时 bcd_map
#---------------#
cd "$PROJECT_ROOT"
mkdir -p "$tmp_dir"
python "$PROJECT_ROOT/0-QuickStart/scripts/inference.py" \
  --config "$config_path" \
  --chkpt_path "$chkpt_path" \
  --test_dir "$dataset" \
  --pred_dir "$tmp_dir" \
  --dev_id "$dev_id" \
  --register "$register"

if [ ! -d "$tmp_dir/bcd_map" ] || [ -z "$(ls -A "$tmp_dir/bcd_map" 2>/dev/null)" ]; then
  echo "❌ 推理未产出 bcd_map，保留临时目录: $tmp_dir"
  exit 1
fi


#---------------#
# mask → Labelme JSON（CD 规范 json/）
#---------------#
overwrite_flag=""
[ "$overwrite" = "1" ] && overwrite_flag="--overwrite"
python "$UTIL_DIR/0-autolabel.py" \
  --Path "$dataset" \
  --pred-dir "$tmp_dir/bcd_map" \
  $overwrite_flag


#---------------#
# 删除中间文件（仅保留 json/ 供矫正）
#---------------#
rm -rf "$tmp_dir"
echo ""
echo "✅ 自动标注完成"
echo "   JSON: $output"
echo "   人工矫正后可用 4-create_trainset.sh 转 label/ 并划分训练验证集"
