#!/bin/bash
###
 # @Author: 算法组 蔡雨霖
 # @Date: 2026-08-25
 # @LastEditTime: 2026-08-25
 # @Description: 本槽训练包装。只转发 0-QuickStart/scripts/train.py，不改源码。
 # @Command: bash 0-Agent-demo/_demo_train/util/0-train.sh
###
UTIL_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
DEMO_DIR="$(cd "$UTIL_DIR/.." && pwd)"
PROJECT_ROOT="$(cd "$DEMO_DIR/../.." && pwd)"

#--------------------------------------#
# 需要修改的值（与 Customer.md 对齐后再跑）
#--------------------------------------#
devices="0"                            # GPU ID
#--------------------------------------#
project=""                             # 训练任务名 → runs/0-train/$project/
#--------------------------------------#
dataset="data/0-ChangeD.yaml"          # 数据集 yaml 或根目录
#--------------------------------------#
load_path=""                           # 微调初始化权重；留空则从头训练
resume=0                               # 1=从 checkpoint_last.pth 断点续训
background=1                           # 1=后台（nohup）
config_path="config/default.yaml"
#--------------------------------------#

if [ -z "$project" ] || [ "$project" = "待确认" ]; then
  echo "ERROR: set project after Customer.md is confirmed"
  exit 1
fi

#---------------#
# 切换到虚拟环境
#---------------#
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate samcd

#---------------#
# 运行训练程序
#---------------#
cd "$PROJECT_ROOT"
export CUDA_VISIBLE_DEVICES="$devices"
_resume_flag=""
[ "$resume" = "1" ] && _resume_flag="--resume"

log_file="runs/0-train/$project/train.log"
mkdir -p "$(dirname "$log_file")"
mkdir -p "$DEMO_DIR/logs"

cmd=(torchrun --nproc_per_node=1 --master_port=29501
  "$PROJECT_ROOT/0-QuickStart/scripts/train.py"
  --config    "$config_path"
  --project   "$project"
  --data_root "$dataset"
  --load_path "$load_path"
)

if [ -n "$_resume_flag" ]; then
  cmd+=("$_resume_flag")
fi

if [ "$background" = "1" ]; then
  nohup "${cmd[@]}" > "$log_file" 2>&1 &
  echo "✅ 后台训练已启动，PID: $!"
  echo "   日志: $log_file"
  echo "   查看: tail -f $log_file"
  echo "   停止: kill $!"
  ln -sfn "$PROJECT_ROOT/$log_file" "$DEMO_DIR/logs/${project}.log"
else
  "${cmd[@]}"
fi
