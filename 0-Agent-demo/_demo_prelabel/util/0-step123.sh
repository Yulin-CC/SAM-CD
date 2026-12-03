#!/bin/bash
# 预标 Step1–3 包装：CD autolabel → json2label → sam_refine → label2json
# 用法: DATA=/path/to/dataset bash 0-Agent-demo/_demo_prelabel/util/0-step123.sh
set -eo pipefail

SLOT="$(cd "$(dirname "$0")/.." && pwd)"
SAMCD="$(cd "$SLOT/../.." && pwd)"
CONF="$SLOT/customer/building-v15.env"
[ -f "$CONF" ] && # shellcheck source=/dev/null
  source "$CONF"

DATA="${DATA:-}"
[ -n "$DATA" ] || { echo "用法: DATA=<数据根，含 A/B> $0"; exit 2; }
DATA="$(readlink -f "$DATA")"
[ -d "$DATA/A" ] && [ -d "$DATA/B" ] || { echo "缺少 A/ 或 B/: $DATA"; exit 2; }

PROJECT="${PROJECT:-'[ChangeDetect]-SAMCD_Building-2611-v1.5.0'}"
DEV_ID="${DEV_ID:-3}"
CHKPT="${CHKPT:-$SAMCD/runs/0-train/$PROJECT/checkpoint/best.pth}"
STEP1="$DATA/_work/prelabel/1-samcd-v1.5"
STEP3="$DATA/_work/prelabel/2-tritonsam"
SAM_REFINE="$SLOT/util/sam_refine.py"

if [ -x /home/caiyulin/miniconda3/envs/samcd/bin/python ]; then
  CONDA_BASE=/home/caiyulin/miniconda3
  DSH_ROOT="${DSH_ROOT:-/home/caiyulin/1-project/z-OTHERS/Algorithm_Assistant_dsh/.dsh}"
  PY_PRE="${PY_PRE:-$DSH_ROOT/.venv-prelabel/bin/python}"
elif [ -x /home/yulin/miniconda3/envs/samcd/bin/python ]; then
  CONDA_BASE=/home/yulin/miniconda3
  DSH_ROOT="${DSH_ROOT:-/home/yulin/1-project/z-OTHERS/Algorithm_Assistant/.cursor}"
  PY_PRE="${PY_PRE:-/home/yulin/miniconda3/envs/samcd/bin/python}"
else
  echo "未找到 samcd conda"; exit 2
fi
PY_SAMCD="$CONDA_BASE/envs/samcd/bin/python"
[ -f "$CHKPT" ] || { echo "MISS chkpt $CHKPT"; exit 2; }
[ -f "$SAM_REFINE" ] || { echo "MISS $SAM_REFINE"; exit 2; }
[ -x "$PY_PRE" ] || { echo "MISS prelabel python: $PY_PRE"; exit 2; }

echo "A=$(ls -1 "$DATA/A" | wc -l) B=$(ls -1 "$DATA/B" | wc -l)"
stat -c 'CHKPT_BYTES=%s PATH=%n' "$CHKPT" 2>/dev/null || ls -la "$CHKPT"

mkdir -p "$STEP1/json" "$STEP1/label" "$STEP1/vismask" \
  "$STEP3/label" "$STEP3/json" "$STEP3/vismask"
mkdir -p "$DATA/_autolabel_tmp"

NA="$(ls -1 "$DATA/A" 2>/dev/null | wc -l)"
_legacy_copy() {
  local src="$1" dst="$2" name="$3"
  [ -d "$src" ] || return 1
  local n
  n="$(find "$src" -maxdepth 1 -type f 2>/dev/null | wc -l)"
  [ "$n" -gt 0 ] || return 1
  if [ "$n" -ne "$NA" ]; then
    echo "WARN $name count $n != A $NA"; return 1
  fi
  echo "=== 迁入 $name ($n) → $dst ==="
  cp -a "$src/." "$dst/"
}
if [ "${SKIP_STEP1:-0}" != 1 ]; then
  rm -rf "$STEP1/json"/* "$STEP1/label"/* "$STEP1/vismask"/*
fi
rm -rf "$STEP3/label"/* "$STEP3/json"/* "$STEP3/vismask"/*
if [ -z "$(ls -A "$STEP1/label" 2>/dev/null)" ]; then
  _legacy_copy "$DATA/label-pre" "$STEP1/label" "label-pre" \
    || _legacy_copy "$DATA/_work/draft/label-pre" "$STEP1/label" "draft/label-pre" \
    || true
fi
if [ -z "$(ls -A "$STEP1/json" 2>/dev/null)" ]; then
  _legacy_copy "$DATA/json" "$STEP1/json" "json" \
    || _legacy_copy "$DATA/json-pre-label" "$STEP1/json" "json-pre-label" \
    || true
fi
S1J="$(find "$STEP1/json" -maxdepth 1 -type f 2>/dev/null | wc -l)"
S1L="$(find "$STEP1/label" -maxdepth 1 -type f 2>/dev/null | wc -l)"
if [ "$S1J" -eq "$NA" ] && [ "$S1L" -eq "$NA" ]; then
  rm -rf "$DATA/json" "$DATA/label-pre" "$DATA/label-sam" "$DATA/draft"
fi

export PYTHONPATH="$DSH_ROOT/server/util:$DSH_ROOT/server:$PYTHONPATH"
$PY_PRE - <<PY
import sys
sys.path.insert(0, "${DSH_ROOT}/server/util")
from sam_client import TritonSAM
c = TritonSAM()
print("SAM_READY=", c.client.is_server_ready())
PY

RUNSH="$DATA/_autolabel_tmp/0-autolabel-run.sh"
cp "$SAMCD/1-data-process/0-autolabel.sh" "$RUNSH"
python3 - <<PY
from pathlib import Path
p = Path("$RUNSH")
text = p.read_text(encoding='utf-8', errors='replace').splitlines()
subs = {
    'dev_id=': 'dev_id=${DEV_ID}',
    'project=': 'project="${PROJECT}"',
    'dataset=': 'dataset="$DATA"',
    'chkpt_path=': 'chkpt_path="$CHKPT"',
    'overwrite=': 'overwrite=${OVERWRITE:-1}',
    'register=': 'register=${REGISTER:-0}',
}
out = []
for line in text:
    hit = False
    for k, v in subs.items():
        if line.startswith(k):
            out.append(v)
            hit = True
            break
    if not hit:
        out.append(line)
p.write_text("\n".join(out) + "\n", encoding='utf-8')
PY
sed -i "s|^PROJECT_ROOT=.*|PROJECT_ROOT=\"$SAMCD\"|" "$RUNSH"
sed -i "s|^UTIL_DIR=.*|UTIL_DIR=\"$SAMCD/1-data-process/utils\"|" "$RUNSH"
sed -i 's|^rm -rf "\$tmp_dir"$|echo keep tmp_dir for sample verification|' "$RUNSH"

T0=$(date +%s)
S1J="$(find "$STEP1/json" -maxdepth 1 -type f 2>/dev/null | wc -l)"
S1L="$(find "$STEP1/label" -maxdepth 1 -type f 2>/dev/null | wc -l)"
if [ "${SKIP_STEP1:-0}" = 1 ] && [ "$S1J" -eq "$NA" ]; then
  echo "=== Step1 autolabel 跳过（SKIP_STEP1，json=$S1J）==="
  T1=$T0
  S1L="$(find "$STEP1/label" -maxdepth 1 -type f 2>/dev/null | wc -l)"
  if [ "$S1L" -lt "$NA" ]; then
    echo "=== Step2 json2label → 1-samcd-v1.5/label ==="
    "$PY_SAMCD" "$SAMCD/1-data-process/utils/2-json2label.py" --path "$STEP1"
  else
    echo "=== Step2 跳过（已有 label=$S1L）==="
  fi
  T2=$(date +%s)
  echo "STEP2_SEC=$((T2-T1))"
elif [ "$S1J" -eq "$NA" ] && [ "$S1L" -eq "$NA" ]; then
  echo "=== Step1–2 跳过（已有 $S1J json + $S1L label）==="
  T1=$T0
  T2=$T0
else
  echo "=== Step1 autolabel → 1-samcd-v1.5/json ==="
  # shellcheck source=/dev/null
  source "$CONDA_BASE/etc/profile.d/conda.sh"
  conda activate samcd
  bash "$RUNSH"
  if [ -d "$DATA/json" ]; then
    mv "$DATA/json"/* "$STEP1/json/"
    rmdir "$DATA/json" 2>/dev/null || true
  fi
  T1=$(date +%s)
  echo "STEP1_SEC=$((T1-T0))"
  echo "=== Step2 json2label → 1-samcd-v1.5/label ==="
  S1L="$(find "$STEP1/label" -maxdepth 1 -type f 2>/dev/null | wc -l)"
  if [ "$S1L" -lt "$NA" ] && [ "$S1J" -ge "$NA" ]; then
    "$PY_SAMCD" "$SAMCD/1-data-process/utils/2-json2label.py" --path "$STEP1"
  else
    echo "Step2 跳过（label=$S1L json=$S1J）"
  fi
  T2=$(date +%s)
  echo "STEP2_SEC=$((T2-T1))"
fi

echo "=== Step2a  prune 全零 CD 掩膜 → active-stems.txt ==="
"$PY_SAMCD" "$SLOT/util/prune_zero_masks.py" --root "$STEP1" --active-list "$DATA/_work/prelabel/active-stems.txt"
NA_ACTIVE="$(wc -l < "$DATA/_work/prelabel/active-stems.txt" | tr -d ' ')"
echo "NA=$NA NA_ACTIVE=$NA_ACTIVE"

VIS="$SLOT/util/prelabel_vismask.py"
echo "=== Step2b vismask (CD label) ==="
"$PY_SAMCD" "$VIS" --dataset "$DATA" \
  --masks "_work/prelabel/1-samcd-v1.5/label" \
  --out "_work/prelabel/1-samcd-v1.5/vismask" \
  --top "1-samcd v1.5 CD mask"

echo "=== Step3 sam_refine → 2-tritonsam/label ==="
PYTHONUTF8=1 PYTHONPATH="$DSH_ROOT/server/util:$DSH_ROOT/server" MODEL_ROOT="$DSH_ROOT" \
  "$PY_PRE" "$SAM_REFINE" \
  --dataset "$DATA" \
  --dsh "$DSH_ROOT" \
  --masks "_work/prelabel/1-samcd-v1.5/label" \
  --out "_work/prelabel/2-tritonsam/label" \
  --csv "$STEP3/sam-refine-stats.csv" \
  --force
T3=$(date +%s)
echo "STEP3_SEC=$((T3-T2))"

echo "=== Step3a 小像素清扫（<32px 连通域）→ 2-tritonsam/label ==="
SWEEP_MIN="${SAM_SWEEP_MIN_AREA:-32}"
"$PY_SAMCD" "$SLOT/util/sam_mask_sweep.py" --dataset "$DATA" --min-area "$SWEEP_MIN"

echo "=== Step3b 对齐非零 SAM 掩膜 → active-stems.txt ==="
"$PY_SAMCD" "$SLOT/util/prune_zero_masks.py" --root "$STEP3" \
  --active-list "$DATA/_work/prelabel/active-stems.txt"
NA_ACTIVE="$(wc -l < "$DATA/_work/prelabel/active-stems.txt" | tr -d ' ')"
echo "NA_ACTIVE(after SAM)=$NA_ACTIVE"

echo "=== Step3c label2json → 2-tritonsam/json ==="
"$PY_SAMCD" "$SAMCD/1-data-process/utils/2-label2json.py" --path "$STEP3"
T4=$(date +%s)
echo "STEP3C_JSON_SEC=$((T4-T3))"

echo "=== Step3d vismask (SAM label) ==="
"$PY_SAMCD" "$VIS" --dataset "$DATA" \
  --masks "_work/prelabel/2-tritonsam/label" \
  --out "_work/prelabel/2-tritonsam/vismask" \
  --top "2-tritonsam SAM label"
T5=$(date +%s)
echo "TOTAL_SEC=$((T5-T0)) VIS_SEC=$((T5-T4))"
tail -3 "$STEP3/sam-refine-stats.csv" 2>/dev/null || true
echo "DONE _work/prelabel"