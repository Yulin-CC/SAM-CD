# 预标注槽 `_demo_prelabel`

- **角色**：建筑变化 **Step1–3**（CD 预标 → 掩膜 → Triton SAM → Labelme）。Agent **只读本槽** `util/` 与 `customer/`，**不要**直接散指 `1-data-process/`（包装脚本内部仍会调仓内工具）。
- **数据根**：用户给的目录，须有 `A/`、`B/`。产出在 `<数据根>/_work/prelabel/`（见 `customer/work-layout.md`）。
- **默认权重**：`customer/building-v15.env`（v1.5.0 建筑）。
- **范围**：仅 Step1–4；不含 adjust、`review/`、正式 `label/` 整理。
- **一键**：`DATA=... bash util/0-run-prelabel.sh`（Step1–4）。
- **Step1–3**：`0-step123.sh`（SAM 后 `sam_mask_sweep.py` 碎斑清扫，再 vismask / Qwen）。
- **Step4**：`1-qwen-grade.sh` → `grades.json` + `3-qwen/vismask/`（单连通域）+ `fit/` + `wrong/`。
- **Step4 人审落盘**：整流程见仓内 **`0-Agent-demo/SKILL.md` §6.1**；入口 `util/2-qwen-review-apply.sh` 或 `apply_qwen_review.py --dataset <数据根>`。
- **确认前**：`DATA` 未指定、缺 `best.pth`、SAM/Qwen 不通 → 停，写 `todo.md`。