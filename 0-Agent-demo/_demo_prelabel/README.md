# 0-Agent-demo

Agent 工作目录：训练 / 验证 / 推理 / **预标注** 的需求、台账和包装脚本放这里，**不改仓库源码**。规范见 `SKILL.md` [§6]。

```
0-Agent-demo/
├── _demo_train/
├── _demo_eval/
├── _demo_infer/
└── _demo_prelabel/    # Step1–4 预标（CD→SAM→Qwen，2026-12-01）
```

`_demo_prelabel` 与前三槽同构：`Customer.md` / `todo.md` / `customer/` / `util/` / `logs/` / `0-results/`。

确认 `Customer.md` 与 `DATA` 后：`util/0-run-prelabel.sh`（四步）或仅几何链 `0-step123.sh`。