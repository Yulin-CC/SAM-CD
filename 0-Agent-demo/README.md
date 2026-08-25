# 0-Agent-demo

Agent 工作目录：训练 / 验证 / 推理的需求、台账和包装脚本放这里，**不改仓库源码**。规范见 `.cursor/.skills/agent-autodemo/SKILL.md`（正文与 `~/.cursor/.skills/agent-autodemo` 相同）。

```
0-Agent-demo/
├── _demo_train/     # 训练
├── _demo_eval/      # 验证
└── _demo_infer/     # 推理
```

每个槽结构相同：`Customer.md` / `todo.md` / `customer/` / `util/` / `logs/` / `0-results/`。

确认对应槽 `Customer.md` 后再跑 `util/`，确认前不得开跑。
