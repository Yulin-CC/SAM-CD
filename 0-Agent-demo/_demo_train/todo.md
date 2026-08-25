# Agent-autodemo TODO

- **updated**: 2026-08-25 14:30
- **work_root**: 0-Agent-demo/_demo_train
- **slot**: _demo_train
- **phase**: confirm
- **current**: 骨架已建，等待用户确认 Customer.md
- **next**: 逐项确认 Customer.md 后再改 util/0-train.sh 开训
- **blocked**: 无

## Meta

- conda: samcd
- entry: bash 0-QuickStart/0-train.sh
- customer: Customer.md §202608
- spec: customer/recipe.md
- log_dir: 0-Agent-demo/_demo_train/logs
- results_dir: 0-Agent-demo/_demo_train/0-results
- wrapper: 0-Agent-demo/_demo_train/util/0-train.sh

## Checklist

- [ ] §2 确认 / 填写 Customer.md
- [x] §5 发现并冻结本仓库入口
- [ ] §4 检查环境与产物路径
- [ ] §4 执行（按单元一行）
- [ ] §4 写回 0-results
- [ ] §4 交付摘要

## Runs

| id | status | artifact | note |
| --- | --- | --- | --- |
| 待确认 | pending | | Customer 确认后填 tag |

## Notes

- 本文件是断点续跑真相源；每完成一个可恢复节点须更新。
- 状态枚举：`pending` / `in_progress` / `done` / `blocked` / `skipped`
- Agent **禁止改仓库源码**；脚本只放 `util/`
- 训后看图走 `_demo_infer`，指标走 `_demo_eval`
- QuickStart 当前默认 `project=SAMCD-2608-v1.3`、`dataset=data/0-ChangeD.yaml`，未写入 Customer，不算已确认
