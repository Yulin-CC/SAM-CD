# Agent-autodemo TODO

- **updated**: 2026-08-25 14:35
- **work_root**: 0-Agent-demo/_demo_eval
- **slot**: _demo_eval
- **phase**: done
- **current**: 202608 Testdir 对照已迁入 0-results
- **next**: 等待用户看 0-results/testlog-2608.md；新批次先填 Customer
- **blocked**: 无

## Meta

- conda: samcd
- entry: bash 0-QuickStart/2-eval.sh
- customer: Customer.md §202608
- spec: customer/datasets.md
- log_dir: 0-Agent-demo/_demo_eval/logs
- results_dir: 0-Agent-demo/_demo_eval/0-results
- wrapper: 0-Agent-demo/_demo_eval/util/0-eval.sh

## Checklist

- [x] §2 确认 / 填写 Customer.md
- [x] §5 发现并冻结本仓库入口
- [x] §4 检查环境与产物路径
- [x] §4 执行（v1.2 / v1.3 × Testdir 三集，历史批次）
- [x] §4 写回 0-results/testlog-2608.md
- [x] §4 交付摘要

## Runs

| id | status | artifact | note |
| --- | --- | --- | --- |
| v1.2 × 1-public | done | logs/1-ChangeDetect_SAMCD-2606-v1.2__1-public.eval.txt | F1 79.35 |
| v1.3 × 1-public | done | logs/SAMCD-2608-v1.3__1-public.eval.txt | F1 76.44 |
| v1.2 × 2-citytown | done | logs/1-ChangeDetect_SAMCD-2606-v1.2__2-citytown.eval.txt | F1 40.67 |
| v1.3 × 2-citytown | done | logs/SAMCD-2608-v1.3__2-citytown.eval.txt | F1 38.31 |
| v1.2 × 3-countryside | done | logs/1-ChangeDetect_SAMCD-2606-v1.2__3-countryside.eval.txt | F1 65.88 |
| v1.3 × 3-countryside | done | logs/SAMCD-2608-v1.3__3-countryside.eval.txt | F1 60.55 |

## Notes

- 本文件是断点续跑真相源；每完成一个可恢复节点须更新。
- 状态枚举：`pending` / `in_progress` / `done` / `blocked` / `skipped`
- Agent **禁止改仓库源码**；脚本只放 `util/`
- 须先有推理产物（`bcd_map/`）再评；没有 pred 时本槽 `blocked`
- Testdir 已对齐，当时推理关 `register`，避免 TTA 尺寸错位
- `0-QuickStart/_mutilmodel-eval/` 已删除，产物迁入本槽
