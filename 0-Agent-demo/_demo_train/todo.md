# Agent-autodemo TODO

- **updated**: 2026-11-09
- **work_root**: 0-Agent-demo/_demo_train
- **slot**: _demo_train
- **phase**: done
- **current**: v1.4 CD Head ONNX 已写出；Windows D:\\2-models 不在本机
- **next**: 从 Linux staging 拷到 D:\\2-models
- **blocked**: 无

## Meta

- conda: samcd
- entry: bash 0-QuickStart/0-train.sh
- customer: Customer.md §202611-v1.4
- spec: customer/recipe.md
- log_dir: 0-Agent-demo/_demo_train/logs
- results_dir: 0-Agent-demo/_demo_train/0-results
- wrapper: 0-Agent-demo/_demo_train/util/0-train.sh
- export_wrapper: 0-Agent-demo/_demo_train/util/4-export.sh
- export_entry: bash 0-QuickStart/4-export.sh → 0-QuickStart/scripts/export_cd_head.py

## Checklist

- [x] §2 确认 / 填写 Customer.md
- [x] §5 发现并冻结本仓库入口
- [x] §4 检查环境与产物路径（数据 yaml 已写；未开训）
- [x] §4 执行（`util/0-train.sh`，devices=0,1，`--batch 64`，epochs=170；torchrun PID 3130064）
- [x] §4 写回 0-results
- [x] §4 交付摘要
- [x] §4 导出 ONNX（`util/4-export.sh`，best.onnx 10.1 MiB）

## Runs

| id | status | artifact | note |
| --- | --- | --- | --- |
| [ChangeDetect]-SAMCD_Building-2611-v1.4 | done | runs/0-train/[ChangeDetect]-SAMCD_Building-2611-v1.4 | ~23.7h；best @ 152 cls1 F1 0.773 |
| [ChangeDetect]-SAMCD_Building-2611-v1.4 onnx | done | runs/0-train/[ChangeDetect]-SAMCD_Building-2611-v1.4/checkpoint/best.onnx | 10.1 MiB；GPU 1；staging 见 0-results/stage-onnx-v1.4 |
| [ChangeDetect]-SAMCD_Building-2610-probe-v1.0-ddp-b64 | done | runs/0-train/[ChangeDetect]-SAMCD_Building-2610-probe-v1.0-ddp-b64 | ~6.3h；best @ 91 cls1 F1 0.702 |
| [ChangeDetect]-SAMCD_Building-2610-probe-v1.0-ddp | done | runs/0-train/[ChangeDetect]-SAMCD_Building-2610-probe-v1.0-ddp | 128×2=256 global；~6.3h；best @ 97 F1 0.547 |
| [ChangeDetect]-SAMCD_Building-2610-probe-v1.0 | done | runs/0-train/[ChangeDetect]-SAMCD_Building-2610-probe-v1.0 | best @ 78, cls1 F1 0.701 |
| [ChangeDetect]-SAMCD_Filed-2610-v0.0.2 | done | runs/0-train/[ChangeDetect]-SAMCD_Filed-2610-v0.0.2 | best @ 136, cls1 F1 0.733 |

## Notes

- 本文件是断点续跑真相源；每完成一个可恢复节点须更新。
- 状态枚举：`pending` / `in_progress` / `done` / `blocked` / `skipped`
- Agent **禁止改仓库源码**；脚本只放 `util/`
- 训后看图走 `_demo_infer`，指标走 `_demo_eval`
- 数据 yaml：`data/0-ChangeD-building-v1.4.yaml`（副本 `customer/0-ChangeD-building-v1.4.yaml`）
- 不覆盖已完成的 probe / field 跑次
