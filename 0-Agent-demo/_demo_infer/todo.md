# Agent-autodemo TODO

- **updated**: 2026-08-25 15:40
- **work_root**: 0-Agent-demo/_demo_infer
- **slot**: _demo_infer
- **phase**: done
- **current**: 推理落盘已改为先对齐再推理；260825 目录已按新约定整理
- **next**: 等待用户看结果
- **blocked**: 无

## Meta

- conda: samcd
- entry: bash 0-QuickStart/1-inference.sh → 0-QuickStart/scripts/inference.py
- customer: Customer.md §202608
- spec: customer/testdirs.md
- log_dir: 0-Agent-demo/_demo_infer/logs
- results_dir: 0-Agent-demo/_demo_infer/0-results
- wrapper: util/0-register.sh → util/1-infer.sh
- register_dir: /home/yulin/0-data/1-ChangeDetect/TestSet/0-Feedback/260825/new/register
- config: 0-Agent-demo/_demo_infer/customer/infer_noreg.yaml

## Checklist

- [x] §2 确认 / 填写 Customer.md
- [x] §5 发现并冻结本仓库入口
- [x] §4 检查环境与产物路径
- [x] §4 执行（按单元一行）
- [x] §4 写回 0-results
- [x] §4 交付摘要

## Runs

| id | status | artifact | note |
| --- | --- | --- | --- |
| v1.2 × fb-260825-new | done | `.../repro/1-ChangeDetect_SAMCD-2606-v1.2/{bcd_map,crop,vismask}` | 97/97 |
| v1.3 × fb-260825-new | done | `.../repro/SAMCD-2608-v1.3/{bcd_map,crop,vismask}` | 97/97 |
| slim register 260825 | done | `.../new/register/{A,B,register_B,roi.json}` | 去掉 cropped/infer_ab/warp_meta |

## Notes

- 禁止改仓库源码；对齐/贴回/精简只在 `util/`
- `roi.json` 仅供 pasteback 把 crop 预测贴回原图 A；约 18KB
- crop 前会清空 `crop/`，避免旧结果混入
