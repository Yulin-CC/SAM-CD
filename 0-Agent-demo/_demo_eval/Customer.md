# Customer · 验证需求

> 用户自写，或 Agent 引导确认后填写。按月份追加，旧批次不删。未确认项写「待确认」，确认前不得开跑。

> 环境：`conda activate samcd`

### 1 概览

| 批次 | 模型 | 验证集 | ckpt | 结果文档 |
| --- | --- | --- | --- | --- |
| 202608 | v1.2, v1.3 | Testdir 三集 | `best.pth` | `0-results/testlog-2608.md` |

### 2 具体

## 202608

1. 目的：Testdir 三个子集上，对比旧模型 `SAMCD-2606-v1.2` 与新模型 `SAMCD-2608-v1.3`

2. 环境：`conda activate samcd`

3. 任务：eval

4. 本仓库入口：`bash 0-QuickStart/2-eval.sh`（本槽包装 `util/0-eval.sh` → `0-QuickStart/scripts/eval.py`）

5. 模型 / ckpt：

    | tag | path |
    | --- | --- |
    | v1.2 | `runs/0-train/1-ChangeDetect_SAMCD-2606-v1.2/checkpoint/best.pth` |
    | v1.3 | `runs/0-train/SAMCD-2608-v1.3/checkpoint/best.pth` |

6. 数据：`/home/yulin/0-data/1-ChangeDetect/TestSet/1-Testdir/`（`1-public` / `2-citytown` / `3-countryside`）

7. 本批规格：`customer/datasets.md`

8. 成功标准：写出对照表（已完成）

9. 结果：

    a. 文档写回：`0-Agent-demo/_demo_eval/0-results/testlog-2608.md`
    b. 可视化或权重：无
    c. 日志：`0-Agent-demo/_demo_eval/logs/`
