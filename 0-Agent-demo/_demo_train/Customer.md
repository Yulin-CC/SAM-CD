# Customer · 训练需求

> 用户自写，或 Agent 引导确认后填写。按月份追加，旧批次不删。未确认项写「待确认」，确认前不得开跑。

> 环境：`conda activate samcd`

### 1 概览

| Model | 数据 | 初始化 | epochs | batch | lr | 备注 |
| --- | --- | --- | --- | --- | --- | --- |
| 待确认 | 待确认 | 待确认 | 待确认 | 待确认 | 待确认 | |

### 2 具体

## 202608

1. 目的：待确认

2. 环境：`conda activate samcd`；设备：待确认

3. 任务：train

4. 本仓库入口：`bash 0-QuickStart/0-train.sh`（本槽包装 `util/0-train.sh` → `0-QuickStart/scripts/train.py`）

5. 模型 / ckpt：

    | tag | path |
    | --- | --- |
    | 待确认 | 待确认（从头训则 `load_path` 留空；微调填已有 `.pth`） |

6. 数据：待确认（QuickStart 当前默认 `data/0-ChangeD.yaml`，须用户确认后才用）

7. 本批规格：`customer/recipe.md`

8. 成功标准：待确认

9. 结果：

    a. 文档写回：`0-Agent-demo/_demo_train/0-results/`
    b. 权重：`runs/0-train/<project>/checkpoint/`
    c. 日志：`0-Agent-demo/_demo_train/logs/`（软链到 `runs/0-train/<project>/train.log`）
