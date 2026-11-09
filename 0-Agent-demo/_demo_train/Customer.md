# Customer · 训练需求

> 用户自写，或 Agent 引导确认后填写。按月份追加，旧批次不删。未确认项写「待确认」，确认前不得开跑。

> 环境：`conda activate samcd`

### 1 概览

| Model | 数据 | 初始化 | epochs | batch | lr | 备注 |
| --- | --- | --- | --- | --- | --- | --- |
| `[ChangeDetect]-SAMCD_Building-2611-v1.4` | building TrainSet 全量 10 套 | 从头（FastSAM 编码器预训练） | 170 | 64×2 | 0.08 | 202611 已备好，等通知开跑 |
| `[ChangeDetect]-SAMCD_Building-2610-probe-v1.0-ddp-b64` | building probe Mix（同 v1.0） | 从头（FastSAM 编码器预训练） | 100 | 64×2 | 0.08 | 全局 128 对齐单卡；已完成 |
| `[ChangeDetect]-SAMCD_Building-2610-probe-v1.0-ddp` | building probe Mix（同 v1.0） | 从头（FastSAM 编码器预训练） | 100 | 128×2 | 0.08 | 202610 建筑 probe 双卡已完成；全局 256 步数减半 |
| `[ChangeDetect]-SAMCD_Building-2610-probe-v1.0` | building probe Mix（低有效率三套抽负） | 从头（FastSAM 编码器预训练） | 100 | 128 | 0.08 | 202610 建筑 probe 单卡已完成 |
| `[ChangeDetect]-SAMCD_Filed-2610-v0.0.2` | field Mixup + Mixup_dsample + Mixup_general | 从头（FastSAM 编码器预训练） | 170 | 128 | 0.08 | 202610 农田三集合并 |
| 待确认 | 待确认 | 待确认 | 待确认 | 待确认 | 待确认 | 202608 骨架 |

### 2 具体

## 202611-export

1. 目的：把已训完的 `[ChangeDetect]-SAMCD_Building-2611-v1.4` CD Head 导出为 ONNX（沿用 QuickStart 导出器）

2. 环境：`conda activate samcd`；设备：GPU 1（GPU 0 占用高）

3. 任务：export（与训练槽同模型）

4. 本仓库入口：`bash 0-QuickStart/4-export.sh`（本槽包装 `util/4-export.sh` → `0-QuickStart/scripts/export_cd_head.py`）

5. 模型 / ckpt：

    | tag | path |
    | --- | --- |
    | Building-2611-v1.4 | `runs/0-train/[ChangeDetect]-SAMCD_Building-2611-v1.4/checkpoint/best.pth` |

6. 数据：无（dummy 特征，不读训练集）

7. 本批规格：无

8. 成功标准：写出 `runs/0-train/[ChangeDetect]-SAMCD_Building-2611-v1.4/checkpoint/best.onnx`

9. 结果：

    a. 文档写回：`0-Agent-demo/_demo_train/0-results/`
    b. ONNX：`runs/0-train/[ChangeDetect]-SAMCD_Building-2611-v1.4/checkpoint/best.onnx`
    c. 日志：`0-Agent-demo/_demo_train/logs/`

## 202611-v1.4

1. 目的：用 `building/TrainSet` 全量 10 套（含 Ortho-2611、Zhongke-2611）训 `[ChangeDetect]-SAMCD_Building-2611-v1.4`，对照 probe-v1.0 与 2608-v1.3

2. 环境：`conda activate samcd`；设备：GPU 0,1（RTX 4090 ×2）

3. 任务：train（已完成，best @ epoch 152）

4. 本仓库入口：`bash 0-QuickStart/0-train.sh`（本槽包装 `util/0-train.sh` → `0-QuickStart/scripts/train.py --batch 64 --epochs 170`）

5. 模型 / ckpt：

    | tag | path |
    | --- | --- |
    | Building-2611-v1.4 | 从头训，`load_path` 留空；输出 `runs/0-train/[ChangeDetect]-SAMCD_Building-2611-v1.4/` |

6. 数据：`data/0-ChangeD-building-v1.4.yaml`（33816 条划分：train 30169 / val 3647）

7. 本批规格：`customer/recipe.md`

8. 成功标准：后台双卡开训，`train.log` 出现 `[DDP] world_size=2`，每卡 batch=64，epoch 循环开始

9. 结果：

    a. 文档写回：`0-Agent-demo/_demo_train/0-results/`
    b. 权重：`runs/0-train/[ChangeDetect]-SAMCD_Building-2611-v1.4/checkpoint/`
    c. 日志：`0-Agent-demo/_demo_train/logs/`（软链到该次 `train.log`）

## 202610-probe-ddp-b64

1. 目的：同一份 probe 数据双卡训，**每卡 64 / 全局 128 / lr=0.08**，步数对齐单卡 `probe-v1.0`，对照 `probe-v1.0-ddp`（128×2 全局 256）

2. 环境：`conda activate samcd`；设备：GPU 0,1（RTX 4090 ×2）

3. 任务：train（已开跑，PID 2250099）

4. 本仓库入口：`bash 0-QuickStart/0-train.sh`（本槽包装 `util/0-train.sh` → `0-QuickStart/scripts/train.py --batch 64`）

5. 模型 / ckpt：

    | tag | path |
    | --- | --- |
    | probe-v1.0-ddp-b64 | 从头训，`load_path` 留空；输出 `runs/0-train/[ChangeDetect]-SAMCD_Building-2610-probe-v1.0-ddp-b64/` |

6. 数据：`data/0-ChangeD-probe.yaml`（14176 张：train 12442 / val 1734）

7. 本批规格：`customer/recipe.md`

8. 成功标准：后台双卡开训，`train.log` 出现 `[DDP] world_size=2`，每卡 batch=64，epoch 循环开始

9. 结果：

    a. 文档写回：`0-Agent-demo/_demo_train/0-results/`
    b. 权重：`runs/0-train/[ChangeDetect]-SAMCD_Building-2610-probe-v1.0-ddp-b64/checkpoint/`
    c. 日志：`0-Agent-demo/_demo_train/logs/`（软链到该次 `train.log`）

## 202610-probe-ddp

1. 目的：同一份 `0-ChangeD-probe.yaml`，双卡 DDP 对照单卡 `probe-v1.0`（best @ 78）

2. 环境：`conda activate samcd`；设备：GPU 0,1（RTX 4090 ×2）

3. 任务：train（已完成）

4. 本仓库入口：`bash 0-QuickStart/0-train.sh`（本槽包装 `util/0-train.sh` → `0-QuickStart/scripts/train.py`）

5. 模型 / ckpt：

    | tag | path |
    | --- | --- |
    | probe-v1.0-ddp | 从头训，`load_path` 留空；输出 `runs/0-train/[ChangeDetect]-SAMCD_Building-2610-probe-v1.0-ddp/` |

6. 数据：`data/0-ChangeD-probe.yaml`（14176 张：train 12442 / val 1734）

7. 本批规格：`customer/recipe.md`

8. 成功标准：后台双卡开训，`train.log` 出现 `[DDP] world_size=2` 且 epoch 循环开始

9. 结果：

    a. 文档写回：`0-Agent-demo/_demo_train/0-results/`
    b. 权重：`runs/0-train/[ChangeDetect]-SAMCD_Building-2610-probe-v1.0-ddp/checkpoint/`
    c. 日志：`0-Agent-demo/_demo_train/logs/`（软链到该次 `train.log`）

## 202610-probe

1. 目的：用建筑 probe 配比（有效占比 r<10% 的集合取 `round((1-r)×50%×N)`，正样本全留再抽负）训练 `[ChangeDetect]-SAMCD_Building-2610-probe-v1.0`，对照全量 Building-2608-v1.3

2. 环境：`conda activate samcd`；设备：GPU 0（RTX 4090）

3. 任务：train

4. 本仓库入口：`bash 0-QuickStart/0-train.sh`（本槽包装 `util/0-train.sh` → `0-QuickStart/scripts/train.py`）

5. 模型 / ckpt：

    | tag | path |
    | --- | --- |
    | probe-v1.0 | 从头训，`load_path` 留空；输出 `runs/0-train/[ChangeDetect]-SAMCD_Building-2610-probe-v1.0/` |

6. 数据：`data/0-ChangeD-probe.yaml`（14176 张：train 12442 / val 1734）

7. 本批规格：`customer/recipe.md`

8. 成功标准：后台开训，写出 `runs/0-train/[ChangeDetect]-SAMCD_Building-2610-probe-v1.0/train.log`，epoch 循环开始

9. 结果：

    a. 文档写回：`0-Agent-demo/_demo_train/0-results/`
    b. 权重：`runs/0-train/[ChangeDetect]-SAMCD_Building-2610-probe-v1.0/checkpoint/`
    c. 日志：`0-Agent-demo/_demo_train/logs/`（软链到 `runs/0-train/[ChangeDetect]-SAMCD_Building-2610-probe-v1.0/train.log`）

## 202610

1. 目的：把 `field/` 下三套农田变化检测数据拢成一版，训练 `SAMCD_Filed-2610-v0.0.2`

2. 环境：`conda activate samcd`；设备：GPU 0（RTX 4090）

3. 任务：train

4. 本仓库入口：`bash 0-QuickStart/0-train.sh`（本槽包装 `util/0-train.sh` → `0-QuickStart/scripts/train.py`）

5. 模型 / ckpt：

    | tag | path |
    | --- | --- |
    | v0.0.2 | 从头训，`load_path` 留空；输出 `runs/0-train/[ChangeDetect]-SAMCD_Filed-2610-v0.0.2/` |

6. 数据：`data/0-ChangeD_Field.yaml`（三套 `field/GEOAI-*` 的 train/val.txt）

    | 数据集 | 成对 | train | val | 处理 |
    | --- | ---: | ---: | ---: | --- |
    | Mixup | 3055 | 2749 | 306 | 新集：json→mask，删 13 组 `f`，9:1 划分 |
    | Mixup_dsample | 1704 | 1533 | 171 | 新集：json→mask，9:1 划分 |
    | Mixup_general | 500 | 450 | 50 | 已有 label 与划分，直接并入 |
    | **合计** | **5259** | **4732** | **527** | |

7. 本批规格：`customer/recipe.md`

8. 成功标准：后台开训，写出 `runs/0-train/[ChangeDetect]-SAMCD_Filed-2610-v0.0.2/train.log`，epoch 循环开始

9. 结果：

    a. 文档写回：`0-Agent-demo/_demo_train/0-results/`
    b. 权重：`runs/0-train/[ChangeDetect]-SAMCD_Filed-2610-v0.0.2/checkpoint/`
    c. 日志：`0-Agent-demo/_demo_train/logs/`（软链到 `runs/0-train/[ChangeDetect]-SAMCD_Filed-2610-v0.0.2/train.log`）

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
