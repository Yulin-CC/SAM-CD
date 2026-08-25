# Testdir 新旧模型对比

Testdir 三个子集上，对比旧模型 `SAMCD-2606-v1.2` 与新模型 `SAMCD-2608-v1.3`。评估脚本：`0-QuickStart/scripts/eval.py`（与 `2-eval.sh` 相同）。**变化类 F1 上旧模型三集均更高。**

## 1 设置

- 数据：`/home/yulin/0-data/1-ChangeDetect/TestSet/1-Testdir/`
  - `1-public` 140 对
  - `2-citytown` 900 对
  - `3-countryside` 1434 对
- 权重
  - 旧：`runs/0-train/1-ChangeDetect_SAMCD-2606-v1.2/checkpoint/best.pth`
  - 新：`runs/0-train/SAMCD-2608-v1.3/checkpoint/best.pth`（epoch 50）
- 推理：整图 resize 到 512，TTA=true，threshold=0.5；**关闭 register**（Testdir 已是对齐 1024 图；默认配准 + TTA 会因 ROI 尺寸不齐崩溃）
- 预测：`{split}/repro/{project}/bcd_map/`（jpg 数量与 GT 一致）
- 指标：像素级变化类 Precision / Recall / F1；`mIoU` / `mf1` 为 `eval.py` 打印值（含背景）

当时临时关配准（Testdir 已对齐）；原始日志：`0-Agent-demo/_demo_eval/logs/`。

---

## 2 指标总表

数值为百分比。Δ 为新模型 − 旧模型。

| 数据集 | 模型 | Acc | Precision | Recall | **F1** | mIoU | mf1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1-public (140) | 旧 v1.2 | 98.17 | 83.40 | 75.68 | **79.35** | 81.94 | 89.20 |
| 1-public (140) | 新 v1.3 | 97.78 | 75.46 | 77.44 | 76.44 | 79.78 | 87.64 |
| 1-public | Δ | -0.39 | -7.94 | +1.76 | **-2.91** | -2.16 | -1.56 |
| 2-citytown (900) | 旧 v1.2 | 99.91 | 36.46 | 45.99 | **40.67** | 62.72 | 70.31 |
| 2-citytown (900) | 新 v1.3 | 99.93 | 47.65 | 32.04 | 38.31 | 61.81 | 69.14 |
| 2-citytown | Δ | +0.02 | +11.19 | -13.95 | **-2.36** | -0.91 | -1.17 |
| 3-countryside (1434) | 旧 v1.2 | 99.45 | 65.22 | 66.56 | **65.88** | 74.29 | 82.80 |
| 3-countryside (1434) | 新 v1.3 | 99.46 | 71.44 | 52.55 | 60.55 | 71.44 | 80.14 |
| 3-countryside | Δ | +0.01 | +6.22 | -14.01 | **-5.33** | -2.85 | -2.66 |

---

## 3 简要结论

- **F1**：三集都是旧模型更好，差距最大在 countryside（-5.33）。
- **public**：新模型召回略高（+1.76），精确率掉得更多（-7.94），整体 F1 -2.91。
- **citytown / countryside**：新模型更保守（精确率升、召回掉约 14 个点），F1 仍低于旧模型。citytown 变化极稀疏，Acc 都接近 99.9，F1 更能反映变化类表现。
