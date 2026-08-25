# 验证集规格

评估读 GT 与预测 mask，不直接读权重。pred_dir 一般为 `<test_dir>/repro/<project>/bcd_map`。

## Testdir（202608）

根目录：`/home/yulin/0-data/1-ChangeDetect/TestSet/1-Testdir/`

| split | 对数 | GT_dir | note |
| --- | ---: | --- | --- |
| 1-public | 140 | `.../1-Testdir/1-public/label` | |
| 2-citytown | 900 | `.../1-Testdir/2-citytown/label` | 变化极稀疏 |
| 3-countryside | 1434 | `.../1-Testdir/3-countryside/label` | |

- Testdir 已是对齐 1024 图；当时推理 **关闭 register**（默认配准 + TTA 会因 ROI 尺寸不齐崩溃）。
- 预测：`{split}/repro/{project}/bcd_map/`
