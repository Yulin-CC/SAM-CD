# Customer · 推理需求

> 用户自写，或 Agent 引导确认后填写。按月份追加 `## YYYYMM`。未确认项写「待确认」，确认前不得开跑。

## 202608

1. 目的：在 Feedback `260825/new` 上对比旧模型 v1.2 与新模型 v1.3；**先对齐再推理**（单/多模型共用一份 `register/`）。

2. 环境：`conda activate samcd`；设备：GPU 0 / 1（与 YOLOE 共用空余显存，不抢占、不杀其它任务）

3. 任务：infer

4. 本仓库入口：`bash 0-QuickStart/1-inference.sh`（本槽包装：`util/0-register.sh` 对齐 → `util/1-infer.sh` 推理）

5. 模型 / ckpt：

    | tag | path |
    | --- | --- |
    | 1-ChangeDetect_SAMCD-2606-v1.2 | `runs/0-train/1-ChangeDetect_SAMCD-2606-v1.2/checkpoint/best.pth` |
    | SAMCD-2608-v1.3 | `runs/0-train/SAMCD-2608-v1.3/checkpoint/best.pth` |

6. 数据：`/home/yulin/0-data/1-ChangeDetect/TestSet/0-Feedback/260825/new`（原图 `A/` `B/`）

7. 本批规格：`customer/testdirs.md`

8. 成功标准：对齐只做一次；`register/` 只留对齐图像对 + `register_B`；每个模型 `repro/<project>/` 只留 `bcd_map` `crop` `vismask`。

9. 结果：

    a. 文档写回：`0-Agent-demo/_demo_infer/0-results/`
    b. 可视化：`<test_dir>/repro/<project>/{bcd_map,crop,vismask}`
    c. 日志：`0-Agent-demo/_demo_infer/logs/`
