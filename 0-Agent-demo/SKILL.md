---
name: samcd-agent-demo
description: >-
  Frozen ops card for the SAM-CD repo on ubuntu@106.75.214.73: env, change
  dataset layout, script map, train slot, eval and infer. Read before
  training, eval, infer, or dataset prep in 0-Agent-demo. Use when the user
  says SAM-CD, SAMCD, 变化检测, or names this repo.
---

# 🧪 SAM-CD Agent 操作卡

  - **概述**: 在本仓做变化检测训练、验证、推理或数据处理时先读本文件。已冻结的项直接做，只在 [§8] 停下来问。
  - **日期**: 2026-12-03（§6.1 人审落盘；Step4 v3 一连通域一图）

---

## 0 已冻结

  - **主机**: `ubuntu@106.75.214.73`。不要换到 `192.168.0.6`。
  - **仓根**: `/home/yulin/1-project/3-TASK/SAM-CD`
  - **conda**: `source /home/ubuntu/miniconda3/etc/profile.d/conda.sh && conda activate samcd`
  - **解释器**: `/home/ubuntu/miniconda3/envs/samcd/bin/python`（Python 3.12，torch `2.11.0+cu128`）
  - **驱动**: CUDA 12.8。PyPI 上直接 `pip install torch` 会装到 CUDA 13，这台机器不能用。要重装时用 `https://download.pytorch.org/whl/cu128` 或已验证过的 `https://mirror.sjtu.edu.cn/pytorch-wheels/cu128/`。
  - **卡**: 当前 `0,1` 两张 RTX 4090。开跑前看 `nvidia-smi`。被 vLLM 占着就停，不要杀进程。
  - **边缘优化**: 用 `/home/ubuntu/miniconda3/envs/FastSAM/bin/python`。不要用 `samcd` 的 python，那个环境里的 ultralytics 已打过四层特征补丁。
  - **新数据路径**: 仍要用户给，禁止猜盘。

---

## 1 环境

  环境已在，`install_tbr.sh` 已打上（`utils/tbr/head.py` 与环境里的 ultralytics `head.py` 一致）。重装时在仓根执行：

    ```bash
    conda create -n samcd python=3.12 -y
    conda activate samcd
    pip install torch torchvision --index-url https://mirror.sjtu.edu.cn/pytorch-wheels/cu128/
    pip install -r z-others/requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
    bash install_tbr.sh
    ```

  - **补丁**: `install_tbr.sh` 把 `utils/tbr/` 盖进当前环境的 ultralytics，FastSAM 才输出四层特征。重装 ultralytics 后要再跑一次。
  - **权重**: 只认仓内 `weights/`。现有 `weights/FastSAM-x.pt`。CD 头在 `runs/0-train/<project>/checkpoint/best.pth`。缺文件先停，不默认下载。
  - 脚本里的占位 conda 路径换成上面的真实路径。

---

## 2 数据

  一套目录同时给训练和推理。yaml 的 `train` / `val` 是 txt 路径列表，每张 txt 的上一级就是该子集的根。

  | 角色 | 必备 | 怎么读 |
  | --- | --- | --- |
  | 一对图像 | `A/`、`B/`，文件名一一对应 | 推理只看这两目录 |
  | 变化标签 | `label/`，与 `A/` 同 stem 的 png | 训练和评估读。`0` 不变，非 0 是变化 |
  | 划分 | 同级 `train.txt`、`val.txt` | 每行是 `A/` 里的文件名，必须带后缀 |

  - `2-json2label.py` 把变化写成 `255`。读入时 `Color2Index` 把大于 1 的值收成 1，所以 `1` 和 `255` 都能训。不要写别的类别号。
  - 预标注（v1.5 出的掩膜 → SAM 修边 → Qwen 定档）走 [§6]。
  - `json/` 是 Labelme 中间产物。训练不读它。
  - 目录名不要混用。服务器 `1-data-process` 和产线仓 `tools/1-DataEngine/0-Data-Organize/util/` 都认 `A/` `B/` `label/` `json/`。同一份数据只用一套脚本。
  - 命名：`GEOAI-((ChangeD_Name))-(Public|Selfcollect|Feedback)-YYMM-(D)(OL)`。
  - 校验终态只留成对 `A/` `B/`。训练终态再加 `label/`、`train.txt`、`val.txt`。

---

## 3 脚本对照

  数据已在本机、目录符合 [§2] 时，用仓内 `1-data-process/`。从产线整理时，用产线四支，工作目录是产线仓的 `tools/1-DataEngine/0-Data-Organize/`。

  | 做什么 | 入口 |
  | --- | --- |
  | 双时相配准 | `1-data-process/utils/0-2-register.py` |
  | 切片，可同步裁 `label/` `json/` | `1-data-process/utils/0-3-image_tiling.py` |
  | Labelme polygon → `label/` | `1-data-process/utils/2-json2label.py` |
  | `label/` → Labelme json | `1-data-process/utils/2-label2json.py` |
  | 写 `train.txt` / `val.txt` | `1-data-process/utils/4-dataSet_division.py` |
  | A/B/json/label 对齐，删落单 | `1-data-process/utils/1-mergedataset.py` |
  | 成对改名 | `1-data-process/utils/3-rename_ab.py` |
  | 数量和对齐检查 | `1-data-process/utils/validate_dataset.py` |
  | **预标 Step1–3（Agent）** | `0-Agent-demo/_demo_prelabel/util/0-step123.sh` |
  | 数据整理单步（维护用） | `1-data-process/0-autolabel.sh` 等（Agent 不散指，见上） |
  | 产线配准 | `util/cd_register.py` |
  | 产线切片 | `util/cd_image_tiling.py` |
  | 产线 json → mask | `util/convert_json2mask.py` |
  | 产线划分 | `util/split.py --layout cd` |

  不要跑 `1-data-process/4-create_trainset.sh`。它还在调盘上没有的 `2-labels2mask.py`、`3-dataSet_division.py`、`4-pickup_dsample.py`。`0-1-changedata_merge.py` 只处理特定航线网格，不是通用整理。改脚本顶部的数据路径再跑，不要改转换逻辑。

---

## 4 训练

  不改 `0-QuickStart/`、`config/default.yaml`、仓库 `data/`。变量写在 `0-Agent-demo/_demo_train/util/0-train.sh`。数据列表放该槽 `customer/` 的 yaml，`dataset` 指这张。

  - 包装转发 `0-QuickStart/scripts/train.py`。`--data_root` 可以是 yaml（`train` / `val` 为 txt 列表），也可以是单个数据集根。
  - `--batch` 是每张卡的 DataLoader batch，并且同时盖掉 train 和 val。v1.4 双卡写 `64`，全局才是 128。`default.yaml` 里的 `train_batch_size: 128` 不是全局数，不要再除一次。
  - `project` 落到 `runs/0-train/<project>/`。已有同名目录就换名。盘上已有 Building v1.3、probe、probe-ddp、probe-ddp-b64、Building v1.4、Filed v0.0.2。
  - `best.pth` 和 `checkpoint_last.pth` 在 `runs/0-train/<project>/checkpoint/`。`resume=1` 才从 `checkpoint_last.pth` 续训。`load_path` 留空是从 FastSAM 编码器起头，不加载旧 CD 头。
  - `lr`、`crop_size`、`loss` 不在包装脚本里。要改就先把 `config/default.yaml` 抄到槽内，再把 `config_path` 指过去。

---

## 5 评估和推理

  测试两条线：指标只出 `TestSet/1-Testdir`；可视化 `1-Testdir` 与 `TestSet/0-Feedback` 都做。报告格式跟产线测试工程师手册。本仓只写入口和落盘。

  - **推理**: 看图 / 出掩膜走推理槽。测试集已经对齐就设 `INFER_SKIP_REGISTER=1`。没对齐就先 `bash 0-Agent-demo/_demo_infer/util/0-register.sh`，再 `bash 0-Agent-demo/_demo_infer/util/1-infer.sh`。第二次不要再开 ECC。
  - 落盘：`<test_dir>/register/`（`A/` `B/` `register_B/` `roi.json`）和 `<test_dir>/repro/<project>/`（`bcd_map/` `vismask/` `crop/`）。不要改正式 `label/`。
  - **edge_opt**: 默认开。用 [§0] 的 FastSAM python 和 `weights/FastSAM-x.pt`。
  - **指标**（测试工程师）：只对 `TestSet/1-Testdir` 下带 `label/` 的场景（png，`0` 不变，非 0 是变化）。先有该场景的 `bcd_map/`，再 `0-Agent-demo/_demo_eval/util/0-eval.sh` → `0-QuickStart/scripts/eval.py`。`GT_dir` 指 `label/`，`pred_dir` 指 `bcd_map/`。打印 Acc、precision、recall、F1、mIoU。禁止用 `0-Feedback` 算这些数。
  - **可视化**（测试工程师）：`1-Testdir` 与 `0-Feedback` 都做。Feedback 没有完整 `label/` 也照跑。产线叶子 `analysis.py --dataset <该套测试根> --pred <bcd_map 绝对路径>`，**不加 `--gt`**。缺 `draft/analysis` 时会问 Qwen，对预测连通域定档；已有结果且不 `--force` 则不重问。碎斑小于 32 像素不送模型；叠图细线、不写编号、不写 T1/T2，跟识图约定。只写 `draft/analysis/`，不移动 `A/` `B/`，不覆盖正式 `label/`。
  - **负样本挖掘**（**数据工程师**，不归模型工程师 / 测试工程师；**与测试可视化不是同一棒**）：
    目的是从本批推理里找出土地变化模型**容易误识别的连通域**，挖成负样本再送进下一轮训练，压实际场景误报。小连通域也要收，土地变化本来就常是碎斑。
    - 推理出 `bcd_map/` 之后，数据工程师用 Qwen `label_grade.py --masks` 按连通域定档（写 `draft/overlay/`，不要用测试那份 `draft/analysis/` 当挖掘结果）。叠图和发给 Qwen 的裁图**都不写字**（无 `#0`、无 T1/T2），只留彩色轮廓，避免字盖住原图带偏判断。
    - 收样本按图对、互斥，不删 `bcd_map`。多连通域时 `wrong` 优先、最大。
    - 有任意 `wrong`：整对 `A/` `B/` 只**移动**到数据父目录 `dsample/{A,B}`，并把该对无文字 vis（左右拼图、只画 wrong 连通域）写到同级 `dsample/vis/`，文件名与 `A/` `B/` 同 stem。交付就是这一个 `dsample/`（`A/` `B/` `vis/`）。不进 `sample/`。这就是负样本，下一轮训练要吃进去。
    - 没有 `wrong`、有 `fit`：整对**复制**到同级 `sample/{A,B}`。
    - 掩膜全空（模型未报变化）不动；没变化的判 `wrong`、也不动。
    - 同一对不能同时出现在 `dsample/` 和 `sample/`。不要按面积丢掉小连通域。
    - 人审：`draft/to_check/<类别>/` 是全景整图、只画当前连通域（wrong/fit）。一块一张，文件名 `图__000.jpg`，方便挪文件夹改档。发给 Qwen 的 `overlay/model/` 按连通域 4.5 倍裁窗。
    - 覆盖重跑：同一张票再推理时覆盖 `repro/<project>/{bcd_map,crop,vismask}`；配准仍 `INFER_SKIP_REGISTER=1`。定档 `--force` 覆盖 `draft/overlay/` 与 `to_check/`，再按上面重挖。
  - **导出**: `0-Agent-demo/_demo_train/util/4-export.sh`。要有对应 `best.pth`。
  - 不改 `0-QuickStart/` 里的 sh。训练看图走 infer 槽，指标走 eval 槽。

---

## 6 预标注（CD → SAM → Qwen，四步交付）

  给一套只有 `A/`、`B/` 的成对数据出变化掩膜与 **fit / wrong** 分档。Step4 结束即交付；**不写正式 `label/`**，不跑 adjust / review / `label_grade` 旧链路。

  - **`_demo_prelabel` 四槽**：Step1–4 全自动，交付见 `3-qwen/`。
  - 小样实测（`cd_sample` 10 对，192）：Step1–3+叠图 ≈2–3 min，Step4 Qwen ≈30 s。

  **目录约定（2026-12-01，`cd_sample` 已定稿）**

  - 输入只在数据集根：`A/`、`B/`（同名 stem）。
  - 规范产出在 `_work/prelabel/`，根下**不**再散落 `json/`、`label-pre/`、`label-sam/`。
  - **仅 CD 有推理掩膜的图**进入后续步（`active-stems.txt`）；全数据集 A/B 仍可能在根目录，但 `_work/prelabel` 不交 8000+ 空掩膜占位。
  - Step1–2：`1-samcd-v1.5/` → `json/`、`label/`、`vismask/`（Step2a `prune_zero_masks.py` 删掉全零）。
  - Step3：`2-tritonsam/` → SAM refine；**Step3a** `sam_mask_sweep.py` 去掉小于 32px 碎连通域（送 Qwen 前）；Step3b prune 全零后写 `active-stems.txt`。
  - Step4：`3-qwen/` → 只对 active 送 Qwen；`grades.json` 里 `n_active` ≤ `n_pairs`。
  - 临时：`_autolabel_tmp/bcd_map/` 仅核对 Step1。
  - **Agent 入口**（勿散指 `1-data-process/`）：
    - Step1–3：`DATA=<根> bash 0-Agent-demo/_demo_prelabel/util/0-step123.sh`
    - Step1–4 一键：`DATA=<根> bash …/0-run-prelabel.sh`
    - **106 上 Triton SAM**：Step3 需在 **192** 跑，或本机装 `tritonclient` 独立 venv（`DSH_ROOT=Algorithm_Assistant/.cursor`）；Qwen 可用本机 §0 `127.0.0.1:8081`。

  | 步 | 做什么 | 入口 | 产物 |
  | --- | --- | --- | --- |
  | 1 | 权重预标 | 包装内副本 `0-autolabel.sh` | `1-samcd-v1.5/json/` + `_autolabel_tmp/bcd_map/` |
  | 2 | json → 掩膜 | `2-json2label.py` | `1-samcd-v1.5/label/` |
  | 2b | 叠图 | `prelabel_vismask.py` | `1-samcd-v1.5/vismask/` |
  | 3 | Triton SAM | `sam_refine.py` | `2-tritonsam/label/` + `sam-refine-stats.csv` |
  | 3a | 小像素清扫 | `sam_mask_sweep.py` | 原地改 `label/`；`sam-mask-sweep.csv` |
  | 3b | prune 全零 | `prune_zero_masks.py` | `active-stems.txt` |
  | 3c | 掩膜 → Labelme | `2-label2json.py` | `2-tritonsam/json/` |
  | 3d | 叠图 | `prelabel_vismask.py` | `2-tritonsam/vismask/` |
  | 4 | Qwen 定档 | `1-qwen-grade.sh` | `3-qwen/grades.json` + `3-qwen/vismask/` + `fit/` + `wrong/` |
  | 4+ | 人审落盘 | `2-qwen-review-apply.sh` | 根 `json/` `label/`、`_work/toclean/`、可选 `_work/cd_publish/` |

  **(1) 权重预标**

  - `1-data-process/0-autolabel.sh` 顶部是**文件内变量**（`dataset`、`project`、`chkpt_path`、`dev_id`、`overwrite`、`register`），**没有 CLI 参数**。复制成 `<dataset>/_autolabel_tmp/0-autolabel-run.sh` 只改副本，原脚本不动。
  - `overwrite=0` 会跳过已有同名 json。数据根里若已经有空 json（模板件、旧导出件），要么先清空 `json/`，要么置 `overwrite=1`，否则等于没预标。
  - `dev_id` 是**单卡号**，不是卡列表。0/1 号被 vLLM 占着，用 2 或 3；2 号 2026-11-30 11:29 起被 v1.6 的 v16-smoke-1gpu 占，优先 3。
  - `chkpt_path` 只认仓内 `runs/0-train/<project>/checkpoint/best.pth` 或 `weights/` 里的权重；缺了停，不默认下载。
  - 跑完先把 `json/` 迁入 `1-samcd-v1.5/json/`，再看 `_autolabel_tmp/bcd_map/`、叠 `1-samcd-v1.5/vismask/`。

  **(2) 转 0/255 掩膜**

  - `2-json2label.py --path "<数据根>/_work/prelabel/1-samcd-v1.5"`；只认 polygon，空 `shapes` 出全零 png，变化写 `255`。
  - 写 `1-samcd-v1.5/label/`，**不写正式 `label/`**。

  **(3) Triton SAM 修边**

  - 服务地址以 `server/config/sam.json` 的 `url` 为准（`host:端口`，**不带 `http://` / `grpc://`**）。当前 `192.168.0.8:9001`，从本机客户端 TCP 通。
  - `192.168.0.8` 只开 **9001（gRPC）**，**探活只能走 gRPC**：用独立 venv 里的 `tritonclient.grpc` 建 `InferenceServerClient(url="192.168.0.8:9001")`，调 `is_server_ready()` 或 `get_model_repository_index()`，看 `sam_vit_h_encoder` / `sam_vit_h_decoder` 在不在；连不上或没有这两个模型就写「SAM 不可用」交回，**不起容器、不换地址**。`.8` 的 `8000` 是另一个服务（不是这套 Triton，`/v2/health/ready`、`/v2/models` 都回 404），**别打 `8000`**；`8001` / `8002` 拒连。
  - 客户端 `server/util/sam_client.py`：encoder 每图一次、embedding 可缓存，decoder 逐点出 mask；ViT-H 输入固定 `684×1024`，缩放要记着并映射回原图坐标。
  - 胶水 `_demo_prelabel/util/sam_refine.py`（2026-12-01）：
    - 读 `1-samcd-v1.5/label/`，写 `2-tritonsam/label/`；`--dataset` 为**数据根**（含 `A/`、`B/`）。
    - 每个 ≥`32` px 连通域质心 **1 前景点**；**A、B 各 decode 一次**，取与**该连通域** IoU 更高的一侧。
    - 默认仍送 SAM（见难例 `04.10_c001`）；可选 `--small-cc` / `--max-expand`。
    - &lt;32px 碎点原样保留；统计 `sam-refine-stats.csv`。
  - **(3a) 小像素清扫**：`sam_mask_sweep.py --dataset <根>`；阈值默认 **32px**（与 Qwen 连通域下限一致），环境变量 `SAM_SWEEP_MIN_AREA` 可改。统计 `2-tritonsam/sam-mask-sweep.csv`。人工在 Step4 前再扫一遍仍允许；下次重跑 Step3 链即自动清扫。
  - **(3c)(3d)** `2-label2json.py` 后 `prelabel_vismask.py`。
  - 依赖 `tritonclient[grpc]`：独立 venv，勿装进 `samcd`。

  **(4) Qwen 定档**

  - 入口：`1-qwen-grade.sh` 或 `0-run-prelabel.sh`（`QWEN_WORKERS` 可调并发）。
  - **一连通域一图**：SAM 整 mask 按连通域拆分；叠图进 `3-qwen/vismask/`，再送 Qwen；`fit/`、`wrong/` 软链此处。`2-tritonsam/vismask` 仍可多轮廓总览，**不**作 Qwen 输入。
  - 提示词：`PROMPT_VERSION=2026-12-02-v3`（只判图中标出的那一块）。
  - Qwen 本机：`127.0.0.1:8081`；大数据集 Step3+4 建议在 192（如 `192.168.106.202:4004`）。

  ### 6.1 Step4 人审 → 正式标签（固定流程）

  **人审分桶**（在 `<数据根>/_work/prelabel/3-qwen/` 下挪 vismask 或软链）：

  | 目录 | 含义 |
  | --- | --- |
  | `fit/` | 保留的变化连通域 |
  | `wrong/` | 剔除（误检、车辆等） |
  | `未对齐-删图像对/` | 配准差，**整对删除** |
  | `未标好-需要手标/` | 抽出手标，不进自动合并 |

  **阶段**（同一脚本，可拆开跑）：

  | 阶段 | 做什么 | 入口 |
  | --- | --- | --- |
  | 1 | 删 `未对齐` 所列 stem 的 `A/B/json/label/`，更新 `train.txt` | `PHASE=1` |
  | 2 | 按 `fit/` 连通域合 mask，写数据根 `json/` + `label/`；`wrong` 块去掉；全 wrong → 全零 | `PHASE=2` |
  | 3 | `未标好` → `<数据根>/_work/toclean/{A,B,json,label}/`；**起点**=`2-tritonsam` 掩膜 + 仅 **fit** 连通域（wrong 已剔） | `PHASE=3` |
  | 4 | 手标完成后，`toclean/json` 与 `toclean/label` 并回数据根（不覆盖你的手改） | `PHASE=4` |
  | 5 | 非零 `label/` 样本 → `<数据根>/_work/cd_publish/`，`json2label` + **9:1** `train.txt`/`val.txt` | `PHASE=5` |

  **命令**（`DATA` 为数据根）：

    ```bash
    # 审完 fit/wrong 后，自动三步
    DATA=<数据根> PHASE=1,2,3 bash 0-Agent-demo/_demo_prelabel/util/2-qwen-review-apply.sh

    # 手标 _work/toclean 确认后
    DATA=<数据根> PHASE=4,5 bash 0-Agent-demo/_demo_prelabel/util/2-qwen-review-apply.sh
    ```

    Windows：`python …/util/apply_qwen_review.py --dataset <数据根> --phase 1,2,3`

  - 报告：`<数据根>/_work/prelabel/qwen-review-apply.json`。
  - phase5 默认只打包**有变化**样本到 `cd_publish/`；全量 8925 含负样本另开任务。

  **这节里的停**

  - 缺权重、SAM/Qwen 不通、`A/B` 不同名、GPU 被占

---

## 7 停

  下面这些写进该槽 `todo.md` 再问，其余按上面做：

  - 缺 `weights/FastSAM-x.pt`，或缺指定的 `best.pth`
  - `A/` 与 `B/` 不同名，或 `label/`、txt 对不上
  - `0,1` 被别的进程占着
  - 新工程名会盖住已有 `runs/0-train/`
  - 用户没给新的数据根目录
  - 任务要靠 `4-create_trainset.sh` 才能做完
