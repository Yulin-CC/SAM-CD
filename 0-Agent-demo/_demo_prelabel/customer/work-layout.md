# 数据根 `_work/prelabel` 约定

```
<数据根>/
  A/  B/
  _work/
    prelabel/
      active-stems.txt   # CD 有推理掩膜的 stem（Step2a）；Step3a 后与非零 SAM 对齐
      1-samcd-v1.5/   json/  label/  vismask/   # 仅 active stems
      2-tritonsam/    label/  json/  vismask/  sam-refine-stats.csv  sam-mask-sweep.csv
      3-qwen/         grades.json  vismask/  fit/  wrong/
                    未对齐-删图像对/  未标好-需要手标/   # 人审分桶（vismask 同名 jpg）
      qwen-review-apply.json   # apply_qwen_review 报告
    toclean/          {A,B,json,label}/  README.md   # phase3：SAM+fit 起点，待手改
    cd_publish/       非零变化正样本 9:1（phase5，可选）
    experiments/      一次性试跑，非正式管线
  _autolabel_tmp/       Step1 临时 bcd_map
```

- `3-qwen/vismask`：送 Qwen 叠图，**一连通域一图**；`fit|wrong` 软链此处，不复用 `2-tritonsam/vismask`。
- 人审结束后用 `util/apply_qwen_review.py` 写回数据根 `json/`、`label/`（见 `0-Agent-demo/SKILL.md` §6.1）。

根下不写 `json-pre/`、`label-pre/`、`label-sam/`；训练终态可有根 `json/`、`label/`、`train.txt`。