# 数据根 `_work/prelabel` 约定

```
<数据根>/
  A/  B/
  _work/
    prelabel/
      1-samcd-v1.5/   json/  label/  vismask/
      2-tritonsam/    label/  json/  vismask/  sam-refine-stats.csv
      3-qwen/         grades.json  fit/  wrong/（软链 → 2-tritonsam/vismask）
    experiments/      一次性试跑，非正式管线
  _autolabel_tmp/       Step1 临时 bcd_map
```

根下不写 `json/`、`label-pre/`、`label-sam/`。