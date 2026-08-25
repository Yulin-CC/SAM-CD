# 推理规格

变化检测为闭集（变化 / 不变）。确认后填写测试目录；目录须含 `A/`、`B/`。

落盘约定（本槽包装）：

```
<test_dir>/
  A/ B/                         # 原图
  register/
    A/ B/                       # 对齐图像对（overlap crop；ECC 失败则原图）
    register_B/                 # 全图 warped B（crop 对比用）
    roi.json                    # 贴回全图 bcd_map 用
  repro/<project>/
    bcd_map/  vismask/  crop/
```

先 `util/0-register.sh`（已齐则跳过 ECC），再 `INFER_PROJECT=... util/1-infer.sh`。推理 `register.enable=false`，禁止二次 ECC。

| tag | test_dir | note |
| --- | --- | --- |
| fb-260825-new | `/home/yulin/0-data/1-ChangeDetect/TestSet/0-Feedback/260825/new` | 97 对。ECC 兜底：`22.jpeg` `40.jpeg` `50.jpeg` |
