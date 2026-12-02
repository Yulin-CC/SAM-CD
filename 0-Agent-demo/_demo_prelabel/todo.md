# _demo_prelabel

- phase: run
- [12-01] 槽建齐；入口 `util/0-step123.sh`；192 已跑通 `cd_sample` Step1–3。
- [12-01] Qwen 提示词 v2（`PROMPT_VERSION=2026-12-01-v2`）：筛误检口径 + 解析重试；`cd_sample` Step4 重跑见票 `tmp/cd_sample/todo.md`。
- [15:08] Step4 `1-qwen-grade.sh` 已试跑 `cd_sample`：fit=1 wrong=9 → `3-qwen/grades.json`（本机 `tmp/cd_sample/_work/prelabel/3-qwen/`）。
- Step4 Qwen：待用户定 `3-qwen/` 落盘后再加 `util/1-qwen-grade.sh`。