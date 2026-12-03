"""
# @Author: Algorithm_Assistant
# @Date: 2026-12-03
# @Description: Step4 人审后落盘：删未对齐对、按 fit 更新根 json/label、
#   未标好抽到 _work/toclean；可选合并手标 + 正样本 9:1 发布集。
# @Command: python apply_qwen_review.py --dataset <数据根> --phase 1,2,3
# @Command: python apply_qwen_review.py --dataset <数据根> --phase 4,5
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

_UTIL = Path(__file__).resolve().parent
sys.path.insert(0, str(_UTIL))
from prelabel_cc import region_key, split_cc_masks  # noqa: E402

IMG_EXTS = [".jpg", ".jpeg", ".png", ".bmp", ".webp"]
MISALIGN_DIR = "未对齐-删图像对"
MANUAL_DIR = "未标好-需要手标"


def log(msg: str) -> None:
    print(msg, flush=True)


def grade_key_from_visname(name: str) -> str:
    m = re.match(r"^\d+_(.+)\.jpg$", name, re.I)
    return m.group(1) if m else Path(name).stem


def keys_in_dir(d: Path) -> set[str]:
    if not d.is_dir():
        return set()
    return {grade_key_from_visname(p.name) for p in d.glob("*.jpg")}


def stem_from_grade_key(gk: str) -> str:
    return gk.split("__r")[0] if "__r" in gk else gk


def stems_from_dir(d: Path) -> set[str]:
    return {stem_from_grade_key(k) for k in keys_in_dir(d)}


@dataclass
class Ctx:
    root: Path

    @property
    def qwen(self) -> Path:
        return self.root / "_work" / "prelabel" / "3-qwen"

    @property
    def sam_mask(self) -> Path:
        return self.root / "_work" / "prelabel" / "2-tritonsam" / "label"

    @property
    def toclean(self) -> Path:
        return self.root / "_work" / "toclean"

    @property
    def publish(self) -> Path:
        return self.root / "_work" / "cd_publish"

    @property
    def report(self) -> Path:
        return self.root / "_work" / "prelabel" / "qwen-review-apply.json"


def find_ab(ctx: Ctx, stem: str) -> tuple[Path, Path] | None:
    for ext in IMG_EXTS:
        a, b = ctx.root / "A" / f"{stem}{ext}", ctx.root / "B" / f"{stem}{ext}"
        if a.is_file() and b.is_file():
            return a, b
    return None


def imread_gray(path: Path) -> np.ndarray | None:
    buf = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)


def imwrite_png(path: Path, gray: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, enc = cv2.imencode(".png", gray)
    if not ok:
        raise RuntimeError(f"encode failed {path}")
    enc.tofile(str(path))


def mask_to_json_shapes(mask: np.ndarray) -> list[dict]:
    cnts, _ = cv2.findContours(
        (mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
    )
    shapes = []
    for cnt in cnts:
        if cv2.contourArea(cnt) < 4:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.005 * peri, True)
        if len(approx) > 200:
            approx = cv2.approxPolyDP(approx, 0.01 * peri, True)
        pts = approx.reshape(-1, 2).astype(float).tolist()
        if len(pts) < 3:
            continue
        shapes.append(
            {
                "label": "change",
                "points": pts,
                "group_id": None,
                "shape_type": "polygon",
                "flags": {},
            }
        )
    return shapes


def write_labelme_json(ctx: Ctx, stem: str, h: int, w: int, shapes: list, json_path: Path) -> None:
    img_name = f"{stem}.jpg"
    for ext in IMG_EXTS:
        if (ctx.root / "A" / f"{stem}{ext}").is_file():
            img_name = f"{stem}{ext}"
            break
    data = {
        "version": "5.0.1",
        "flags": {},
        "shapes": shapes,
        "imagePath": img_name,
        "imageData": None,
        "imageHeight": h,
        "imageWidth": w,
        "change_detection": True,
        "imagePathA": img_name,
        "imagePathB": img_name,
        "maskPath": f"{stem}.png",
    }
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


def build_fit_mask(ctx: Ctx, stem: str, fit_keys: set[str], min_area: int) -> np.ndarray | None:
    mp = ctx.sam_mask / f"{stem}.png"
    if not mp.is_file():
        return None
    full = imread_gray(mp)
    if full is None:
        return None
    blocks = split_cc_masks(full, min_area)
    if not blocks:
        return np.zeros_like(full)
    out = np.zeros_like(full)
    for region, cc, _ in blocks:
        gk = region_key(stem, region) if len(blocks) > 1 else stem
        if gk in fit_keys:
            out[cc > 0] = 255
    return out


def phase1_delete(ctx: Ctx, misalign_stems: set[str]) -> dict:
    removed = []
    for stem in sorted(misalign_stems):
        ab = find_ab(ctx, stem)
        if not ab:
            log(f"  [skip delete, no A/B] {stem}")
            continue
        for p in [ab[0], ab[1], ctx.root / "json" / f"{stem}.json", ctx.root / "label" / f"{stem}.png"]:
            if p.is_file():
                p.unlink()
                removed.append(str(p.relative_to(ctx.root)))
    txt = ctx.root / "train.txt"
    kept: list[str] = []
    if txt.is_file():
        lines = [ln.strip() for ln in txt.read_text(encoding="utf-8").splitlines() if ln.strip()]
        kept = [ln for ln in lines if Path(ln).stem not in misalign_stems]
        txt.write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")
    return {"misalign_stems": sorted(misalign_stems), "removed_files": removed, "train_lines": len(kept)}


def phase2_update(ctx: Ctx, fit_keys: set[str], skip_stems: set[str], min_area: int) -> dict:
    active = ctx.root / "_work" / "prelabel" / "active-stems.txt"
    stems = [ln.strip() for ln in active.read_text(encoding="utf-8").splitlines() if ln.strip()]
    updated = nonzero = cleared = skipped = 0
    for stem in stems:
        if stem in skip_stems:
            skipped += 1
            continue
        ab = find_ab(ctx, stem)
        if not ab:
            continue
        mask = build_fit_mask(ctx, stem, fit_keys, min_area)
        if mask is None:
            continue
        imwrite_png(ctx.root / "label" / f"{stem}.png", mask)
        img = cv2.imdecode(np.fromfile(str(ab[0]), dtype=np.uint8), cv2.IMREAD_COLOR)
        h, w = img.shape[:2]
        if mask.shape[:2] != (h, w):
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
        write_labelme_json(
            ctx, stem, h, w, mask_to_json_shapes(mask), ctx.root / "json" / f"{stem}.json",
        )
        updated += 1
        if np.any(mask > 0):
            nonzero += 1
        else:
            cleared += 1
    return {"updated_stems": updated, "nonzero_label": nonzero, "all_wrong_zero": cleared, "skipped": skipped}


def write_fit_review_label(
    ctx: Ctx, stem: str, fit_keys: set[str], min_area: int, json_path: Path, label_path: Path,
) -> bool:
    """2-tritonsam 掩膜 + 仅 fit 连通域 → json / label。"""
    ab = find_ab(ctx, stem)
    if not ab:
        return False
    mask = build_fit_mask(ctx, stem, fit_keys, min_area)
    if mask is None:
        return False
    img = cv2.imdecode(np.fromfile(str(ab[0]), dtype=np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    if mask.shape[:2] != (h, w):
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    imwrite_png(label_path, mask)
    write_labelme_json(ctx, stem, h, w, mask_to_json_shapes(mask), json_path)
    return True


def phase3_toclean(ctx: Ctx, manual_stems: set[str], fit_keys: set[str], min_area: int) -> dict:
    for sub in ("A", "B", "json", "label"):
        (ctx.toclean / sub).mkdir(parents=True, exist_ok=True)
    copied = []
    for stem in sorted(manual_stems):
        ab = find_ab(ctx, stem)
        if not ab:
            continue
        for src in ab:
            shutil.copy2(src, ctx.toclean / src.parent.name / src.name)
        ok = write_fit_review_label(
            ctx, stem, fit_keys, min_area,
            ctx.toclean / "json" / f"{stem}.json",
            ctx.toclean / "label" / f"{stem}.png",
        )
        if not ok:
            log(f"  [skip toclean no SAM mask] {stem}")
            continue
        copied.append(stem)
    readme = ctx.toclean / "README.md"
    readme.write_text(
        "# 待手标\n\n"
        f"- **{len(copied)}** 对，来自 `3-qwen/{MANUAL_DIR}`。\n"
        "- 起点：`2-tritonsam` SAM 掩膜 + 已审 `fit/` 连通域（`wrong` 已去掉）；在 `json/`、`label/` 上改。\n"
        "- 确认后在数据根执行 `--phase 4,5`（见 `0-Agent-demo/SKILL.md` §6.1）。\n"
        f"- 生成：{datetime.now().isoformat(timespec='seconds')}\n",
        encoding="utf-8",
    )
    return {"toclean_stems": copied, "readme": "README.md"}


def phase4_merge(ctx: Ctx) -> dict:
    """手标结果并回根；不再用 fit 自动覆盖这些 stem。"""
    merged = 0
    for jp in sorted((ctx.toclean / "json").glob("*.json")):
        stem = jp.stem
        shutil.copy2(jp, ctx.root / "json" / f"{stem}.json")
        lp = ctx.toclean / "label" / f"{stem}.png"
        if lp.is_file():
            shutil.copy2(lp, ctx.root / "label" / f"{stem}.png")
        merged += 1
    return {"merged_json": merged}


def find_organize_tools() -> tuple[Path | None, Path | None]:
    for base in (
        Path(os.environ["AA_REPO"]) if os.environ.get("AA_REPO") else None,
        Path(r"D:\1-project\z-OTHERS\Algorithm_Assistant"),
        Path("/home/yulin/1-project/z-OTHERS/Algorithm_Assistant"),
    ):
        if not base or not base.is_dir():
            continue
        conv = base / ".cursor" / "tools" / "1-DataEngine" / "0-Data-Organize" / "util" / "convert_json2mask.py"
        split_py = base / ".cursor" / "tools" / "1-DataEngine" / "0-Data-Organize" / "util" / "split.py"
        if conv.is_file() and split_py.is_file():
            return conv, split_py
    samcd = _UTIL.parents[2]
    if not (samcd / "1-data-process").is_dir() and _UTIL.parents[3].is_dir():
        samcd = _UTIL.parents[3]
    j2l = samcd / "1-data-process" / "utils" / "2-json2label.py"
    div = samcd / "1-data-process" / "utils" / "4-dataSet_division.py"
    if j2l.is_file():
        return j2l, div if div.is_file() else None
    return None, None


def phase5_publish(ctx: Ctx, split_ratio: float, seed: int) -> dict:
    stems = []
    for p in sorted((ctx.root / "label").glob("*.png")):
        m = imread_gray(p)
        if m is not None and np.any(m > 0) and find_ab(ctx, p.stem):
            stems.append(p.stem)
    pub = ctx.publish
    for sub in ("A", "B", "json", "label"):
        d = pub / sub
        if d.is_dir():
            shutil.rmtree(d)
        d.mkdir(parents=True)
    for stem in stems:
        ab = find_ab(ctx, stem)
        assert ab
        for src in ab:
            shutil.copy2(src, pub / src.parent.name / src.name)
        shutil.copy2(ctx.root / "json" / f"{stem}.json", pub / "json" / f"{stem}.json")
        shutil.copy2(ctx.root / "label" / f"{stem}.png", pub / "label" / f"{stem}.png")
    conv, split_py = find_organize_tools()
    if conv is None:
        raise SystemExit("未找到 convert_json2mask 或 2-json2label.py")
    if conv.name == "convert_json2mask.py" and split_py:
        subprocess.run([sys.executable, str(conv), "--dataset", str(pub)], check=True)
        subprocess.run(
            [
                sys.executable, str(split_py),
                "--dataset", str(pub), "--layout", "cd", "--mode", "txt",
                "--split-ratio", str(split_ratio), "--seed", str(seed),
            ],
            check=True,
        )
    else:
        subprocess.run([sys.executable, str(conv), "--path", str(pub)], check=True)
        if split_py:
            subprocess.run(
                [sys.executable, str(split_py), "--path", str(pub), "--split", str(split_ratio)],
                check=True,
            )
    ntr = len((pub / "train.txt").read_text(encoding="utf-8").splitlines()) if (pub / "train.txt").is_file() else 0
    nva = len((pub / "val.txt").read_text(encoding="utf-8").splitlines()) if (pub / "val.txt").is_file() else 0
    return {"publish_pos_stems": len(stems), "train_txt": ntr, "val_txt": nva, "dir": "_work/cd_publish"}


def main() -> int:
    p = argparse.ArgumentParser(description="Step4 人审落盘")
    p.add_argument("--dataset", required=True, help="数据根（含 A/B）")
    p.add_argument("--phase", default="1,2,3", help="1删对 2更json 3抽toclean 4并手标 5发布9:1")
    p.add_argument("--min-area", type=int, default=32)
    p.add_argument("--split-ratio", type=float, default=0.9)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    ctx = Ctx(root=Path(args.dataset).resolve())
    phases = {x.strip() for x in args.phase.split(",") if x.strip()}

    qfit = ctx.qwen / "fit"
    misalign_stems = stems_from_dir(ctx.qwen / MISALIGN_DIR)
    manual_stems = stems_from_dir(ctx.qwen / MANUAL_DIR)
    fit_keys = keys_in_dir(qfit)
    skip_stems = misalign_stems | manual_stems

    report = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "dataset": str(ctx.root),
        "fit_regions": len(fit_keys),
        "misalign_stems_n": len(misalign_stems),
        "manual_stems_n": len(manual_stems),
    }

    if "1" in phases:
        log("=== phase1 删除未对齐图像对 ===")
        report["phase1"] = phase1_delete(ctx, misalign_stems)
    if "2" in phases:
        log("=== phase2 按 fit 更新根 json/label ===")
        report["phase2"] = phase2_update(ctx, fit_keys, skip_stems, args.min_area)
    if "3" in phases:
        log("=== phase3 未标好 → _work/toclean（SAM+fit 起点）===")
        report["phase3"] = phase3_toclean(ctx, manual_stems, fit_keys, args.min_area)
    if "4" in phases:
        log("=== phase4 合并 toclean json/label 回根 ===")
        report["phase4"] = phase4_merge(ctx)
    if "5" in phases:
        log("=== phase5 正样本发布集 9:1 ===")
        report["phase5"] = phase5_publish(ctx, args.split_ratio, args.seed)

    ctx.report.parent.mkdir(parents=True, exist_ok=True)
    ctx.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    log(f"报告 → {ctx.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())