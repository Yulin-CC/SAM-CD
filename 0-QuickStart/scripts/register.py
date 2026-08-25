#!/usr/bin/env python3
"""
# @Author: 算法组 蔡雨霖
# @Date: 2026-08-25
# @Description: 测试集只配准一次：ECC crop_pasteback，结果供多模型推理复用
# @Command: python 0-QuickStart/scripts/register.py --test_dir /path/to/A-B --out_dir /path/to/register
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import yaml
from tqdm import tqdm

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(_SCRIPT_DIR, "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

from utils import register as reg


IMAGE_EXTS = (".png", ".jpg", ".jpeg")


def register_one(task):
    fname, path_a, path_b, out_dir, scales, crop_margin, max_iter = task
    img_a = reg.imread_unicode(path_a)
    img_b = reg.imread_unicode(path_b)
    if img_a is None or img_b is None:
        return {"file": fname, "ok": False, "error": "read_fail"}

    h, w = img_a.shape[:2]
    h_b, w_b = img_b.shape[:2]
    motion = reg.motion_type(reg.DEFAULT_MOTION)
    W, info = reg.register_pair(
        img_a, img_b, motion, True, scales, None, None, max_iter=max_iter,
    )

    rec = {
        "file": fname,
        "ok": True,
        "a_hw": [int(h), int(w)],
        "b_hw": [int(h_b), int(w_b)],
        "fallback": W is None,
        "ecc_correlation": info.get("ecc_correlation"),
        "ncc": info.get("ncc"),
        "orb_init": info.get("orb_init"),
        "roi": None,
        "crop_hw": None,
        "infer_path": None,
    }

    out = Path(out_dir)
    stem = Path(fname).stem
    if W is None:
        rec["error"] = info.get("error") or info.get("reject") or "no_transform"
        reg.imwrite_unicode(str(out / "register_B" / fname), img_b)
        with open(out / "warp_meta" / f"{stem}.json", "w", encoding="utf-8") as f:
            json.dump(rec, f, ensure_ascii=False, indent=2)
        return rec

    b_full = cv2.warpAffine(
        img_b, W, (w, h),
        flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    np.save(str(out / "warp_meta" / f"{stem}.npy"), W.astype(np.float32))
    reg.imwrite_unicode(str(out / "register_B" / fname), b_full)

    roi = reg.compute_crop_roi(W, h, w, h_b, w_b, float(crop_margin))
    if roi is None:
        rec["crop_note"] = "no_roi"
        rec["crop_hw"] = [int(h), int(w)]
        rec["infer_path"] = _infer_path(h, w)
        reg.imwrite_unicode(str(out / "A_cropped" / fname), img_a)
        reg.imwrite_unicode(str(out / "B_cropped" / fname), b_full)
    else:
        x, y, cw, ch = roi
        rec["roi"] = {"x": int(x), "y": int(y), "w": int(cw), "h": int(ch)}
        rec["crop_hw"] = [int(ch), int(cw)]
        rec["infer_path"] = _infer_path(ch, cw)
        rec["pad32"] = {
            "h": int((32 - ch % 32) % 32),
            "w": int((32 - cw % 32) % 32),
        }
        rec["tta_unpad_bug"] = (ch <= 512 and cw <= 512 and (rec["pad32"]["h"] or rec["pad32"]["w"]))
        reg.imwrite_unicode(str(out / "A_cropped" / fname), img_a[y:y + ch, x:x + cw])
        reg.imwrite_unicode(str(out / "B_cropped" / fname), b_full[y:y + ch, x:x + cw])

    with open(out / "warp_meta" / f"{stem}.json", "w", encoding="utf-8") as f:
        json.dump(rec, f, ensure_ascii=False, indent=2)
    return rec


def _infer_path(h, w, cs=512):
    if h <= cs and w <= cs:
        return "native_patch"          # 会走 infer_patch 原尺寸，旧 TTA unpad 会炸
    if h <= cs * 2 and w <= cs * 2:
        return "resize_512"
    return "slide_1024"


def summarize(recs, out_dir):
    paths = {}
    tta_risk = []
    for r in recs:
        if not r.get("ok"):
            paths["read_fail"] = paths.get("read_fail", 0) + 1
            continue
        key = r.get("infer_path") or "unknown"
        paths[key] = paths.get(key, 0) + 1
        if r.get("tta_unpad_bug"):
            tta_risk.append(r["file"])
    stats = {
        "n": len(recs),
        "fallback": sum(1 for r in recs if r.get("fallback")),
        "no_roi": sum(1 for r in recs if r.get("ok") and r.get("roi") is None and not r.get("fallback")),
        "infer_path": paths,
        "tta_unpad_bug_files": tta_risk,
    }
    with open(os.path.join(out_dir, "register_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    return stats


def parse_args():
    p = argparse.ArgumentParser(description="测试集只配准一次（crop_pasteback）")
    p.add_argument("--test_dir", required=True, help="含 A/ B/ 的测试集目录")
    p.add_argument("--out_dir", default=None, help="输出目录，默认 test_dir/register")
    p.add_argument("--config", default=os.path.join(PROJECT_ROOT, "config", "default.yaml"))
    p.add_argument("--workers", type=int, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    reg_cfg = (cfg.get("predict", {}) or {}).get("register", {}) or {}
    scales = [float(x) for x in reg_cfg.get("scales", reg.DEFAULT_SCALES)]
    max_iter = int(reg_cfg.get("max_iter", 500))
    workers = int(args.workers if args.workers is not None else reg_cfg.get("workers", 4))
    crop_margin = reg.DEFAULT_CROP_MARGIN

    test_dir = Path(args.test_dir)
    out_dir = Path(args.out_dir) if args.out_dir else test_dir / "register"
    img_a_dir = test_dir / "A"
    img_b_dir = test_dir / "B"
    for sub in ("register_B", "A_cropped", "B_cropped", "warp_meta"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    names = sorted(
        f for f in os.listdir(img_a_dir)
        if f.lower().endswith(IMAGE_EXTS) and "_register" not in f
    )
    print(f"test_dir: {test_dir}")
    print(f"out_dir:  {out_dir}")
    print(f"pairs: {len(names)}  workers={workers}  scales={scales}  max_iter={max_iter}")

    tasks = [
        (fn, str(img_a_dir / fn), str(img_b_dir / fn), str(out_dir), scales, crop_margin, max_iter)
        for fn in names
    ]
    recs = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(register_one, t): t[0] for t in tasks}
        for fut in tqdm(as_completed(futs), total=len(futs), desc=f"register x{workers}"):
            recs.append(fut.result())

    recs.sort(key=lambda r: r.get("file", ""))
    stats = summarize(recs, str(out_dir))
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print(f"\n✅ 配准完成（只此一次）→ {out_dir}")
    print("   register_B/  A_cropped/  B_cropped/  warp_meta/")


if __name__ == "__main__":
    main()
