"""
# @Author: 算法组 蔡雨霖
# @Date: 2026-08-25
# @Description: 把对齐 ROI 上的 crop 预测贴回 A 全图；读 register/roi.json
# @Command: python 0-Agent-demo/_demo_infer/util/2-pasteback.py --test_dir T --register_dir R --crop_pred_dir C --out_bcd D
"""

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


def imread_unicode(path, flags=cv2.IMREAD_GRAYSCALE):
    buf = np.fromfile(path, dtype=np.uint8)
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, flags)


def imwrite_unicode(path, img):
    ext = os.path.splitext(path)[1].lower() or ".jpg"
    ok, enc = cv2.imencode(ext, img)
    if not ok or enc is None:
        return False
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    enc.tofile(path)
    return True


def find_pred(pred_dir, fname):
    direct = os.path.join(pred_dir, fname)
    if os.path.isfile(direct):
        return direct
    stem = os.path.splitext(fname)[0]
    for suf in (".jpg", ".jpeg", ".png", ".JPG", ".PNG"):
        p = os.path.join(pred_dir, stem + suf)
        if os.path.isfile(p):
            return p
    return None


def paste_one(meta, pred_path, out_path):
    pred = imread_unicode(pred_path, cv2.IMREAD_GRAYSCALE)
    if pred is None:
        return "skip_read"
    h, w = meta["a_hw"]
    if meta.get("fallback") or not meta.get("roi"):
        if pred.shape[:2] != (h, w):
            pred = cv2.resize(pred, (w, h), interpolation=cv2.INTER_NEAREST)
        full = (pred > 127).astype(np.uint8) * 255
    else:
        roi = meta["roi"]
        x, y, cw, ch = int(roi["x"]), int(roi["y"]), int(roi["w"]), int(roi["h"])
        crop = (pred > 127).astype(np.uint8) * 255
        if crop.shape[:2] != (ch, cw):
            crop = cv2.resize(crop, (cw, ch), interpolation=cv2.INTER_NEAREST)
        full = np.zeros((h, w), dtype=np.uint8)
        full[y:y + ch, x:x + cw] = crop
    if imwrite_unicode(out_path, full):
        return "ok"
    return "fail_write"


def load_roi_map(register_dir):
    register_dir = Path(register_dir)
    roi_path = register_dir / "roi.json"
    if roi_path.is_file():
        data = json.loads(roi_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data:
            return data
    meta_dir = register_dir / "warp_meta"
    out = {}
    if meta_dir.is_dir():
        for jp in sorted(meta_dir.glob("*.json")):
            rec = json.loads(jp.read_text(encoding="utf-8"))
            fn = rec.get("file") or jp.name.replace(".json", "")
            out[fn] = rec
    return out


def run(test_dir, register_dir, crop_pred_dir, out_bcd):
    roi_map = load_roi_map(register_dir)
    a_dir = Path(test_dir) / "A"
    os.makedirs(out_bcd, exist_ok=True)
    names = sorted(
        f for f in os.listdir(a_dir)
        if f.lower().endswith((".png", ".jpg", ".jpeg")) and "_register" not in f
    )
    stats = {"ok": 0, "skip_no_pred": 0, "skip_read": 0, "fail_write": 0, "total": len(names)}
    for fname in tqdm(names, desc="pasteback"):
        meta = roi_map.get(fname)
        pred_path = find_pred(crop_pred_dir, fname)
        if meta is None or pred_path is None:
            stats["skip_no_pred"] += 1
            continue
        status = paste_one(meta, pred_path, os.path.join(out_bcd, fname))
        stats[status] = stats.get(status, 0) + 1
    return stats


def parse_args():
    p = argparse.ArgumentParser(description="crop 预测贴回全图")
    p.add_argument("--test_dir", required=True)
    p.add_argument("--register_dir", required=True)
    p.add_argument("--crop_pred_dir", required=True)
    p.add_argument("--out_bcd", required=True)
    return p.parse_args()


if __name__ == "__main__":
    opt = parse_args()
    stats = run(opt.test_dir, opt.register_dir, opt.crop_pred_dir, opt.out_bcd)
    print(
        f"pasteback: {stats['ok']}/{stats['total']} → {opt.out_bcd}  "
        f"缺预测:{stats['skip_no_pred']} 读失败:{stats['skip_read']} 写失败:{stats['fail_write']}"
    )
