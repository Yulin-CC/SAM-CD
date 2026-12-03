"""
# @Author: Algorithm_Assistant
# @Date: 2026-12-01
# @Description: 预标 A|B 叠图 + 掩膜红轮廓 → _work/prelabel/.../vismask/
# @Command: python prelabel_vismask.py --dataset $DATA --masks ... --out ... --top "..."
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

_UTIL = Path(__file__).resolve().parent
if str(_UTIL) not in sys.path:
    sys.path.insert(0, str(_UTIL))
from prelabel_cc import split_cc_masks  # noqa: E402

import cv2
import numpy as np

CONTOUR_BGR = (0, 0, 255)
THICK = 2
BAR_H = 36
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def imread(path: Path):
    buf = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def imwrite(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower() or ".jpg"
    ok, enc = cv2.imencode(ext, img)
    if not ok:
        raise RuntimeError(f"encode failed: {path}")
    enc.tofile(str(path))


def stem_id_map(vis_dir: Path) -> dict[str, int]:
    m: dict[str, int] = {}
    if not vis_dir.is_dir():
        return m
    for p in vis_dir.glob("*.jpg"):
        mo = re.match(r"^(\d+)_(.+)\.jpg$", p.name, re.I)
        if mo:
            m[mo.group(2)] = int(mo.group(1))
    return m


def draw_contours(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = img.copy()
    if mask.shape[:2] != img.shape[:2]:
        mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    binary = (mask > 0).astype(np.uint8)
    cnts, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, CONTOUR_BGR, THICK)
    return out


def text_bar(w: int, text: str, h: int = BAR_H) -> np.ndarray:
    bar = np.zeros((h, w, 3), dtype=np.uint8)
    scale = 0.55
    thickness = 1
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    x = max(8, (w - tw) // 2)
    y = (h + th) // 2
    cv2.putText(bar, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return bar


def find_image(dir_path: Path, stem: str) -> Path | None:
    for ext in IMG_EXTS:
        p = dir_path / f"{stem}{ext}"
        if p.is_file():
            return p
    return None


def main() -> int:
    p = argparse.ArgumentParser(description="预标叠图 vismask")
    p.add_argument("--dataset", required=True, help="数据根（含 A/B）")
    p.add_argument("--masks", required=True, help="相对数据根的掩膜目录")
    p.add_argument("--out", required=True, help="相对数据根的 vismask 目录")
    p.add_argument("--top", required=True, help="顶栏文案")
    p.add_argument("--ref-vis", default="_work/prelabel/2-tritonsam/vismask", help="沿用 # 序号时参考目录")
    p.add_argument("--per-cc", action="store_true", help="每块连通域单独出图（一图一块）")
    p.add_argument("--min-area", type=int, default=32)
    args = p.parse_args()

    root = Path(os.path.abspath(args.dataset))
    masks = root / args.masks if not os.path.isabs(args.masks) else Path(args.masks)
    out = root / args.out if not os.path.isabs(args.out) else Path(args.out)
    ref = root / args.ref_vis
    ids = stem_id_map(ref)
    a_dir, b_dir = root / "A", root / "B"
    n = nonzero = 0
    mask_files = sorted(masks.glob("*.png"))
    if not mask_files:
        print(f"no masks in {masks}")
        return 1
    for mask_p in mask_files:
        stem = mask_p.stem
        a_path = find_image(a_dir, stem)
        b_path = find_image(b_dir, stem)
        if not a_path or not b_path:
            print(f"skip no A/B {stem}")
            continue
        a = imread(a_path)
        b = imread(b_path)
        mask = cv2.imdecode(np.fromfile(str(mask_p), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if a is None or b is None or mask is None:
            print(f"skip read {stem}")
            continue
        px = int(np.count_nonzero(mask > 0))
        if px == 0:
            print(f"skip zero mask {stem}")
            continue
        seq_base = ids.get(stem, n + 1)
        blocks = split_cc_masks(mask, args.min_area) if args.per_cc else [(1, mask, px)]
        if not blocks:
            print(f"skip no cc>={args.min_area} {stem}")
            continue
        for rid, cc, cpx in blocks:
            pair = np.hstack([draw_contours(a, cc), draw_contours(b, cc)])
            nonzero += 1
            total = mask.shape[0] * mask.shape[1]
            pct = 100.0 * cpx / total if total else 0.0
            suffix = f"__r{rid:02d}" if args.per_cc else ""
            foot = f"#{seq_base} {stem}{suffix} change={cpx}px ({pct:.2f}%)"
            name = f"{seq_base}_{stem}{suffix}.jpg"
            canvas = np.vstack([text_bar(pair.shape[1], args.top), pair, text_bar(pair.shape[1], foot, h=44)])
            imwrite(out / name, canvas)
            n += 1
            print(name, cpx)
    print(f"done {n} nonzero={nonzero} -> {out}")
    return 0 if n else 1


if __name__ == "__main__":
    raise SystemExit(main())