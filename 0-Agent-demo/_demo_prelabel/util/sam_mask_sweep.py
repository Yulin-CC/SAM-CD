"""
# @Author: Algorithm_Assistant
# @Date: 2026-12-03
# @Description: Triton SAM 后小像素清扫：去掉小于阈值的连通域，减轻 Step4 碎斑误检。
# @Command: python sam_mask_sweep.py --dataset <数据根> --masks _work/prelabel/2-tritonsam/label
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

_UTIL = Path(__file__).resolve().parent
if str(_UTIL) not in sys.path:
    sys.path.insert(0, str(_UTIL))
from prelabel_cc import split_cc_masks  # noqa: E402


def imread_gray(path: Path) -> np.ndarray | None:
    buf = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)


def imwrite_png(path: Path, gray: np.ndarray) -> None:
    ok, enc = cv2.imencode(".png", gray)
    if not ok:
        raise RuntimeError(f"encode failed: {path}")
    enc.tofile(str(path))


def sweep_mask(mask: np.ndarray, min_area: int) -> tuple[np.ndarray, int, int, int]:
    """返回清扫后 mask、原 px、后 px、去掉的连通域数。"""
    before = int(np.count_nonzero(mask > 0))
    blocks = split_cc_masks(mask, min_area)
    out = np.zeros_like(mask)
    for _, cc, _ in blocks:
        out[cc > 0] = 255
    after = int(np.count_nonzero(out > 0))
    n_cc_before = cv2.connectedComponents((mask > 0).astype(np.uint8), 8)[0] - 1
    n_cc_after = len(blocks)
    return out, before, after, max(0, n_cc_before - n_cc_after)


def main() -> int:
    p = argparse.ArgumentParser(description="SAM 掩膜小像素/碎连通域清扫")
    p.add_argument("--dataset", required=True, help="数据根")
    p.add_argument(
        "--masks",
        default="_work/prelabel/2-tritonsam/label",
        help="相对数据根的 mask 目录",
    )
    p.add_argument("--min-area", type=int, default=32, help="小于该面积的连通域删除")
    p.add_argument("--csv", default="_work/prelabel/2-tritonsam/sam-mask-sweep.csv")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    root = Path(args.dataset).resolve()
    label_dir = root / args.masks if not Path(args.masks).is_absolute() else Path(args.masks)
    if not label_dir.is_dir():
        print(f"无 mask 目录: {label_dir}", file=sys.stderr)
        return 1

    csv_path = root / args.csv if not Path(args.csv).is_absolute() else Path(args.csv)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    touched = cleared = 0
    for png in sorted(label_dir.glob("*.png")):
        stem = png.stem
        mask = imread_gray(png)
        if mask is None:
            continue
        out, px0, px1, dropped_cc = sweep_mask(mask, args.min_area)
        changed = px0 != px1 or dropped_cc > 0
        if changed:
            touched += 1
        if px1 == 0 and px0 > 0:
            cleared += 1
        if not args.dry_run and changed:
            imwrite_png(png, out)
        rows.append(
            {
                "stem": stem,
                "px_before": px0,
                "px_after": px1,
                "dropped_cc": dropped_cc,
                "cleared": int(px1 == 0 and px0 > 0),
            }
        )

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["stem", "px_before", "px_after", "dropped_cc", "cleared"])
        w.writeheader()
        w.writerows(rows)

    mode = "dry-run" if args.dry_run else "write"
    print(
        f"sam_mask_sweep({mode}) files={len(rows)} touched={touched} "
        f"cleared_to_zero={cleared} min_area={args.min_area} -> {label_dir}"
    )
    print(f"csv -> {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())