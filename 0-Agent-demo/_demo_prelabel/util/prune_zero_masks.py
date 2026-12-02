"""
# @Description: 去掉 mask 全零的 stem；写 active-stems.txt（每行一个 stem）。
# @Command: python prune_zero_masks.py --root <含 label/ 的目录> --active-list <path>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def mask_px(path: Path) -> int:
    buf = np.fromfile(str(path), dtype=np.uint8)
    mask = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return -1
    return int(np.count_nonzero(mask > 0))


def prune_dir(root: Path, json_sub: str = "json") -> tuple[list[str], int]:
    label_dir = root / "label"
    if not label_dir.is_dir():
        raise SystemExit(f"无 label/: {label_dir}")
    vis_dir = root / "vismask"
    kept: list[str] = []
    dropped = 0
    for png in sorted(label_dir.glob("*.png")):
        stem = png.stem
        px = mask_px(png)
        if px < 0:
            print(f"skip unread {stem}")
            continue
        if px == 0:
            dropped += 1
            png.unlink(missing_ok=True)
            (root / json_sub / f"{stem}.json").unlink(missing_ok=True)
            if vis_dir.is_dir():
                for q in vis_dir.glob(f"*_{stem}.jpg"):
                    q.unlink(missing_ok=True)
            continue
        kept.append(stem)
    return kept, dropped


def main() -> int:
    p = argparse.ArgumentParser(description="prune zero masks")
    p.add_argument("--root", required=True, help="如 1-samcd-v1.5 或 2-tritonsam")
    p.add_argument("--active-list", required=True, help="写出 stem 列表")
    args = p.parse_args()
    root = Path(args.root).resolve()
    out_list = Path(args.active_list).resolve()
    kept, dropped = prune_dir(root)
    out_list.parent.mkdir(parents=True, exist_ok=True)
    out_list.write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")
    print(f"active={len(kept)} dropped_zero={dropped} -> {out_list}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())