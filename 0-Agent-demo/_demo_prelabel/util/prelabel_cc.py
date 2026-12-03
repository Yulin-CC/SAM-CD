"""掩膜连通域拆分（预标 Qwen / vismask 一图一块）。"""

from __future__ import annotations

import cv2
import numpy as np


def split_cc_masks(mask: np.ndarray, min_area: int = 32) -> list[tuple[int, np.ndarray, int]]:
    """返回 [(region 从 1), 仅该块 mask, px]，按面积从大到小。"""
    binary = (mask > 0).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    h, w = mask.shape[:2]
    raw: list[tuple[int, int]] = []
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area >= min_area:
            raw.append((i, area))
    raw.sort(key=lambda t: t[1], reverse=True)
    out: list[tuple[int, np.ndarray, int]] = []
    for rid, (label_i, area) in enumerate(raw, start=1):
        cc = np.zeros((h, w), dtype=np.uint8)
        cc[labels == label_i] = 255
        out.append((rid, cc, area))
    return out


def region_key(stem: str, region: int) -> str:
    return f"{stem}__r{region:02d}"