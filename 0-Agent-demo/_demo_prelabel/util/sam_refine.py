"""
# @Author: 算法组
# @Date: 2026-12-01
# @Description: 变化掩膜逐连通域 + Triton SAM（借鉴 edge_opt A/B 择优 + GEOLabeling 点解码）：
#   每块 ≥32px 质心 1 前景点；A、B 各 decode 一次（候选仍取 iou_predictions 最高）；
#   与该连通域 IoU 更高的一侧入选；小斑（<SMALL_CC）不送 SAM；SAM 面积超 MAX_EXPAND×块面积 → 保留 pre。
# @Command: PYTHONUTF8=1 $PY util/sam_refine.py --dataset <root> --masks label-pre --out label-sam
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time

import cv2
import numpy as np

#==============================#
MIN_AREA = 32
MAX_REGIONS = 64
MIN_IOU = 0.1  # 仅 --b-only
SMALL_CC_AREA = 0  # >0 时：小块不修；0=与难例一致，CD 碎点也送 SAM 扩边
MAX_EXPAND_RATIO = 0.0  # SAM/pre 面积比超阈则保留 pre；0=关（难例 96→6305 需关）
#==============================#


def _dsh_root() -> str:
    return os.path.normpath(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
    )


def read_gray(path: str) -> np.ndarray:
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"无法读取掩膜: {path}")
    return img


def read_rgb(path: str) -> np.ndarray:
    data = np.fromfile(path, dtype=np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"无法读取图像: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def write_gray(path: str, mask: np.ndarray) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    ok, enc = cv2.imencode(".png", mask)
    if not ok:
        raise RuntimeError(f"无法编码掩膜: {path}")
    enc.tofile(path)


def pair_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = float(np.count_nonzero((a > 0) & (b > 0)))
    union = float(np.count_nonzero((a > 0) | (b > 0)))
    return 0.0 if union <= 0 else inter / union


def cc_iou(mask_bool: np.ndarray, cc: np.ndarray) -> float:
    return pair_iou(mask_bool.astype(np.uint8) * 255, cc.astype(np.uint8) * 255)


def mask_regions(mask: np.ndarray):
    """连通域 + 质心（与 edge_opt 一致），按面积从大到小，最多 MAX_REGIONS。"""
    binary = (mask > 0).astype(np.uint8)
    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary, connectivity=8,
    )
    h, w = mask.shape[:2]
    regions = []
    for idx in range(1, n_labels):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < MIN_AREA:
            continue
        cx, cy = centroids[idx]
        cx = min(max(int(round(cx)), 0), w - 1)
        cy = min(max(int(round(cy)), 0), h - 1)
        regions.append({
            "cx": cx,
            "cy": cy,
            "area": area,
            "cc": labels == idx,
        })
    regions.sort(key=lambda r: -r["area"])
    return regions[:MAX_REGIONS]


class _SamRefiner:
    def __init__(self, dsh_root: str, url: str = ""):
        util_dir = os.path.join(dsh_root, "server", "util")
        if util_dir not in sys.path:
            sys.path.insert(0, util_dir)
        import sam_client

        self.client = sam_client.TritonSAM(url=url) if url else sam_client.TritonSAM()
        if not self.client.health_check():
            raise RuntimeError(f"SAM 不可用: {self.client.url}")

    def encode(self, bgr_path: str):
        return self.client.encode(read_rgb(bgr_path))


def _decode_side(sam: _SamRefiner, encoded, cx: int, cy: int):
    sam_mask, sam_score, nc = sam.client.decode_prompt_best(
        encoded, extra_points=[((cx, cy), 1)],
    )
    if sam_mask is None:
        return None, 0.0, 0
    binm = np.asarray(sam_mask) > 0
    if not np.any(binm) or not binm[cy, cx]:
        return None, sam_score, nc
    return binm, sam_score, nc


def refine_one(
    sam: _SamRefiner,
    hint_a: str,
    hint_b: str,
    mask: np.ndarray,
    *,
    dual_ab: bool = True,
    small_cc_area: int = SMALL_CC_AREA,
    max_expand_ratio: float = MAX_EXPAND_RATIO,
):
    regions = mask_regions(mask)
    if not regions:
        return np.zeros_like(mask), [], {"a": 0, "b": 0, "keep": 0}

    enc_a = sam.encode(hint_a) if hint_a and os.path.isfile(hint_a) else None
    enc_b = sam.encode(hint_b) if hint_b and os.path.isfile(hint_b) else None
    if enc_a is None and enc_b is None:
        return mask.copy(), [], {"a": 0, "b": 0, "keep": len(regions)}

    out = np.zeros(mask.shape[:2], dtype=np.uint8)
    touched = np.zeros(mask.shape[:2], dtype=bool)
    for reg in regions:
        touched |= reg["cc"]
    # CD 里 <MIN_AREA 的碎点原样保留，不「扫没」
    tiny = (mask > 0) & ~touched
    out[tiny] = 255
    detail = []
    wins = {"a": 0, "b": 0, "keep": 0}
    for i, reg in enumerate(regions):
        cx, cy = reg["cx"], reg["cy"]
        cc = reg["cc"]
        if small_cc_area > 0 and reg["area"] < small_cc_area:
            out[cc] = 255
            wins["keep"] += 1
            detail.append({
                "i": i, "area": reg["area"], "cands": 0, "sam_score": 0.0,
                "cc_iou": 0.0, "take": "small", "side": "-",
            })
            continue
        opts = []
        if dual_ab and enc_a is not None:
            bin_a, sc_a, nc_a = _decode_side(sam, enc_a, cx, cy)
            if bin_a is not None:
                opts.append(("A", cc_iou(bin_a, cc), bin_a, sc_a, nc_a))
        if enc_b is not None:
            bin_b, sc_b, nc_b = _decode_side(sam, enc_b, cx, cy)
            if bin_b is not None:
                opts.append(("B", cc_iou(bin_b, cc), bin_b, sc_b, nc_b))
        if not dual_ab and enc_a is not None and enc_b is None:
            bin_a, sc_a, nc_a = _decode_side(sam, enc_a, cx, cy)
            if bin_a is not None:
                opts.append(("A", cc_iou(bin_a, cc), bin_a, sc_a, nc_a))

        if not opts:
            out[cc] = 255
            wins["keep"] += 1
            detail.append({
                "i": i, "area": reg["area"], "cands": 0, "sam_score": 0.0,
                "cc_iou": 0.0, "take": "keep", "side": "-",
            })
            continue

        opts.sort(key=lambda x: (-x[1], -x[3]))
        side, best_iou, binm, sam_score, nc = opts[0]
        if not dual_ab and best_iou < MIN_IOU:
            out[cc] = 255
            wins["keep"] += 1
            detail.append({
                "i": i, "area": reg["area"], "cands": nc, "sam_score": round(sam_score, 4),
                "cc_iou": round(best_iou, 4), "take": "keep", "side": side,
            })
            continue
        sam_px = int(np.count_nonzero(binm))
        if max_expand_ratio > 0 and sam_px > max_expand_ratio * reg["area"]:
            out[cc] = 255
            wins["keep"] += 1
            detail.append({
                "i": i, "area": reg["area"], "cands": nc, "sam_score": round(sam_score, 4),
                "cc_iou": round(best_iou, 4), "take": "cap", "side": side,
            })
            continue
        out |= (binm.astype(np.uint8) * 255)
        if side == "A":
            wins["a"] += 1
        else:
            wins["b"] += 1
        detail.append({
            "i": i, "area": reg["area"], "cands": nc, "sam_score": round(sam_score, 4),
            "cc_iou": round(best_iou, 4), "take": "sam", "side": side,
        })
    return out, detail, wins


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Triton SAM 质心点修边（整图 OR）")
    p.add_argument("--dataset", required=True)
    p.add_argument("--masks", default="label-pre")
    p.add_argument("--out", default="label-sam")
    p.add_argument("--hint-a", default="A", help="A 期目录")
    p.add_argument("--hint-b", default="B", help="B 期目录")
    p.add_argument(
        "--ab", dest="dual_ab", action="store_true", default=True,
        help="A/B 各解一次，按与 CD 小块 IoU 择优（默认开）",
    )
    p.add_argument(
        "--b-only", dest="dual_ab", action="store_false",
        help="仅 B 图（旧行为，易吃进同质大区域）",
    )
    p.add_argument("--dsh", default="")
    p.add_argument("--url", default="")
    p.add_argument("--force", action="store_true")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--csv", default="")
    p.add_argument(
        "--small-cc", type=int, default=SMALL_CC_AREA,
        help=f"小于该面积的连通域不送 SAM，保留 pre（0=关，默认 {SMALL_CC_AREA}）",
    )
    p.add_argument(
        "--max-expand", type=float, default=MAX_EXPAND_RATIO,
        help=f"SAM/pre 块面积比超阈则保留 pre（0=关，默认 {MAX_EXPAND_RATIO}）",
    )
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    dsh = args.dsh or _dsh_root()
    root = os.path.abspath(args.dataset)
    src_dir = os.path.join(root, args.masks)
    out_dir = os.path.join(root, args.out)
    hint_a_dir = os.path.join(root, args.hint_a)
    hint_b_dir = os.path.join(root, args.hint_b)
    if not os.path.isdir(src_dir):
        raise SystemExit(f"找不到原掩膜目录: {src_dir}")
    os.makedirs(out_dir, exist_ok=True)

    names = sorted(f for f in os.listdir(src_dir) if f.lower().endswith(".png"))
    if args.limit:
        names = names[: int(args.limit)]
    print(f"入 {src_dir}（{len(names)} 张）→ 出 {out_dir}")
    mode = "A/B IoU 择优" if args.dual_ab else "仅 B"
    print(f"提示 A={hint_a_dir} B={hint_b_dir}；模式={mode}；"
          f"≥{MIN_AREA}px 质心；小斑<{args.small_cc}px；"
          f"膨胀比≤{args.max_expand or '关'}；整图 OR")

    sam = _SamRefiner(dsh, args.url)
    print(f"SAM 就绪 {sam.client.url}")

    csv_path = args.csv or os.path.join(root, "draft", "sam-refine-stats.csv")
    os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)
    fields = [
        "stem", "regions", "sam", "a_win", "b_win", "keep", "cands",
        "px_pre", "px_sam", "iou", "sec", "note",
    ]
    rows = []
    t_all = time.time()
    n_skip = n_empty = n_sam = n_fail = 0

    for idx, name in enumerate(names, 1):
        stem = os.path.splitext(name)[0]
        dst = os.path.join(out_dir, name)
        if os.path.isfile(dst) and not args.force:
            n_skip += 1
            continue
        t0 = time.time()
        try:
            mask = read_gray(os.path.join(src_dir, name))
            hint_a = os.path.join(hint_a_dir, f"{stem}.jpg")
            hint_b = os.path.join(hint_b_dir, f"{stem}.jpg")
            px_pre = int(np.count_nonzero(mask > 0))
            if px_pre == 0:
                if os.path.isfile(dst):
                    os.remove(dst)
                n_empty += 1
                continue
            has_a = os.path.isfile(hint_a)
            has_b = os.path.isfile(hint_b)
            if not has_a and not has_b:
                write_gray(dst, np.zeros_like(mask))
                rows.append({
                    "stem": stem, "regions": 0, "sam": 0, "a_win": 0, "b_win": 0,
                    "keep": 0, "cands": 0, "px_pre": px_pre, "px_sam": 0, "iou": 0.0,
                    "sec": 0.0, "note": "无 A/B 图",
                })
                n_empty += 1
                continue
            if not mask_regions(mask):
                if os.path.isfile(dst):
                    os.remove(dst)
                rows.append({
                    "stem": stem, "regions": 0, "sam": 0, "a_win": 0, "b_win": 0,
                    "keep": 0, "cands": 0, "px_pre": px_pre, "px_sam": 0, "iou": 0.0,
                    "sec": round(time.time() - t0, 2), "note": "无 ≥32px 连通域",
                })
                n_empty += 1
                continue
            new_mask, detail, wins = refine_one(
                sam, hint_a, hint_b, mask, dual_ab=args.dual_ab,
                small_cc_area=args.small_cc, max_expand_ratio=args.max_expand,
            )
            px_sam = int(np.count_nonzero(new_mask > 0))
            if px_sam == 0:
                if os.path.isfile(dst):
                    os.remove(dst)
                n_empty += 1
                continue
            write_gray(dst, new_mask)
            piou = pair_iou(mask, new_mask)
            n_sam_r = sum(1 for d in detail if d["take"] == "sam")
            n_small = sum(1 for d in detail if d["take"] == "small")
            n_cap = sum(1 for d in detail if d["take"] == "cap")
            rows.append({
                "stem": stem,
                "regions": len(detail),
                "sam": n_sam_r,
                "a_win": wins.get("a", 0),
                "b_win": wins.get("b", 0),
                "keep": wins.get("keep", 0),
                "cands": sum(int(d["cands"]) for d in detail),
                "px_pre": px_pre,
                "px_sam": px_sam,
                "iou": round(piou, 4),
                "sec": round(time.time() - t0, 2),
                "note": "",
            })
            n_sam += 1
            print(f"[{idx}/{len(names)}] {stem} 块 {len(detail)} SAM {n_sam_r} "
                  f"A{wins.get('a',0)}/B{wins.get('b',0)}/留{wins.get('keep',0)} "
                  f"小{n_small} 膨{n_cap} px {px_pre}→{px_sam} IoU {piou:.3f} "
                  f"{time.time() - t0:.1f}s")
        except Exception as e:
            n_fail += 1
            print(f"[{idx}/{len(names)}] {stem} 失败: {e}")
            rows.append({
                "stem": stem, "regions": 0, "sam": 0, "a_win": 0, "b_win": 0,
                "keep": 0, "cands": 0, "px_pre": 0, "px_sam": 0, "iou": 0.0,
                "sec": round(time.time() - t0, 2), "note": f"失败 {e}",
            })

    if rows:
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)

    print("-" * 60)
    print(f"走 SAM {n_sam} 跳过 {n_skip} 无块 {n_empty} 失败 {n_fail} 墙钟 {time.time() - t_all:.1f}s")
    print(f"统计 {csv_path}")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())