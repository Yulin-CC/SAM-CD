"""
# @Author: 算法组 蔡雨霖
# @Date: 2026-08-26
# @Description: 将推理产出的二值变化 mask 转为 CD 规范 Labelme JSON，写入 json/ 供人工矫正。
# @Command: python 1-data-process/utils/0-autolabel.py --Path /path/to/dataset --pred-dir /path/to/bcd_map
"""

import argparse
import json
import os

import cv2
import numpy as np
from tqdm import tqdm

#==============================#
# 接口配置
#==============================#
DATA_DIR = "/path/to/dataset"
PRED_DIR = ""                 # 推理 bcd_map 目录；空则读 dataset/label
LABEL_NAME = "change"         # JSON 中 shape 的 label
OVERWRITE = False             # 是否覆盖已有 json
POLY_APPROX_EPS_RATIO = 0.005
#==============================#

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".PNG", ".JPG", ".JPEG")


def stem_map(folder: str) -> dict[str, str]:
    """stem -> filename。"""
    out = {}
    if not os.path.isdir(folder):
        return out
    for fn in os.listdir(folder):
        stem, ext = os.path.splitext(fn)
        if ext in IMAGE_EXTS:
            out[stem] = fn
    return out


def mask_to_polygons(mask: np.ndarray, label: str) -> list:
    """从二值 mask 提取 polygon，返回 Labelme shapes。"""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    shapes = []
    for cnt in contours:
        if cv2.contourArea(cnt) < 4:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, POLY_APPROX_EPS_RATIO * peri, True)
        if len(approx) > 200:
            approx = cv2.approxPolyDP(approx, POLY_APPROX_EPS_RATIO * peri * 2, True)
        pts = approx.reshape(-1, 2).astype(np.float64).tolist()
        if len(pts) < 3:
            continue
        shapes.append({
            "label": label,
            "points": pts,
            "group_id": None,
            "shape_type": "polygon",
            "flags": {},
        })
    return shapes


def build_json(shapes: list, h: int, w: int, a_name: str, b_name: str) -> dict:
    """构造 CD 规范 Labelme JSON（imageHeight / imageWidth / shapes 为必需字段）。"""
    stem = os.path.splitext(a_name)[0]
    return {
        "version": "5.0.1",
        "flags": {},
        "shapes": shapes,
        "imagePath": a_name,
        "imageData": None,
        "imageHeight": h,
        "imageWidth": w,
        "change_detection": True,
        "imagePathA": a_name,
        "imagePathB": b_name,
        "maskPath": stem + ".png",
    }


def resolve_pred_dir(data_dir: str, pred_dir: str) -> str:
    """优先用推理 bcd_map；否则回退到 dataset/label。"""
    if pred_dir:
        return pred_dir
    fallback = os.path.join(data_dir, "label")
    if os.path.isdir(fallback):
        return fallback
    return pred_dir


def masks_to_json(data_dir: str, pred_dir: str, label_name: str, overwrite: bool) -> dict:
    """bcd_map / label mask → dataset/json。"""
    a_map = stem_map(os.path.join(data_dir, "A"))
    b_map = stem_map(os.path.join(data_dir, "B"))
    json_dir = os.path.join(data_dir, "json")
    os.makedirs(json_dir, exist_ok=True)

    mask_files = sorted(
        f for f in os.listdir(pred_dir)
        if os.path.splitext(f)[1] in IMAGE_EXTS
    )
    if not mask_files:
        print(f"  未发现 mask 文件：{pred_dir}")
        return {"total": 0, "ok": 0, "skip": 0, "n_shapes": 0}

    ok = skip = n_shapes = 0
    for fname in tqdm(mask_files, desc="  mask → JSON"):
        stem = os.path.splitext(fname)[0]
        json_path = os.path.join(json_dir, stem + ".json")
        if os.path.isfile(json_path) and not overwrite:
            skip += 1
            continue

        mask = cv2.imread(os.path.join(pred_dir, fname), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            print(f"  [跳过] 无法读取: {fname}")
            continue
        _, binary = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
        shapes = mask_to_polygons(binary, label=label_name)
        h, w = binary.shape
        a_name = a_map.get(stem, stem + ".jpg")
        b_name = b_map.get(stem, a_name)
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(build_json(shapes, h, w, a_name, b_name), f, ensure_ascii=False, indent=2)
            f.write("\n")
        ok += 1
        n_shapes += len(shapes)

    return {"total": len(mask_files), "ok": ok, "skip": skip, "n_shapes": n_shapes}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="推理 mask → CD 规范 Labelme JSON")
    parser.add_argument("--Path", "--path", dest="data_dir", default=DATA_DIR, help="数据目录（含 A/ B/）")
    parser.add_argument("--pred-dir", default=PRED_DIR, help="推理 bcd_map 目录；空则读 dataset/label")
    parser.add_argument("--label-name", default=LABEL_NAME, help="shape.label，默认 change")
    parser.add_argument("--overwrite", action="store_true", default=OVERWRITE, help="覆盖已有 json")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    data_dir = args.data_dir
    pred_dir = resolve_pred_dir(data_dir, args.pred_dir)

    print(f"数据目录：{data_dir}")
    print(f"Mask 目录：{pred_dir}")
    print(f"Label 名称：{args.label_name}")
    print("-" * 50)

    a_dir = os.path.join(data_dir, "A")
    b_dir = os.path.join(data_dir, "B")
    if not os.path.isdir(a_dir) or not os.path.isdir(b_dir):
        print("  [缺少] 需要 A/ 与 B/，退出。")
        return
    if not pred_dir or not os.path.isdir(pred_dir):
        print(f"  [缺少] 无 mask 目录：{pred_dir}")
        return

    stats = masks_to_json(data_dir, pred_dir, args.label_name, args.overwrite)
    json_dir = os.path.join(data_dir, "json")
    print(f"  写入 {stats['ok']} / {stats['total']} → {json_dir}"
          f"（跳过已有 {stats['skip']}，多边形 {stats['n_shapes']}）")
    print("-" * 50)
    print("完成！")


if __name__ == "__main__":
    main()
