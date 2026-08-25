"""
# @Author: 算法组 蔡雨霖
# @Date: 2026-08-25
# @Description: 将 bcd_map 半透明红叠加到 A/B 原图，输出 vismask 可视化
# @Command: python 1-data-process/utils/mask.py --data-dir TEST --pred-dir REPRO/bcd_map --out-dir REPRO/vismask --image-dir A
"""

import argparse
import os
from os.path import join

import cv2
import numpy as np
from tqdm import tqdm

#==============================#
# 接口配置
#==============================#
DATA_DIR = "path/to/test/dir"
IMAGE_DIR = "A"                 # 底图目录：A 或 B
#==============================#
ALPHA = 0.45                    # 叠加透明度（越大越显眼）
HIGHLIGHT_BGR = (0, 0, 255)     # 高亮颜色（BGR），默认红
#==============================#
DRAW_CONTOUR = True
CONTOUR_THICKNESS = 1
#==============================#

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
MASK_EXTS = (".png", ".jpg", ".jpeg", ".PNG", ".JPG", ".JPEG")


def imread_unicode(path, flags=cv2.IMREAD_COLOR):
    buf = np.fromfile(path, dtype=np.uint8)
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, flags)


def imwrite_unicode(path, img):
    ext = os.path.splitext(path)[1].lower() or ".jpg"
    ok, enc = cv2.imencode(ext, img)
    if not ok or enc is None:
        return False
    enc.tofile(path)
    return True


def find_mask(pred_dir, img_name):
    """A 常为 .jpeg，bcd_map 可能是同名 .jpg / .png。"""
    direct = join(pred_dir, img_name)
    if os.path.isfile(direct):
        return direct
    stem, _ = os.path.splitext(img_name)
    for suf in MASK_EXTS:
        p = join(pred_dir, stem + suf)
        if os.path.isfile(p):
            return p
    return None


def overlay_mask(img, mask, alpha=ALPHA, color=HIGHLIGHT_BGR, draw_contour=DRAW_CONTOUR):
    if mask.ndim == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    if mask.shape[:2] != img.shape[:2]:
        mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)

    region = mask > 127
    if not np.any(region):
        return img.copy()

    out = img.astype(np.float32)
    color_arr = np.array(color, dtype=np.float32)
    out[region] = out[region] * (1.0 - alpha) + color_arr * alpha
    out = out.astype(np.uint8)

    if draw_contour:
        cnts, _ = cv2.findContours(region.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, color, CONTOUR_THICKNESS)
    return out


def list_images(data_dir, image_dir):
    src = join(data_dir, image_dir)
    names = [f for f in os.listdir(src) if f.lower().endswith(IMAGE_EXTS)]
    return sorted(names)


def process_one(data_dir, image_dir, fname, pred_dir, out_dir, alpha, color, draw_contour):
    path_img = join(data_dir, image_dir, fname)
    path_msk = find_mask(pred_dir, fname)
    if path_msk is None:
        return "skip_no_mask"

    img = imread_unicode(path_img, cv2.IMREAD_COLOR)
    msk = imread_unicode(path_msk, cv2.IMREAD_GRAYSCALE)
    if img is None or msk is None:
        return "skip_read"

    vis = overlay_mask(img, msk, alpha=alpha, color=color, draw_contour=draw_contour)
    if imwrite_unicode(join(out_dir, fname), vis):
        return "ok"
    return "fail_write"


def run(data_dir, pred_dir, out_dir, image_dir=IMAGE_DIR, alpha=ALPHA, color=HIGHLIGHT_BGR, draw_contour=DRAW_CONTOUR):
    image_dir = image_dir.upper()
    if image_dir not in ("A", "B"):
        raise ValueError(f'image_dir 须为 A 或 B，当前: {image_dir}')
    if not os.path.isdir(join(data_dir, image_dir)):
        raise FileNotFoundError(f"缺少 {image_dir}/: {data_dir}")
    if not os.path.isdir(pred_dir):
        raise FileNotFoundError(f"缺少预测目录: {pred_dir}")

    os.makedirs(out_dir, exist_ok=True)
    names = list_images(data_dir, image_dir)
    stats = {"ok": 0, "skip_no_mask": 0, "skip_read": 0, "fail_write": 0, "total": len(names)}

    for fname in tqdm(names, desc=f"mask → {image_dir}"):
        status = process_one(data_dir, image_dir, fname, pred_dir, out_dir, alpha, color, draw_contour)
        stats[status] = stats.get(status, 0) + 1
    return stats


def parse_args():
    parser = argparse.ArgumentParser(description="将 bcd_map 叠加到 A/B，生成 vismask")
    parser.add_argument("--data-dir", default=DATA_DIR, help="测试集根目录（含 A/ B/）")
    parser.add_argument("--pred-dir", default=None, help="bcd_map 目录")
    parser.add_argument("--out-dir", default=None, help="可视化输出目录")
    parser.add_argument("--image-dir", default=IMAGE_DIR, choices=("A", "B"), help="底图子目录")
    parser.add_argument("--alpha", type=float, default=ALPHA, help="叠加透明度 0~1")
    parser.add_argument("--color", default="0,0,255", help="高亮 BGR，如 0,0,255")
    parser.add_argument("--no-contour", action="store_true", help="不绘制边界")
    return parser.parse_args()


if __name__ == "__main__":
    opt = parse_args()
    color = tuple(int(x.strip()) for x in opt.color.split(","))
    if len(color) != 3:
        raise ValueError("color 须为三个整数，如 0,0,255")

    pred_dir = opt.pred_dir or join(opt.data_dir, "repro", "bcd_map")
    out_dir = opt.out_dir or join(opt.data_dir, "repro", "vismask")
    print(f"数据: {opt.data_dir}")
    print(f"mask: {pred_dir}")
    print(f"底图: {opt.image_dir}/")
    print(f"输出: {out_dir}")

    stats = run(
        opt.data_dir, pred_dir, out_dir,
        image_dir=opt.image_dir, alpha=opt.alpha, color=color,
        draw_contour=not opt.no_contour,
    )
    print(
        f"完成: {stats['ok']}/{stats['total']} → {out_dir}\n"
        f"  无 mask: {stats['skip_no_mask']}, 读取失败: {stats['skip_read']}, 写入失败: {stats['fail_write']}"
    )
