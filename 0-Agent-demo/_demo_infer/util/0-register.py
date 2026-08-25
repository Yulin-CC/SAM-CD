"""
# @Author: 算法组 蔡雨霖
# @Date: 2026-08-25
# @Description: 先对齐再推理：ECC 只跑一次，register/ 只留对齐 A/B、register_B、贴回用 roi.json
# @Command: python 0-Agent-demo/_demo_infer/util/0-register.py --test_dir T
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


IMAGE_EXTS = (".png", ".jpg", ".jpeg")
KEEP_DIRS = ("A", "B", "register_B")
DROP_NAMES = (
    "A_cropped", "B_cropped", "infer_ab", "warp_meta",
    "register_stats.json", "B_registered", "test_aligned",
)


def list_images(folder):
    if not folder.is_dir():
        return []
    return sorted(
        p.name for p in folder.iterdir()
        if p.suffix.lower() in IMAGE_EXTS and "_register" not in p.name
    )


def load_roi_map(register_dir):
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
            fn = rec.get("file") or (jp.stem + ".jpeg")
            out[fn] = {
                "file": fn,
                "fallback": bool(rec.get("fallback")),
                "a_hw": rec.get("a_hw"),
                "roi": rec.get("roi"),
            }
    return out


def write_roi_json(register_dir, roi_map):
    path = register_dir / "roi.json"
    path.write_text(json.dumps(roi_map, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def copy_file(src, dst):
    src, dst = Path(src), Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        if dst.resolve() == src.resolve():
            return
        dst.unlink()
    shutil.copy2(src, dst)


def _take_dir(src, dst):
    if not src.is_dir():
        dst.mkdir(parents=True, exist_ok=True)
        return
    if not dst.exists():
        src.rename(dst)
        return
    dst.mkdir(parents=True, exist_ok=True)
    for fn in list_images(src):
        copy_file(src / fn, dst / fn)


def materialize_pair(test_dir, register_dir, roi_map):
    src_a, src_b = test_dir / "A", test_dir / "B"
    dst_a, dst_b = register_dir / "A", register_dir / "B"
    _take_dir(register_dir / "A_cropped", dst_a)
    _take_dir(register_dir / "B_cropped", dst_b)
    infer_a = register_dir / "infer_ab" / "A"
    infer_b = register_dir / "infer_ab" / "B"

    names = list_images(src_a)
    n_crop, n_fb = 0, 0
    for fn in names:
        rec = roi_map.get(fn, {})
        fallback = bool(rec.get("fallback"))
        if fallback:
            copy_file(src_a / fn, dst_a / fn)
            copy_file(src_b / fn, dst_b / fn)
            n_fb += 1
            continue
        if not (dst_a / fn).is_file() and (infer_a / fn).is_file():
            copy_file(infer_a / fn, dst_a / fn)
        if not (dst_b / fn).is_file() and (infer_b / fn).is_file():
            copy_file(infer_b / fn, dst_b / fn)
        if not (dst_a / fn).is_file() or not (dst_b / fn).is_file():
            raise FileNotFoundError(f"missing aligned pair: {fn}")
        n_crop += 1
    return len(names), n_crop, n_fb


def drop_extras(register_dir):
    for name in DROP_NAMES:
        p = register_dir / name
        if p.is_dir():
            shutil.rmtree(p)
        elif p.is_file() or p.is_symlink():
            p.unlink()


def is_ready(test_dir, register_dir):
    names = list_images(test_dir / "A")
    if not names:
        return False
    roi_map = load_roi_map(register_dir)
    if len(roi_map) != len(names):
        return False
    for sub in KEEP_DIRS:
        got = list_images(register_dir / sub)
        if set(got) != set(names):
            return False
    return True


def run_ecc(test_dir, register_dir, config, project_root):
    script = project_root / "0-QuickStart" / "scripts" / "register.py"
    cmd = [
        sys.executable, str(script),
        "--test_dir", str(test_dir),
        "--out_dir", str(register_dir),
        "--config", str(config),
    ]
    print("[register] ECC →", register_dir)
    subprocess.run(cmd, cwd=str(project_root), check=True)


def ensure_register(test_dir, register_dir, config, project_root):
    test_dir = Path(test_dir)
    register_dir = Path(register_dir)
    register_dir.mkdir(parents=True, exist_ok=True)
    names = list_images(test_dir / "A")
    if not names:
        raise SystemExit(f"ERROR: no images in {test_dir / 'A'}")

    if is_ready(test_dir, register_dir):
        print(f"[register] ready {len(names)} pairs → {register_dir}")
        return len(names)

    has_crops = (register_dir / "A_cropped").is_dir() or (register_dir / "infer_ab" / "A").is_dir()
    has_reg_b = (register_dir / "register_B").is_dir() and list_images(register_dir / "register_B")
    if not has_crops or not has_reg_b:
        run_ecc(test_dir, register_dir, config, project_root)

    roi_map = load_roi_map(register_dir)
    if len(roi_map) != len(names):
        raise SystemExit(f"ERROR: roi {len(roi_map)} != pairs {len(names)}")
    write_roi_json(register_dir, roi_map)
    n, n_crop, n_fb = materialize_pair(test_dir, register_dir, roi_map)
    drop_extras(register_dir)
    if not is_ready(test_dir, register_dir):
        raise SystemExit("ERROR: slim register/ incomplete")
    print(f"[register] slim {n} (aligned={n_crop}, fallback={n_fb}) → {register_dir}")
    print("           keep: A/  B/  register_B/  roi.json")
    return n


def parse_args():
    demo_dir = Path(__file__).resolve().parents[1]
    project_root = demo_dir.parents[1]
    p = argparse.ArgumentParser(description="对齐一次并精简 register/")
    p.add_argument("--test_dir", required=True)
    p.add_argument("--register_dir", default=None)
    p.add_argument("--config", default=str(demo_dir / "customer" / "infer_noreg.yaml"))
    p.add_argument("--project_root", default=str(project_root))
    return p.parse_args()


if __name__ == "__main__":
    opt = parse_args()
    register_dir = opt.register_dir or str(Path(opt.test_dir) / "register")
    ensure_register(opt.test_dir, register_dir, opt.config, Path(opt.project_root))
