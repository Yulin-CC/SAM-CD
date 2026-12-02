"""
# @Author: Algorithm_Assistant
# @Date: 2026-12-01
# @Description: 预标 Step4：SAM 掩膜 + A|B 拼图送 Qwen，只判 fit/wrong。产出单个 grades.json。
# @Command: DATA=... python qwen_prelabel_grade.py --dataset $DATA
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

MIN_AREA = 32
STITCH_GAP = 8
MASK_COLOR = (0, 0, 255)
PROMPT_VERSION = "2026-12-01-v2"
DEFAULT_TASK = (
    "筛误检：前后存在与建筑物相关的真实变化则保留；"
    "新建、拆除、扩建、明显改建都算变化。"
)
SYSTEM = "只输出一个 JSON 对象，不要 markdown。reason 用一句话，不超过 40 字。"
PROMPT_TMPL = (
    "左图前时相，右图后时相，已对齐。红色轮廓为算法给出的变化掩膜；"
    "红线与淡红填充只是标记，不是地物本色。"
    "你的任务：判断红框区域是否【建筑物相关的真实变化】，用于筛掉明显误检。"
    "以下算真实变化（grade=fit）：新建房屋/厂房、拆除、扩建、加层、"
    "屋顶或主体轮廓明显改建；变化可以只在后时相或只在前后差异处出现。"
    "以下算明显误检（grade=wrong）：前后地物实质未变，仅亮度/季节色差；"
    "纯树影移动；单独车辆；纯配准错位；纯裸地/路面纹理噪点、与建筑无关。"
    "建筑施工中的临时堆料、地基开挖，若围绕同一栋建筑且后时相出现建筑主体，倾向 fit。"
    "掩膜不必像素级精确：只要大致盖住变化主体即可 fit。"
    '只返回 JSON：{{"grade":"fit","reason":"..."}} 或 {{"grade":"wrong","reason":"..."}}。'
    "补充：{task}"
)
MAX_TOKENS = 384

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def _append_smartimage_util(dsh_root: str) -> None:
    for base in (dsh_root, os.environ.get("MODEL_ROOT", "")):
        if not base:
            continue
        util = os.path.join(base, "tools", "0-General", "0-SmartImage", "util")
        if os.path.isdir(util) and util not in sys.path:
            sys.path.insert(0, util)
            return
    repo = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..",
                                         "z-OTHERS", "Algorithm_Assistant", ".cursor"))
    util = os.path.join(repo, "tools", "0-General", "0-SmartImage", "util")
    if os.path.isdir(util):
        sys.path.insert(0, util)


def read_bgr(path: str) -> np.ndarray:
    buf = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return img


def read_gray(path: str) -> np.ndarray:
    buf = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    return img


def stitch(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    if left.shape[0] != right.shape[0]:
        scale = left.shape[0] / float(right.shape[0])
        right = cv2.resize(
            right,
            (max(1, int(round(right.shape[1] * scale))), left.shape[0]),
            interpolation=cv2.INTER_AREA,
        )
    gap = np.full((left.shape[0], STITCH_GAP, 3), 255, np.uint8)
    return np.concatenate([left, gap, right], axis=1)


def paint_mask(bgr: np.ndarray, mask: np.ndarray, color=MASK_COLOR, alpha=0.18) -> np.ndarray:
    vis = bgr.copy()
    region = mask > 0
    if not np.any(region):
        return vis
    blended = vis.copy()
    blended[region] = (
        (1.0 - alpha) * blended[region].astype(np.float32)
        + alpha * np.array(color, dtype=np.float32)
    ).astype(np.uint8)
    vis[:] = blended
    cnts, _ = cv2.findContours(
        region.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
    )
    cv2.drawContours(vis, cnts, -1, color, 2, lineType=cv2.LINE_AA)
    return vis


def pair_full_mask_view(before: np.ndarray, after: np.ndarray, mask: np.ndarray) -> np.ndarray:
    left = paint_mask(before, mask)
    right = paint_mask(after, mask)
    return stitch(left, right)


def mask_px(mask: np.ndarray) -> int:
    return int(np.count_nonzero(mask > 0))


def max_component_area(mask: np.ndarray, min_area: int) -> int:
    binary = (mask > 0).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    best = 0
    for i in range(1, n):
        a = int(stats[i, cv2.CC_STAT_AREA])
        if a >= min_area:
            best = max(best, a)
    return best


def list_pairs(dataset: str):
    a_dir = os.path.join(dataset, "A")
    b_dir = os.path.join(dataset, "B")
    after = {}
    for p in Path(b_dir).iterdir():
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            after[p.stem] = str(p)
    for p in sorted(Path(a_dir).iterdir()):
        if p.is_file() and p.suffix.lower() in IMG_EXTS and p.stem in after:
            yield p.stem, str(p), after[p.stem]


def _img_path(d: str, stem: str) -> str | None:
    for ext in IMG_EXTS:
        p = os.path.join(d, f"{stem}{ext}")
        if os.path.isfile(p):
            return p
    return None


def list_active_mask_jobs(
    dataset: str,
    mask_dir: str,
    active_list: str | None = None,
):
    """只含 SAM 后非零掩膜的成对图（优先 active-stems.txt）。"""
    root = os.path.abspath(dataset)
    stems: list[str] = []
    if active_list and os.path.isfile(active_list):
        with open(active_list, encoding="utf-8") as f:
            stems = [ln.strip() for ln in f if ln.strip()]
    if not stems:
        stems = sorted(p.stem for p in Path(mask_dir).glob("*.png"))
    a_dir = os.path.join(root, "A")
    b_dir = os.path.join(root, "B")
    for stem in stems:
        m_path = os.path.join(mask_dir, f"{stem}.png")
        if not os.path.isfile(m_path):
            continue
        try:
            px = mask_px(read_gray(m_path))
        except OSError:
            continue
        if px <= 0:
            continue
        a_path = _img_path(a_dir, stem)
        b_path = _img_path(b_dir, stem)
        if not a_path or not b_path:
            continue
        yield stem, a_path, b_path, m_path


def parse_grade(raw: str) -> tuple[str, str, bool]:
    """返回 (grade, reason, parsed_ok)。"""
    from vllm_client import extract_json_object

    try:
        data = extract_json_object(raw)
    except Exception as e:
        return "wrong", f"parse_fail:{e}", False
    if not isinstance(data, dict):
        return "wrong", "parse_fail:not_object", False
    grade = str(data.get("grade") or "").strip().lower()
    if grade not in {"fit", "wrong"}:
        return "wrong", str(data.get("reason") or "invalid_grade"), False
    return grade, str(data.get("reason") or ""), True


def qwen_grade_image(client, image_path: str, prompt: str, system: str) -> dict:
    """调 VLM 并解析；解析失败重试一次，仍失败记 fit（待人工）。"""
    raw = client.describe_image(
        image_path, prompt, system=system, max_tokens=MAX_TOKENS, temperature=0,
    )
    grade, reason, ok = parse_grade(raw)
    if ok:
        return {"grade": grade, "reason": reason, "source": "qwen"}
    raw2 = client.describe_image(
        image_path,
        prompt + " reason 不超过 30 字。",
        system=system,
        max_tokens=MAX_TOKENS,
        temperature=0,
    )
    grade2, reason2, ok2 = parse_grade(raw2)
    if ok2:
        return {"grade": grade2, "reason": reason2, "source": "qwen_retry"}
    return {
        "grade": "fit",
        "reason": reason2 or reason,
        "source": "parse_uncertain",
    }


def encode_jpg(bgr: np.ndarray, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        raise RuntimeError("imencode failed")
    buf.tofile(path)


def find_vismask_file(vis_dir: str, stem: str) -> str | None:
    p = Path(vis_dir)
    if not p.is_dir():
        return None
    hit = sorted(p.glob(f"*_{stem}.jpg"))
    if hit:
        return str(hit[0])
    for q in p.glob("*.jpg"):
        if q.stem.endswith(stem) or stem in q.stem:
            return str(q)
    return None


def link_vismask_buckets(root: str, rows: list, vis_rel: str, qwen_rel: str) -> tuple[int, int, int]:
    """按 grades 把 2-tritonsam/vismask 软链到 3-qwen/fit|wrong/。"""
    qwen_dir = os.path.join(root, qwen_rel)
    fit_dir = os.path.join(qwen_dir, "fit")
    wrong_dir = os.path.join(qwen_dir, "wrong")
    vis_dir = os.path.join(root, vis_rel)
    for d in (fit_dir, wrong_dir):
        os.makedirs(d, exist_ok=True)
        for name in os.listdir(d):
            path = os.path.join(d, name)
            if os.path.islink(path) or os.path.isfile(path):
                os.remove(path)
    n_fit = n_wrong = n_miss = 0
    for row in rows:
        if not isinstance(row, dict):
            continue
        stem = row.get("stem")
        grade = str(row.get("grade") or "wrong").lower()
        if not stem:
            continue
        src = find_vismask_file(vis_dir, stem)
        if not src:
            n_miss += 1
            continue
        bucket = fit_dir if grade == "fit" else wrong_dir
        dst = os.path.join(bucket, os.path.basename(src))
        rel_src = os.path.relpath(src, os.path.dirname(dst))
        if os.path.lexists(dst):
            os.remove(dst)
        try:
            os.symlink(rel_src, dst)
        except OSError:
            shutil.copy2(src, dst)
        if grade == "fit":
            n_fit += 1
        else:
            n_wrong += 1
    return n_fit, n_wrong, n_miss


def load_grade_items(path: str) -> dict:
    if not os.path.isfile(path):
        return {}
    try:
        with open(path, encoding="utf-8") as f:
            prev = json.load(f)
    except Exception:
        return {}
    if isinstance(prev, dict) and isinstance(prev.get("items"), list):
        items = prev["items"]
    elif isinstance(prev, list):
        items = prev
    else:
        return {}
    return {
        r["stem"]: r
        for r in items
        if isinstance(r, dict) and r.get("stem")
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="预标 Qwen 定档 fit/wrong")
    p.add_argument("--dataset", required=True, help="数据根（含 A/B）")
    p.add_argument(
        "--masks", default="_work/prelabel/2-tritonsam/label",
        help="相对数据根的 SAM 掩膜目录",
    )
    p.add_argument(
        "--out", default="_work/prelabel/3-qwen/grades.json",
        help="相对数据根的判别文件（单文件）",
    )
    p.add_argument(
        "--vismask", default="_work/prelabel/2-tritonsam/vismask",
        help="相对数据根、供软链的叠图目录",
    )
    p.add_argument(
        "--qwen-dir", default="_work/prelabel/3-qwen",
        help="Step4 根目录（其下 fit/ wrong/ grades.json）",
    )
    p.add_argument("--skip-links", action="store_true", help="不建 fit/wrong 软链")
    p.add_argument("--links-only", action="store_true", help="仅按已有 grades.json 刷新软链")
    p.add_argument("--task", default=DEFAULT_TASK, help="拼进提示词")
    p.add_argument("--min-area", type=int, default=MIN_AREA)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--force", action="store_true")
    p.add_argument("--base-url", default="")
    p.add_argument("--model", default="")
    p.add_argument("--timeout", type=int, default=600)
    p.add_argument("--dsh", default="", help="产线 MODEL_ROOT，找 SmartImage util")
    p.add_argument(
        "--active-list",
        default="_work/prelabel/active-stems.txt",
        help="相对数据根；只对这些 stem 且掩膜非零送 Qwen",
    )
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    root = os.path.abspath(args.dataset)
    mask_dir = args.masks
    if not os.path.isabs(mask_dir):
        mask_dir = os.path.join(root, mask_dir)
    out_path = args.out
    if not os.path.isabs(out_path):
        out_path = os.path.join(root, out_path)
    vis_rel = args.vismask
    qwen_rel = args.qwen_dir
    os.makedirs(os.path.join(root, qwen_rel), exist_ok=True)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    if args.links_only:
        existing = load_grade_items(out_path)
        if not existing:
            print(f"未找到可用 items: {out_path}", file=sys.stderr)
            return 2
        active_path = args.active_list
        if not os.path.isabs(active_path):
            active_path = os.path.join(root, active_path)
        rows = [
            existing[s]
            for s, _, _, _ in list_active_mask_jobs(root, mask_dir, active_path)
            if s in existing
        ]
        if not args.skip_links:
            nf, nw, nm = link_vismask_buckets(root, rows, vis_rel, qwen_rel)
            print(f"软链 fit={nf} wrong={nw} miss={nm} → {os.path.join(root, qwen_rel)}/{{fit,wrong}}/")
        return 0

    dsh = args.dsh or os.environ.get("MODEL_ROOT", "")
    if not dsh:
        if os.path.isdir("/home/caiyulin/1-project/z-OTHERS/Algorithm_Assistant_dsh/.dsh"):
            dsh = "/home/caiyulin/1-project/z-OTHERS/Algorithm_Assistant_dsh/.dsh"
        elif os.path.isdir("/home/yulin/1-project/z-OTHERS/Algorithm_Assistant/.cursor"):
            dsh = "/home/yulin/1-project/z-OTHERS/Algorithm_Assistant/.cursor"
    _append_smartimage_util(dsh)
    sys.path.insert(0, os.path.join(dsh, "server", "util"))
    from describe import _make_client

    client, model_name = _make_client(args.base_url, args.model, args.timeout)
    prompt = PROMPT_TMPL.format(task=args.task.strip())

    active_path = args.active_list
    if not os.path.isabs(active_path):
        active_path = os.path.join(root, active_path)
    n_pairs = sum(1 for _ in list_pairs(root))
    jobs = list(list_active_mask_jobs(root, mask_dir, active_path))
    if args.limit:
        jobs = jobs[: int(args.limit)]

    existing = load_grade_items(out_path) if os.path.isfile(out_path) and not args.force else {}

    pending = []
    for stem, a_path, b_path, m_path in jobs:
        if stem in existing and not args.force:
            continue
        pending.append((stem, a_path, b_path, m_path))

    rows = list(existing.values()) if existing else []

    def one(job):
        stem, a_path, b_path, m_path = job
        t0 = time.time()
        if not os.path.isfile(m_path):
            raise FileNotFoundError(m_path)
        try:
            mask = read_gray(m_path)
            px = mask_px(mask)
            if px == 0:
                raise ValueError("掩膜全零")
            before = read_bgr(a_path)
            after = read_bgr(b_path)
            if before.shape[:2] != after.shape[:2] or before.shape[:2] != mask.shape[:2]:
                raise ValueError("A/B/掩膜尺寸不一致")
            view = pair_full_mask_view(before, after, mask)
            tmp = os.path.join(os.path.dirname(out_path), f".tmp_{stem}.jpg")
            encode_jpg(view, tmp)
            try:
                parsed = qwen_grade_image(client, tmp, prompt, SYSTEM)
            finally:
                try:
                    os.remove(tmp)
                except OSError:
                    pass
            return {
                "stem": stem,
                "grade": parsed["grade"],
                "reason": parsed["reason"],
                "px_mask": px,
                "sec": round(time.time() - t0, 2),
                "source": parsed["source"],
            }
        except Exception as e:
            return {
                "stem": stem, "grade": "wrong", "reason": f"failed:{e}",
                "px_mask": 0, "sec": round(time.time() - t0, 2), "source": "failed",
            }

    if not pending:
        print(f"无需送模型（已有 {len(existing)} 条）→ {out_path}")
        if existing:
            rows = [
                existing[s] for s, _, _, _ in list_active_mask_jobs(root, mask_dir, active_path)
                if s in existing
            ]
    else:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futs = [pool.submit(one, j) for j in pending]
            for fut in tqdm(as_completed(futs), total=len(futs), desc="qwen-fit-wrong"):
                rows.append(fut.result())
        by_stem = {r["stem"]: r for r in rows}
        rows = [by_stem[s] for s, _, _, _ in jobs if s in by_stem]

    meta = {
        "dataset": root,
        "masks": mask_dir,
        "model": model_name,
        "task": args.task,
        "prompt_version": PROMPT_VERSION,
        "min_area": args.min_area,
        "n_pairs": n_pairs,
        "n_active": len(jobs),
        "n": len(rows),
        "fit": sum(1 for r in rows if r.get("grade") == "fit"),
        "wrong": sum(1 for r in rows if r.get("grade") == "wrong"),
    }
    out = {"meta": meta, "items": rows}
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(
        f"完成 fit={meta['fit']} wrong={meta['wrong']} n={meta['n']} → {out_path}",
    )
    if not args.skip_links:
        nf, nw, nm = link_vismask_buckets(root, rows, vis_rel, qwen_rel)
        print(f"软链 fit={nf} wrong={nw} miss={nm} → {os.path.join(root, qwen_rel)}/{{fit,wrong}}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())