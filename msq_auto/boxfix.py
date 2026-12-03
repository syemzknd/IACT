# -*- coding: utf-8 -*-
"""boxfix.py —— 字框体检（基于原图连通块）。

页面模型 page.width/height（如 1500×2988）与原始书影（如 1872×3730）等比，
故 image_px = position * (image_width / page_width)。

判定（每个字框）：
  · 取框外扩一圈，二值化后做连通块；
  · 只保留「有相当比例像素落在框内」的连通块（即这个字本身，排除邻字）；
  · 排除细长界栏线；
  · 若该字的连通块明显越出框（某边越界 > box 尺寸的 25%），判定为 cut（字被切）。
  · 框内没有归属连通块 → empty（空白框/错框）。
只输出问题，不改数据。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import requests
from PIL import Image
from scipy import ndimage

BASE = "http://www.msqonline.com:85"


def load_page_image(book_id, page_num: int, cache_path: Path) -> Image.Image:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists():
        return Image.open(cache_path).convert("L")
    r = requests.get(f"{BASE}/api/bookImages/{book_id}/{page_num}", timeout=90)
    r.raise_for_status()
    cache_path.write_bytes(r.content)
    return Image.open(cache_path).convert("L")


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


STRUCT = np.ones((3, 3), dtype=np.uint8)


def analyze_word(a: np.ndarray, pos, sx: float, sy: float,
                 ink_thr: int = 115, inside_frac: float = 0.30,
                 extend_frac: float = 0.25, min_blob: int = 5) -> dict:
    x0, y0, x1, y1 = pos[0] * sx, pos[1] * sy, pos[2] * sx, pos[3] * sy
    bw, bh = max(1.0, x1 - x0), max(1.0, y1 - y0)
    pad = int(max(6, max(bw, bh) * 0.6))
    rx0 = int(_clamp(x0 - pad, 0, a.shape[1] - 1))
    ry0 = int(_clamp(y0 - pad, 0, a.shape[0] - 1))
    rx1 = int(_clamp(x1 + pad, 1, a.shape[1]))
    ry1 = int(_clamp(y1 + pad, 1, a.shape[0]))
    crop = a[ry0:ry1, rx0:rx1]
    if crop.size == 0:
        return {"kind": "tiny"}
    ink = crop < ink_thr
    # 淡墨/细笔画会让连通块碎成小块：先闭运算把笔画接起来
    ink = ndimage.binary_closing(ink, structure=np.ones((3, 3), dtype=bool))
    lbl, n = ndimage.label(ink, structure=STRUCT)
    bx0, by0, bx1, by1 = x0 - rx0, y0 - ry0, x1 - rx0, y1 - ry0

    blobs = []
    for k in range(1, n + 1):
        ys, xs = np.where(lbl == k)
        if len(xs) < min_blob:
            continue
        w = xs.max() - xs.min() + 1
        h = ys.max() - ys.min() + 1
        # 排除界栏细线：很长很细
        if (h > bh * 2.5 and w <= 4) or (w > bw * 2.5 and h <= 4):
            continue
        inside = int(((xs >= bx0) & (xs < bx1) & (ys >= by0) & (ys < by1)).sum())
        if inside >= inside_frac * len(xs):
            blobs.append((int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())))
    if not blobs:
        return {"kind": "empty", "rect": [round(x0), round(y0), round(x1), round(y1)]}

    ux0 = min(b[0] for b in blobs) + rx0
    uy0 = min(b[1] for b in blobs) + ry0
    ux1 = max(b[2] for b in blobs) + rx0 + 1
    uy1 = max(b[3] for b in blobs) + ry0 + 1
    ext = {
        "left": (x0 - ux0) / bw,
        "right": (ux1 - x1) / bw,
        "top": (y0 - uy0) / bh,
        "bottom": (uy1 - y1) / bh,
    }
    bad = {k: round(v, 2) for k, v in ext.items() if v > extend_frac}
    if bad:
        horiz = {k: v for k, v in bad.items() if k in ("left", "right")}
        kind = "cut_h" if horiz else "merge_v"
        return {"kind": kind, "edges": bad,
                "rect": [round(x0), round(y0), round(x1), round(y1)],
                "ink_rect": [ux0, uy0, ux1, uy1]}
    return {"kind": "ok"}


def missing_global(result: dict, img: Image.Image, ink_thr: int = 115,
                   min_area: int = 500, cov_thr: float = 0.5) -> list[dict]:
    """全页级漏框：找“墨迹连通块覆盖率低”的字（不依赖行结构）。"""
    page = (result or {}).get("page") or {}
    W = float(page.get("width") or 1)
    H = float(page.get("height") or 1)
    sx = img.width / W
    sy = img.height / H
    a = np.asarray(img, dtype=np.uint8)
    if a.ndim == 3:
        a = a.mean(axis=2).astype(np.uint8)
    ink = ndimage.binary_closing(a < ink_thr, structure=np.ones((3, 3), dtype=bool))
    mask = np.zeros_like(ink, dtype=bool)
    sizes = []
    for li, ln in enumerate(page.get("lines") or []):
        for wi, w in enumerate(ln.get("words") or []):
            p = w.get("position") or [0, 0, 0, 0]
            x0 = max(0, int(p[0] * sx)); y0 = max(0, int(p[1] * sy))
            x1 = min(ink.shape[1], int(p[2] * sx)); y1 = min(ink.shape[0], int(p[3] * sy))
            if x1 > x0 and y1 > y0:
                mask[y0:y1, x0:x1] = True
                sizes.append(((p[2] - p[0]) * sx, (p[3] - p[1]) * sy))
    if not sizes:
        return []
    med_w = float(np.median([s[0] for s in sizes]))
    med_h = float(np.median([s[1] for s in sizes]))
    lbl, n = ndimage.label(ink, structure=STRUCT)
    idx = np.arange(1, n + 1)
    areas = ndimage.sum(ink, lbl, idx)
    covered = ndimage.sum(ink & mask, lbl, idx)
    objs = ndimage.find_objects(lbl)
    out = []
    for sl, area, cov in zip(objs, areas, covered / np.maximum(areas, 1)):
        if sl is None or area < min_area:
            continue
        ys, xs = sl
        cw = xs.stop - xs.start
        ch = ys.stop - ys.start
        if cw > ink.shape[1] * 0.5 or ch > ink.shape[0] * 0.5:
            continue
        if ch > 60 and cw < ch * 0.18:
            continue
        if cw > 60 and ch < cw * 0.18:
            continue
        if not (0.4 * med_w <= cw <= 2.2 * med_w and 0.4 * med_h <= ch <= 2.2 * med_h):
            continue
        if cov < cov_thr:
            bb = (xs.start, ys.start, xs.stop, ys.stop)
            out.append({"image_bbox": [int(v) for v in bb],
                        "page_bbox": [round(bb[0] / sx, 1), round(bb[1] / sy, 1),
                                      round(bb[2] / sx, 1), round(bb[3] / sy, 1)],
                        "area": int(area), "covered": round(float(cov), 2)})
    return out


def analyze(result: dict, img: Image.Image) -> dict:
    page = (result or {}).get("page") or {}
    W = float(page.get("width") or 0) or 1.0
    H = float(page.get("height") or 0) or 1.0
    sx = img.width / W
    sy = img.height / H
    a = np.asarray(img, dtype=np.uint8)

    issues = []
    n_words = 0
    for li, ln in enumerate(page.get("lines") or []):
        for w in ln.get("words") or []:
            n_words += 1
            r = analyze_word(a, w.get("position") or [0, 0, 0, 0], sx, sy)
            if r.get("kind") != "ok":
                issues.append({"li": li, "text": w.get("text"),
                               "flag": w.get("wordFlag"), **r})
    kinds = {}
    for it in issues:
        kinds[it["kind"]] = kinds.get(it["kind"], 0) + 1
    return {"nWords": n_words, "nIssues": len(issues), "kinds": kinds,
            "issues": issues, "scale": [round(sx, 4), round(sy, 4)]}


def _covered(bbox, boxes, thr: float = 0.45) -> bool:
    x0, y0, x1, y1 = bbox
    area = max(1.0, (x1 - x0) * (y1 - y0))
    for bx0, by0, bx1, by1 in boxes:
        ix = max(0.0, min(x1, bx1) - max(x0, bx0))
        iy = max(0.0, min(y1, by1) - max(y0, by0))
        if ix * iy >= thr * area:
            return True
    return False


def missing_boxes(result: dict, img: Image.Image, ink_thr: int = 115,
                  min_area_ratio: float = 0.008) -> list[dict]:
    """在一列内找“有明显墨迹、但没有任何字框覆盖”的连通块 → 漏框候选。"""
    page = (result or {}).get("page") or {}
    W = float(page.get("width") or 1)
    H = float(page.get("height") or 1)
    sx = img.width / W
    sy = img.height / H
    a = np.asarray(img, dtype=np.uint8)
    if a.ndim == 3:
        a = a.mean(axis=2).astype(np.uint8)
    out = []
    for li, ln in enumerate(page.get("lines") or []):
        pos = ln.get("position") or [0, 0, 0, 0]
        x0, y0, x1, y1 = pos[0] * sx, pos[1] * sy, pos[2] * sx, pos[3] * sy
        pad = 4
        rx0 = max(0, int(x0) - pad); ry0 = max(0, int(y0) - pad)
        rx1 = min(a.shape[1], int(x1) + pad); ry1 = min(a.shape[0], int(y1) + pad)
        crop = a[ry0:ry1, rx0:rx1]
        if crop.size == 0:
            continue
        ink = ndimage.binary_closing(crop < ink_thr, structure=np.ones((3, 3), dtype=bool))
        lbl, n = ndimage.label(ink, structure=STRUCT)
        # 该列已有字框（图像坐标）
        boxes = []
        for w in ln.get("words") or []:
            p = w.get("position") or [0, 0, 0, 0]
            boxes.append((p[0] * sx, p[1] * sy, p[2] * sx, p[3] * sy))
        line_area = max(1.0, (rx1 - rx0) * (ry1 - ry0))
        for k in range(1, n + 1):
            ys, xs = np.where(lbl == k)
            if len(xs) < line_area * min_area_ratio:
                continue
            cw = xs.max() - xs.min() + 1
            ch = ys.max() - ys.min() + 1
            # 排除界栏/边框细线（细长）
            if ch > (y1 - y0) * 0.20 and cw < (x1 - x0) * 0.15:
                continue
            if cw > (x1 - x0) * 0.80 and ch < (y1 - y0) * 0.10:
                continue
            # 按像素覆盖率判定：连通的墨点大部分落在字框内 → 不是漏框
            covered = 0
            for px, py in zip(xs, ys):
                gx, gy = px + rx0, py + ry0
                for bx0, by0, bx1, by1 in boxes:
                    if bx0 <= gx < bx1 and by0 <= gy < by1:
                        covered += 1
                        break
            if covered / len(xs) < 0.70:
                bb = (xs.min() + rx0, ys.min() + ry0, xs.max() + rx0 + 1, ys.max() + ry0 + 1)
                out.append({"li": li, "image_bbox": [int(v) for v in bb],
                            "page_bbox": [round(bb[0] / sx, 1), round(bb[1] / sy, 1),
                                          round(bb[2] / sx, 1), round(bb[3] / sy, 1)],
                            "area": int(len(xs)), "covered": round(covered / len(xs), 2)})
    return out


def _union(a, b):
    return [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]


def _overlap(a, b) -> bool:
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def undercovered(result: dict, img: Image.Image, ink_thr: int = 115,
                 min_cov: float = 0.70, margin: float = 2.0,
                 min_area_ratio: float = 0.008) -> list[dict]:
    """找“字框没完全包住字”的字，给出保守扩框建议（不越过相邻字间隙）。

    返回 [{li, wi, text, old_pos, new_pos, covered}]，page 坐标。
    """
    page = (result or {}).get("page") or {}
    W = float(page.get("width") or 1)
    H = float(page.get("height") or 1)
    sx = img.width / W
    sy = img.height / H
    a = np.asarray(img, dtype=np.uint8)
    if a.ndim == 3:
        a = a.mean(axis=2).astype(np.uint8)
    out = []
    for li, ln in enumerate(page.get("lines") or []):
        words = ln.get("words") or []
        if not words:
            continue
        pos = ln.get("position") or [0, 0, 0, 0]
        x0, y0, x1, y1 = pos[0] * sx, pos[1] * sy, pos[2] * sx, pos[3] * sy
        pad = 4
        rx0 = max(0, int(x0) - pad); ry0 = max(0, int(y0) - pad)
        rx1 = min(a.shape[1], int(x1) + pad); ry1 = min(a.shape[0], int(y1) + pad)
        crop = a[ry0:ry1, rx0:rx1]
        if crop.size == 0:
            continue
        ink = ndimage.binary_closing(crop < ink_thr, structure=np.ones((3, 3), dtype=bool))
        lbl, n = ndimage.label(ink, structure=STRUCT)
        boxes = []
        for w in words:
            p = w.get("position") or [0, 0, 0, 0]
            boxes.append([p[0] * sx, p[1] * sy, p[2] * sx, p[3] * sy])
        line_area = max(1.0, (rx1 - rx0) * (ry1 - ry0))
        for k in range(1, n + 1):
            ys, xs = np.where(lbl == k)
            if len(xs) < line_area * min_area_ratio:
                continue
            cw = xs.max() - xs.min() + 1
            ch = ys.max() - ys.min() + 1
            if ch > (y1 - y0) * 0.20 and cw < (x1 - x0) * 0.15:
                continue
            if cw > (x1 - x0) * 0.80 and ch < (y1 - y0) * 0.10:
                continue
            # 归属到覆盖该连通块像素最多的字框
            counts = [0] * len(boxes)
            for px, py in zip(xs, ys):
                gx, gy = px + rx0, py + ry0
                for bi, (bx0, by0, bx1, by1) in enumerate(boxes):
                    if bx0 <= gx < bx1 and by0 <= gy < by1:
                        counts[bi] += 1
                        break
            bi = int(np.argmax(counts)) if counts else -1
            if bi < 0 or counts[bi] == 0:
                continue
            cov = counts[bi] / len(xs)
            if cov >= min_cov:
                continue
            old = boxes[bi]
            bh = max(1.0, old[3] - old[1])
            # 连通块明显比字框高 → 多半是上下两字粘连，不是“单字没包住”
            if ch > bh * 1.6:
                continue
            comp = [xs.min() + rx0, ys.min() + ry0, xs.max() + rx0 + 1, ys.max() + ry0 + 1]
            new = _union(old, comp)
            # 转回 page 坐标并留边
            new_p = [new[0] / sx - margin, new[1] / sy - margin,
                     new[2] / sx + margin, new[3] / sy + margin]
            # 上下不越过相邻字框
            for bj, other in enumerate(boxes):
                if bj == bi or not _overlap(new, other):
                    continue
                if other[3] <= old[1]:      # 上一个字
                    new_p[1] = max(new_p[1], other[3] / sy + 0.5)
                elif other[1] >= old[3]:    # 下一个字
                    new_p[3] = min(new_p[3], other[1] / sy - 0.5)
            # 不越出该列
            new_p[0] = max(new_p[0], pos[0]); new_p[2] = min(new_p[2], pos[2])
            new_p[1] = max(new_p[1], pos[1]); new_p[3] = min(new_p[3], pos[3])
            old_p = [old[0] / sx, old[1] / sy, old[2] / sx, old[3] / sy]
            bw_p = max(1.0, old_p[2] - old_p[0])
            # 横向扩幅过大 → 多半是吃掉邻字，跳过
            if (old_p[0] - new_p[0] > 0.30 * bw_p) or (new_p[2] - old_p[2] > 0.30 * bw_p):
                continue
            exp = max(old_p[0] - new_p[0], old_p[1] - new_p[1],
                      new_p[2] - old_p[2], new_p[3] - old_p[3])
            if exp < 3.0:      # 扩幅太小，忽略
                continue
            w = words[bi]
            out.append({"li": li, "wi": bi, "text": w.get("text"),
                        "old_pos": list(w.get("position") or []),
                        "new_pos": [round(v, 1) for v in new_p],
                        "covered": round(cov, 2)})
    return out
