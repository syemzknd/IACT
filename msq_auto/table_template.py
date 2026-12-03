# -*- coding: utf-8 -*-
"""table_template.py —— 图表/年表页模板。

OpenCV 检测横竖表格线 → 切单元格 → 把字框归到单元格 →
给每个字提供行/列上下文，供表格页文字复核。
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np


def estimate_skew(img_rgb: np.ndarray) -> float:
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=120,
                            minLineLength=max(100, gray.shape[1] // 4),
                            maxLineGap=20)
    angles = []
    if lines is not None:
        for l in np.asarray(lines).reshape(-1, 4):
            x1, y1, x2, y2 = l
            dx, dy = x2 - x1, y2 - y1
            if abs(dx) >= abs(dy) and abs(dx) > 0:
                a = np.degrees(np.arctan2(dy, dx))
                if -20 <= a <= 20:
                    angles.append(a)
    return float(np.median(angles)) if angles else 0.0


def deskew(img_rgb: np.ndarray, angle: float):
    if abs(angle) < 0.2:
        return img_rgb, None
    h, w = img_rgb.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    out = cv2.warpAffine(img_rgb, M, (w, h), flags=cv2.INTER_CUBIC,
                         borderMode=cv2.BORDER_REPLICATE)
    return out, M


def detect_grid(img_rgb: np.ndarray, min_ratio: float = 0.25):
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                               cv2.THRESH_BINARY_INV, 15, 10)
    h, w = bw.shape
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(20, w // 30), 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(20, h // 30)))
    hl = cv2.morphologyEx(bw, cv2.MORPH_OPEN, hk)
    vl = cv2.morphologyEx(bw, cv2.MORPH_OPEN, vk)
    hp = hl.sum(axis=1).astype(float); vp = vl.sum(axis=0).astype(float)

    def peaks(proj, ratio):
        if proj.max() <= 0:
            return []
        thr = proj.max() * ratio
        idx = np.where(proj >= thr)[0]
        out = []
        for i in idx:
            if not out or i - out[-1][-1] > 3:
                out.append([int(i)])
            else:
                out[-1].append(int(i))
        return [int(sum(g) / len(g)) for g in out]

    return {"x": peaks(vp, min_ratio), "y": peaks(hp, min_ratio),
            "w": w, "h": h}


def cells(grid):
    xs, ys = grid.get("x") or [], grid.get("y") or []
    out = []
    for r in range(len(ys) - 1):
        for c in range(len(xs) - 1):
            x0, x1, y0, y1 = xs[c], xs[c + 1], ys[r], ys[r + 1]
            if x1 - x0 < 8 or y1 - y0 < 8:
                continue
            out.append({"row": r, "col": c, "bbox": [x0, y0, x1, y1]})
    return out


def assign_words(result: dict, grid: dict, sx: float, sy: float, M=None):
    xs, ys = grid.get("x") or [], grid.get("y") or []
    cs = cells(grid)
    for cell in cs:
        cell["words"] = []
    for line in (result.get("page") or {}).get("lines") or []:
        for w in line.get("words") or []:
            p = w.get("position")
            if not p:
                continue
            cx = (p[0] + p[2]) / 2 * sx; cy = (p[1] + p[3]) / 2 * sy
            if M is not None:
                pt = cv2.transform(np.array([[[cx, cy]]], dtype=np.float32), M)[0][0]
                cx, cy = float(pt[0]), float(pt[1])
            if not xs or not ys:
                continue
            if not (xs[0] <= cx <= xs[-1] and ys[0] <= cy <= ys[-1]):
                continue
            col = max(0, min(len(xs) - 2, np.searchsorted(xs, cx) - 1))
            row = max(0, min(len(ys) - 2, np.searchsorted(ys, cy) - 1))
            for cell in cs:
                if cell["row"] == row and cell["col"] == col:
                    cell["words"].append({"text": w.get("text"), "pos": p,
                                          "score": w.get("score")})
                    break
    return cs


def render_overlay(img_rgb: np.ndarray, grid: dict, cs: list, out_path: Path):
    from PIL import Image, ImageDraw
    im = Image.fromarray(img_rgb).convert("RGB")
    d = ImageDraw.Draw(im, "RGBA")
    for x in grid.get("x") or []:
        d.line([(x, 0), (x, im.height)], fill=(0, 180, 0, 120), width=2)
    for y in grid.get("y") or []:
        d.line([(0, y), (im.width, y)], fill=(0, 180, 0, 120), width=2)
    for i, c in enumerate(cs):
        if not c.get("words"):
            continue
        b = c["bbox"]
        d.text((b[0] + 2, b[1] + 1), f"{c['row']},{c['col']}", fill=(200, 0, 0, 255))
    im.save(out_path)


def _cluster_1d(vals, gap):
    vals = sorted(vals)
    groups = []
    for v in vals:
        if not groups or v - groups[-1][-1] > gap:
            groups.append([v])
        else:
            groups[-1].append(v)
    return [sum(g) / len(g) for g in groups]


def cluster_cells(result: dict):
    """不依赖栏线：按字框中心聚类成行/列，给表格页提供单元格上下文。"""
    words = [w for l in (result.get("page") or {}).get("lines") or []
             for w in (l.get("words") or []) if w.get("position")]
    if not words:
        return {"rows": [], "cols": [], "cells": []}
    mw = float(np.median([w["position"][2] - w["position"][0] for w in words])) or 40
    mh = float(np.median([w["position"][3] - w["position"][1] for w in words])) or 40
    rows = _cluster_1d([(w["position"][1] + w["position"][3]) / 2 for w in words], 0.7 * mh)
    cols = _cluster_1d([(w["position"][0] + w["position"][2]) / 2 for w in words], 0.7 * mw)
    cells = {}
    for w in words:
        cy = (w["position"][1] + w["position"][3]) / 2
        cx = (w["position"][0] + w["position"][2]) / 2
        r = min(range(len(rows)), key=lambda i: abs(rows[i] - cy))
        c = min(range(len(cols)), key=lambda i: abs(cols[i] - cx))
        cells.setdefault((r, c), []).append({"text": w.get("text"),
                                             "pos": w["position"], "score": w.get("score")})
    out = [{"row": r, "col": c, "words": ws} for (r, c), ws in sorted(cells.items())]
    return {"rows": rows, "cols": cols, "cells": out}


def build(cfg, token, pages=None):
    from . import api
    tpl_path = Path(__file__).parent / "data" / "table_templates.json"
    tpls = {}
    if tpl_path.exists():
        try:
            tpls = json.loads(tpl_path.read_text(encoding="utf-8"))
        except Exception:
            tpls = {}
    out = {}
    for page in (pages or []):
        cur = api.read_page(token, cfg["book_id"], page,
                            cfg.get("proofread_id") or 1491)["result"]
        pageobj = cur.get("page") or {}
        img_path = Path(cfg.get("output_dir") or "产出") / "images" / f"page_{page}.jpg"
        if not img_path.exists():
            continue
        from PIL import Image
        im = Image.open(img_path).convert("RGB")
        arr0 = np.asarray(im)
        tpl = tpls.get(str(page), {})
        angle = estimate_skew(arr0)
        arr, M = deskew(arr0, angle)
        grid = detect_grid(arr, float(tpl.get("min_ratio", 0.25)))
        sx = im.width / float(pageobj.get("width") or 1500)
        sy = im.height / float(pageobj.get("height") or 2988)
        cs = assign_words(cur, grid, sx, sy, M)
        ov = Path(cfg.get("output_dir") or "产出") / "overlays" / f"table_page_{page}.png"
        ov.parent.mkdir(parents=True, exist_ok=True)
        render_overlay(arr, grid, cs, ov)
        cl = cluster_cells(cur)
        out[page] = {"template": tpl,
                     "skew_deg": round(angle, 2),
                     "x_lines": len(grid.get("x") or []),
                     "y_lines": len(grid.get("y") or []),
                     "cells": len(cs), "cells_with_words": sum(1 for c in cs if c["words"]),
                     "cluster_rows": len(cl["rows"]), "cluster_cols": len(cl["cols"]),
                     "cluster_cells": len(cl["cells"]),
                     "overlay": str(ov)}
        (Path(cfg.get("output_dir") or "产出") / "reports").mkdir(parents=True, exist_ok=True)
        (Path(cfg.get("output_dir") or "产出") / "reports" / f"table_page_{page}.json").write_text(
            json.dumps({"skew_deg": angle, "grid": grid, "cells": cs,
                        "cluster": cl}, ensure_ascii=False, indent=1), encoding="utf-8")
    return out
