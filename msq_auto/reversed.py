# -*- coding: utf-8 -*-
"""reversed.py —— 反色印刷列（黑底/灰底白字）处理。

思路：反色带内先反色（变成深字浅底），再按列切分、按行切字、送 BiMai 识别。
"""
from __future__ import annotations

import difflib

import numpy as np
from PIL import Image, ImageOps

import cv2


def _binary(crop_inv: np.ndarray) -> np.ndarray:
    """反色后（深字浅底）用 Otsu 取墨迹。"""
    _, b = cv2.threshold(crop_inv, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return b > 0


def find_bands(img: Image.Image, y0: int, y1: int, thr: float = 160.0,
               min_w: int = 30) -> list[tuple[int, int]]:
    """按逐 x 中位亮度找“背景偏暗”的列带（反色列）。"""
    a = np.asarray(img.convert("L"), dtype=np.uint8)
    h, w = a.shape
    y0 = max(0, min(h - 1, y0)); y1 = max(y0 + 1, min(h, y1))
    vals = []
    for x in range(w):
        vals.append(float(np.median(a[y0:y1, x])))
    runs = []
    start = None
    for x, m in enumerate(vals):
        if m < thr:
            if start is None:
                start = x
        else:
            if start is not None and x - start >= min_w:
                runs.append((start, x))
            start = None
    if start is not None and w - start >= min_w:
        runs.append((start, w))
    return runs


def _project_split(crop_inv: np.ndarray, k: int = 2) -> list[tuple[int, int]]:
    """按 x 方向墨迹投影把一条带切成 k 列（找墨迹最少的谷）。"""
    ink = _binary(crop_inv).astype(np.int32)
    proj = ink.sum(axis=0)
    w = len(proj)
    bounds = [0]
    for i in range(1, k):
        lo = int(w * i / k * 0.6); hi = int(w * i / k * 1.4)
        lo = max(1, lo); hi = min(w - 1, hi)
        if hi <= lo:
            bounds.append(int(w * i / k)); continue
        bounds.append(lo + int(np.argmin(proj[lo:hi])))
    bounds.append(w)
    return [(bounds[i], bounds[i + 1]) for i in range(k)]


def _char_bands(crop_inv: np.ndarray) -> list[tuple[int, int]]:
    """按 y 方向墨迹投影切字（深字浅底）。"""
    ink = _binary(crop_inv).astype(np.int32)
    proj = ink.sum(axis=1)
    h = len(proj)
    if h == 0:
        return []
    thr = max(2, int(proj.max() * 0.08))
    above = proj > thr
    bands = []
    start = None
    for y, f in enumerate(above):
        if f and start is None:
            start = y
        elif not f and start is not None:
            if y - start >= 4:
                bands.append((start, y))
            start = None
    if start is not None and h - start >= 4:
        bands.append((start, h))
    return bands


def _parse(raw: str) -> str:
    try:
        from guji_ocr_app.engine import clean_text, parse_single_column
        t = parse_single_column(raw or "")
        if t:
            return t
        return clean_text(raw or "")
    except Exception:
        import re
        m = re.search(r'"column"\s*:\s*"([^"]+)"', raw or "")
        return m.group(1) if m else (raw or "").strip()


def process_band(client, result: dict, img: Image.Image, band: tuple[int, int],
                 y0: int, y1: int) -> dict:
    """处理一条反色带：分列→切字→反色识别→生成 words。"""
    from guji_ocr_app.engine import COLUMN_PROMPT
    page = result["page"]
    s = img.width / float(page["width"])
    x0, x1 = int(band[0]), int(band[1])
    crop = img.crop((x0, y0, x1, y1)).convert("L")
    inv = ImageOps.invert(crop)
    arr = np.asarray(inv)
    cols = _project_split(arr, 1)
    lines = []
    for ci, (cx0, cx1) in enumerate(cols):
        sub = arr[:, cx0:cx1]
        bands = _char_bands(sub)
        if not bands:
            continue
        col_img = inv.crop((cx0, 0, cx1, inv.height))
        rot = col_img.rotate(90, expand=True)
        try:
            raw = client.chat(COLUMN_PROMPT, np.asarray(rot.convert("RGB")))
        except Exception:
            continue
        text = _parse(raw)
        if not text:
            continue
        # 字框：优先用墨迹带；数量与 text 不一致时均分
        if len(bands) != len(text):
            n = len(text)
            ph = inv.height / max(1, n)
            bands = [(int(i * ph), int((i + 1) * ph)) for i in range(n)]
        words = []
        for k, (by0, by1) in enumerate(bands[:len(text)]):
            words.append({
                "position": [round((x0 + cx0) / s, 1), round((y0 + by0) / s, 1),
                             round((x0 + cx1) / s, 1), round((y0 + by1) / s, 1)],
                "text": text[k], "wordFlag": "Big", "wordType": "Common",
                "score": 100, "choices": "", "scores": [],
            })
        if not words:
            continue
        px0 = min(w["position"][0] for w in words); py0 = min(w["position"][1] for w in words)
        px1 = max(w["position"][2] for w in words); py1 = max(w["position"][3] for w in words)
        lines.append({"position": [px0, py0, px1, py1], "words": words,
                      "reversed": True})
    return {"lines": lines, "x0": x0 / s, "x1": x1 / s}


def _cells(segments: list[list[float]]) -> list[tuple[float, float]]:
    """[y0, y1, n] 段 → 等分后的逐字纵向区间（页坐标）。"""
    out = []
    for y0, y1, n in segments:
        h = (y1 - y0) / n
        out.extend((y0 + i * h, y0 + (i + 1) * h) for i in range(n))
    return out


def _new_word(pos, text):
    return {"position": [round(v, 1) for v in pos], "text": text,
            "wordFlag": "Big", "wordType": "Common",
            "score": 100, "choices": "", "scores": []}


def _refresh_line(ln):
    ws = ln.get("words") or []
    if ws:
        ln["position"] = [min(w["position"][0] for w in ws),
                          min(w["position"][1] for w in ws),
                          max(w["position"][2] for w in ws),
                          max(w["position"][3] for w in ws)]


def replace_column(result: dict, x0: float, x1: float,
                   segments: list[list[float]], text: str,
                   y_min: float | None = None, y_max: float | None = None) -> int:
    """按字号分段（每段等分成 n 格）重建一列的字框与文字。

    先删除该列（可选 y 范围内）的旧字框，再加入 len(text) 个新框。
    """
    cells = _cells(segments)
    if len(cells) != len(text):
        raise ValueError(f"格数 {len(cells)} 与文字 {len(text)} 不一致")
    page = result["page"]
    kept = []
    for ln in page.get("lines") or []:
        ws = []
        for w in ln.get("words") or []:
            p = w.get("position") or [0, 0, 0, 0]
            cx, cy = (p[0] + p[2]) / 2, (p[1] + p[3]) / 2
            inside_x = x0 - 6 <= cx <= x1 + 6
            inside_y = (y_min is None or cy >= y_min) and (y_max is None or cy <= y_max)
            if inside_x and inside_y:
                continue
            ws.append(w)
        if ws:
            ln["words"] = ws
            _refresh_line(ln)
            kept.append(ln)
    words = [_new_word((x0, y0, x1, y1), ch) for (y0, y1), ch in zip(cells, text)]
    # 与同列已有行衔接（中间无断档）时合并回一行
    new_top, new_bottom = cells[0][0], cells[-1][1]
    for ln in kept:
        p = ln.get("position") or [0, 0, 0, 0]
        if abs(p[0] - x0) <= 8 and (new_top - p[3] < 25 or p[1] - new_bottom < 25):
            ln["words"] = sorted((ln.get("words") or []) + words,
                                 key=lambda w: w["position"][1])
            _refresh_line(ln)
            break
    else:
        kept.append({"position": [x0, new_top, x1, new_bottom], "words": words})
    page["lines"] = kept
    page["lines"].sort(key=lambda l: -(l.get("position") or [0])[0])
    return len(words)


def prepend_column(result: dict, x0: float, x1: float,
                   segments: list[list[float]], text: str) -> int:
    """在已有列的上方补字框（保留原有字框，文字接在其前）。"""
    cells = _cells(segments)
    if len(cells) != len(text):
        raise ValueError(f"格数 {len(cells)} 与文字 {len(text)} 不一致")
    page = result["page"]
    target = None
    for ln in page.get("lines") or []:
        lx = (ln.get("position") or [0])[0]
        if abs(lx - x0) <= 8:
            target = ln
            break
    if target is None:
        target = {"position": [x0, cells[0][0], x1, cells[-1][1]], "words": []}
        page["lines"].append(target)
    words = [_new_word((x0, y0, x1, y1), ch) for (y0, y1), ch in zip(cells, text)]
    target["words"] = words + (target.get("words") or [])
    _refresh_line(target)
    page["lines"].sort(key=lambda l: -(l.get("position") or [0])[0])
    return len(words)


def patch_texts(result: dict, updates: list[dict]) -> int:
    """按位置就近替换单字文字（不改框）。update: {x0,x1,y,text}。"""
    n = 0
    for u in updates:
        best, bestd = None, None
        for ln in result["page"].get("lines") or []:
            for w in ln.get("words") or []:
                p = w.get("position") or [0, 0, 0, 0]
                cx, cy = (p[0] + p[2]) / 2, (p[1] + p[3]) / 2
                if not (u["x0"] - 6 <= cx <= u["x1"] + 6):
                    continue
                d = abs(cy - u["y"])
                if bestd is None or d < bestd:
                    best, bestd = w, d
        if best is not None and bestd is not None and bestd <= 80:
            best["text"] = u["text"]
            n += 1
    return n


def apply(result: dict, band_info: dict) -> int:
    """删除反色带 x 范围内的旧字，加入新生成的反色列。"""
    page = result["page"]
    x0, x1 = band_info["x0"] - 5, band_info["x1"] + 5
    kept = []
    for ln in page["lines"]:
        ws = [w for w in (ln.get("words") or [])
              if not (x0 <= (w.get("position") or [0])[0] and (w.get("position") or [2])[2] <= x1)]
        if ws:
            ln["words"] = ws
            pos = ln.get("position") or [0, 0, 0, 0]
            ln["position"] = [min(w["position"][0] for w in ws), pos[1],
                              max(w["position"][2] for w in ws), pos[3]]
            kept.append(ln)
    page["lines"] = kept + band_info["lines"]
    page["lines"].sort(key=lambda l: -(l.get("position") or [0])[0])
    return len(band_info["lines"])
