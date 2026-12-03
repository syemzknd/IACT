# -*- coding: utf-8 -*-
"""rebuild.py —— 从书影重建整页字框（适用于平台只给“整页大框/表格标记”的图表页）。

目标不是给某一页手写坐标，而是把「书影 → 字框 → 文字 → 自检」做成通用能力：
  1. 二值化后去掉长界栏线，连通块找字，按尺寸/长宽比/墨密度过滤插图线条；
  2. 按列聚字（竖排），再把横排单字行（标题等）识别成行；
  3. 竖直列用 BiMai 整列识别，横排行逐字识别；
  4. 生成平台 page.lines/words，附 isLineEnd；
  5. 渲染 overlay + 自检（漏框/一框多字/重叠/空字），不通过就不保存。
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

from guji_ocr_app.engine import (BIMAI_PROMPT, COLUMN_HINT_PROMPT, COLUMN_PROMPT, clean_cjk,
                                 clean_text, parse_single_column)

_OCR_CJK = re.compile(r"[㐀-鿿豈-﫿〇□]")


def clean_ocr(text: str) -> str:
    """只保留汉字与表示“看不清”的 □，丢掉 JSON/ASCII/标点残片。"""
    return "".join(_OCR_CJK.findall(text or ""))


CHAR_PROMPT = """图中只有一个汉字（古籍刻本字形）。只输出这一个字，繁体，不要解释、不要标点。
看不清就输出 □。"""
NCHAR_PROMPT = """图中是一列竖排汉字，共 {n} 个字。请逐字识别，只输出这 {n} 个繁体字，
不要多也不要少，不要解释、不要标点。看不清的字用 □。"""


# ---------------------------------------------------------------- 图像与字块

@dataclass
class CharBox:
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def w(self) -> int:
        return self.x1 - self.x0

    @property
    def h(self) -> int:
        return self.y1 - self.y0

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2.0

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2.0

    def as_tuple(self):
        return (self.x0, self.y0, self.x1, self.y1)


@dataclass
class Group:
    boxes: list[CharBox]
    orient: str = "v"                 # v=竖列, h=横排
    text: str = ""
    alt: str = ""
    flag: str = "Big"
    note: str = ""

    @property
    def x0(self): return min(b.x0 for b in self.boxes)
    @property
    def y0(self): return min(b.y0 for b in self.boxes)
    @property
    def x1(self): return max(b.x1 for b in self.boxes)
    @property
    def y1(self): return max(b.y1 for b in self.boxes)
    @property
    def cx(self): return (self.x0 + self.x1) / 2.0


def load_gray(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("L"), dtype=np.uint8)


def text_mask(gray: np.ndarray, ink_thr: int = 135,
              rule_len: int | None = None) -> np.ndarray:
    """墨迹掩码，并去掉长横/竖界栏线。

    rule_len 必须明显大于单字笔画长度（大字约 1.5 字身），否则会把「圖」这类
    字的外框当作界栏删掉；默认取页面短边的 8%，且不小于 120px。
    """
    if rule_len is None:
        rule_len = max(120, int(0.08 * min(gray.shape)))
    bw = (gray < ink_thr).astype(np.uint8) * 255
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (rule_len, 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, rule_len))
    rules = cv2.bitwise_or(cv2.morphologyEx(bw, cv2.MORPH_OPEN, hk),
                           cv2.morphologyEx(bw, cv2.MORPH_OPEN, vk))
    return cv2.subtract(bw, rules)


def paper_bbox(gray: np.ndarray, bright_thr: int = 150) -> tuple[int, int, int, int]:
    """纸面区域 = 最大亮连通块的外接框（排除扫描黑边/桌面背景）。"""
    bright = (gray > bright_thr).astype(np.uint8)
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE,
                              np.ones((25, 25), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(bright, 8)
    if n <= 1:
        return (0, 0, gray.shape[1], gray.shape[0])
    i = 1 + int(np.argmax(stats[1:, 4]))
    x, y, w, h, _ = stats[i]
    return (int(x), int(y), int(x + w), int(y + h))


def _thin_rule_positions(counts: np.ndarray, span: int,
                         min_frac: float = 0.10, max_width: int = 16,
                         min_count_frac: float = 0.18) -> list[tuple[int, int]]:
    """在投影里找“细而长”的线条位置：连续高值列宽度 <= max_width。"""
    high = counts > max(3.0, min_frac * span)
    runs = []
    s = None
    for i, v in enumerate(high):
        if v and s is None:
            s = i
        elif not v and s is not None:
            runs.append((s, i))
            s = None
    if s is not None:
        runs.append((s, len(high)))
    out = []
    for a, b in runs:
        if 1 <= b - a <= max_width and int(counts[a:b].max()) >= min_count_frac * span:
            out.append((a, b))
    return out


def frame_bbox(gray: np.ndarray, paper: tuple[int, int, int, int],
               ink_thr: int = 135) -> tuple[int, int, int, int] | None:
    """版面外框 = 细长界栏线（外框/表线）的外接框；找不到返回 None。

    用于把版心/书耳（框外文字）排除在正文标注之外。
    投影法：界栏线是“窄而长”的高值窄条，正文列宽不会只有几像素。
    """
    px0, py0, px1, py1 = paper
    ink = gray < ink_thr
    # 只看纸面中部，避开扫描黑边
    my0 = py0 + int(0.05 * (py1 - py0))
    my1 = py1 - int(0.05 * (py1 - py0))
    mx0 = px0 + int(0.03 * (px1 - px0))
    mx1 = px1 - int(0.03 * (px1 - px0))
    sub = ink[my0:my1, mx0:mx1]
    H, W = sub.shape
    if H < 100 or W < 100:
        return None
    vcounts = sub.sum(axis=0)
    hcounts = sub.sum(axis=1)
    vpos = _thin_rule_positions(vcounts, H)
    hpos = _thin_rule_positions(hcounts, W)
    if len(vpos) < 2 or len(hpos) < 2:
        return None
    x0 = min(a for a, _ in vpos) + mx0
    x1 = max(b for _, b in vpos) + mx0
    y0 = min(a for a, _ in hpos) + my0
    y1 = max(b for _, b in hpos) + my0
    if x1 - x0 < 0.4 * (px1 - px0) or y1 - y0 < 0.4 * (py1 - py0):
        return None
    return (int(x0), int(y0), int(x1), int(y1))


def _components(mask: np.ndarray) -> list[CharBox]:
    ker = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    m = cv2.dilate(mask, ker, iterations=1)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area >= 100 and 10 <= w <= 320 and 10 <= h <= 320:
            out.append(CharBox(int(x), int(y), int(x + w), int(y + h)))
    return out


def _profile_split(mask: np.ndarray, b: CharBox, axis: str,
                   med_w: float, med_h: float) -> list[CharBox]:
    """把粘连的多字块沿 axis 切开：先找投影低谷，找不到再按字数等分。"""
    crop = (mask[b.y0:b.y1, b.x0:b.x1] > 0).astype(np.int32)
    if crop.size == 0:
        return [b]
    span = b.h if axis == "v" else b.w
    med = med_h if axis == "v" else med_w
    n = max(2, int(round(span / (0.95 * med))))
    prof = crop.sum(axis=1) if axis == "v" else crop.sum(axis=0)
    if prof.max() == 0:
        return [b]
    cuts = []
    for i in range(1, n):
        exp = int(len(prof) * i / n)
        half = int(0.22 * len(prof) / n)
        lo = max(2, exp - half)
        hi = min(len(prof) - 2, exp + half)
        if hi <= lo:
            continue
        k = lo + int(np.argmin(prof[lo:hi]))
        if prof[k] <= 0.12 * prof.max():
            cuts.append(k)
    if len(cuts) < n - 1:      # 低谷不可靠：按字数等分兜底
        cuts = [int(round(len(prof) * i / n)) for i in range(1, n)]
    edges = [0] + sorted(set(cuts)) + [len(prof)]
    parts = []
    for a, c in zip(edges[:-1], edges[1:]):
        if c - a < 0.40 * med:
            continue
        if axis == "v":
            parts.append(CharBox(b.x0, b.y0 + a, b.x1, b.y0 + c))
        else:
            parts.append(CharBox(b.x0 + a, b.y0, b.x0 + c, b.y1))
    return parts if len(parts) >= 2 else [b]


def seed_boxes(mask: np.ndarray, comps: list[CharBox], med_w: float, med_h: float,
               frame: tuple[int, int, int, int] | None = None,
               gray: np.ndarray | None = None) -> list[CharBox]:
    """较宽松的“可能是文字”筛选，用来生成干净墨迹掩码（去掉插图/边框/版心）。"""
    kept = []
    for b in comps:
        if b.w > 3.0 * med_w or b.h > 3.0 * med_h:
            continue
        if b.w * b.h < 0.05 * med_w * med_h:
            continue
        # 竖细条多半是界栏残缺；横向细条可能是「一」等字，但超宽的是栏线残余
        if b.h > 2.4 * b.w and b.w < 0.35 * med_w:
            continue
        if b.h < 0.30 * med_h and b.w > 1.8 * med_w:
            continue
        fill = _fill_ratio(mask, b)
        if fill < 0.05 or fill > 0.80:
            continue
        if gray is not None and _bg_median(gray, b) < 105:
            continue
        if gray is not None and _is_seal(gray, b):
            continue
        if frame is not None:
            fx0, _, fx1, _ = frame
            if not (fx0 - 8 <= b.cx <= fx1 + 8):
                continue
        kept.append(b)
    return kept


def mask_from_boxes(mask: np.ndarray, boxes: list[CharBox]) -> np.ndarray:
    """只保留这些字块范围内的墨迹，得到“干净文字掩码”。"""
    out = np.zeros_like(mask)
    h, w = mask.shape
    for b in boxes:
        x0, y0 = max(0, b.x0), max(0, b.y0)
        x1, y1 = min(w, b.x1), min(h, b.y1)
        if x1 > x0 and y1 > y0:
            out[y0:y1, x0:x1] = mask[y0:y1, x0:x1]
    return out


def _split_x_n(mask: np.ndarray, b: CharBox, n: int) -> list[tuple[int, int]]:
    """把列条按 x 等分成 n 列；切点取附近墨迹投影最低处。"""
    if n <= 1:
        return [(b.x0, b.x1)]
    prof = (mask[b.y0:b.y1, b.x0:b.x1] > 0).sum(axis=0)
    w = b.w
    cuts = [0]
    for i in range(1, n):
        exp = int(w * i / n)
        half = max(2, int(0.20 * w / n))
        lo, hi = max(1, exp - half), min(w - 1, exp + half)
        cuts.append(lo + int(np.argmin(prof[lo:hi])))
    cuts.append(w)
    return [(b.x0 + cuts[i], b.x0 + cuts[i + 1]) for i in range(n)
            if cuts[i + 1] - cuts[i] >= 4]


def detect_groups(mask: np.ndarray, med_w: float, med_h: float) -> list[Group]:
    """干净墨迹掩码 → 竖向闭运算成列条 → 条内投影切字 → 横排单字行。

    这是“书影到字框”的主检测器：不依赖单个连通块恰好是一个字，
    因此能处理相邻字粘连、两列小字粘连、表格/图表页。
    """
    kh = max(9, int(1.0 * med_h)) | 1
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                              np.ones((kh, 1), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(closed, 8)
    strips = []
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if a < 0.04 * med_w * med_h:
            continue
        strips.append(CharBox(int(x), int(y), int(x + w), int(y + h)))

    groups: list[Group] = []
    singles: list[CharBox] = []
    for s in strips:
        # 宽扁的条 = 台阶/栏线/插图（真正的多个小字会由种子补回）
        if s.w > 1.8 * med_w and s.h < 0.90 * med_h:
            continue
        # 用“行高≈字宽”估计这条里并排了几列小字
        prof0 = (mask[s.y0:s.y1, s.x0:s.x1] > 0).sum(axis=1)
        b0 = _bands(prof0, s.h, max(2, 0.10 * med_h),
                    max(4, 0.12 * med_h), 120)
        bh = float(np.median([d - c for c, d in b0])) if b0 else med_h
        ncol = max(1, int(round(s.w / max(bh, 0.55 * med_h))))
        ncol = min(ncol, 6)
        for xa, xb in _split_x_n(mask, s, ncol):
            prof = (mask[s.y0:s.y1, xa:xb] > 0).sum(axis=1)
            bands = _bands(prof, s.h, max(2, 0.10 * med_h),
                           max(4, 0.12 * med_h), 150)
            # 超高带：窄条（约一个字宽）里多半是上下粘连的两字；宽条是大字，不切
            fixed = []
            for c, d in bands:
                hgt = d - c
                if hgt > 1.55 * med_h and ((xb - xa) <= 1.25 * med_w or hgt / max(1, xb - xa) >= 1.35):
                    n = max(2, int(round(hgt / (0.88 * med_h))))
                    step = hgt / n
                    fixed.extend((int(c + i * step), int(c + (i + 1) * step))
                                 for i in range(n))
                else:
                    fixed.append((c, d))
            bands = fixed
            boxes = []
            for c, d in bands:
                yy0, yy1 = s.y0 + c, s.y0 + d
                bh = yy1 - yy0
                # 横宽明显超过高的带：小字横排（如茶酒/盥架）或框内多字 → 按 x 再切
                if bh >= 0.35 * med_h and (xb - xa) > 1.2 * bh:
                    prof_x = (mask[yy0:yy1, xa:xb] > 0).sum(axis=0)
                    subs = _bands(prof_x, xb - xa, max(2, 0.06 * med_w),
                                  max(4, 0.28 * bh), 120)
                    if len(subs) >= 2:
                        for u, v in subs:
                            sx0, sx1 = xa + u, xa + v
                            rows = np.where((mask[yy0:yy1, sx0:sx1] > 0).any(axis=1))[0]
                            ty0 = yy0 + int(rows.min()) if len(rows) else yy0
                            ty1 = yy0 + int(rows.max()) + 1 if len(rows) else yy1
                            boxes.append(CharBox(sx0, ty0, sx1, ty1))
                        continue
                tx0, tx1 = _tight_x(mask, yy0, yy1, xa, xb)
                boxes.append(CharBox(tx0, yy0, tx1, yy1))
            if not boxes:
                continue
            boxes.sort(key=lambda b: b.y0)
            runs = [[boxes[0]]]
            for b in boxes[1:]:
                if b.y0 - runs[-1][-1].y1 > 0.55 * med_h:
                    runs.append([b])
                else:
                    runs[-1].append(b)
            for r in runs:
                if len(r) >= 2:
                    groups.append(Group(boxes=r, orient="v"))
                else:
                    singles.append(r[0])

    # 横排单字行（标题等）：纵向大部分重叠、x 相邻、字号相近，>=3 字
    singles.sort(key=lambda b: (b.cy, b.cx))
    rows: list[list[CharBox]] = []
    for b in singles:
        placed = False
        for r in rows:
            def _vo(x):
                vo = max(0, min(x.y1, b.y1) - max(x.y0, b.y0))
                return vo / max(1.0, min(x.h, b.h))
            same_row = any(_vo(x) >= 0.60 and
                           0.70 <= (b.h / max(1.0, x.h)) <= 1.45 for x in r)
            if not same_row:
                continue
            nearest = min(r, key=lambda x: min(abs(b.x0 - x.x1), abs(x.x0 - b.x1)))
            gap = min(abs(b.x0 - nearest.x1), abs(nearest.x0 - b.x1))
            if -0.25 * med_w <= gap <= 1.15 * med_h:
                r.append(b)
                placed = True
                break
        if not placed:
            rows.append([b])
    for r in rows:
        r = sorted(r, key=lambda b: -b.x0)
        if len(r) >= 3:
            groups.append(Group(boxes=r, orient="h"))
        else:
            for b in r:
                groups.append(Group(boxes=[b], orient="v"))
    return groups


def _merge_bands(bands: list[tuple[int, int]], med_h: float
                 ) -> list[tuple[int, int]]:
    """把同一字被笔画缝隙切碎的带合并（如「三」），两整字不会被合并。"""
    out: list[list[int]] = []
    for a, b in bands:
        if out and (b - out[-1][0]) <= 0.85 * med_h and (a - out[-1][1]) <= 0.30 * med_h:
            out[-1][1] = b
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def segment_region(mask: np.ndarray, bbox, med_w: float,
                   med_h: float) -> list[CharBox]:
    """在一个检测到的文字区域内逐字切分（横排按 x、竖排按 y、方块按列数）。"""
    x0, y0, x1, y1 = [int(round(v)) for v in bbox]
    h, w = mask.shape
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    if x1 - x0 < 6 or y1 - y0 < 6:
        return []
    rw, rh = x1 - x0, y1 - y0
    sub = (mask[y0:y1, x0:x1] > 0)
    # 去掉贯穿区域的行/列线（表格框线、页框），避免它们把字缝“填平”
    rowsum = sub.sum(axis=1)
    sub[rowsum > 0.90 * rw, :] = False
    colsum = sub.sum(axis=0)
    sub[:, colsum > 0.90 * rh] = False
    sub_u8 = sub.astype(np.uint8)

    def keep(b: CharBox) -> bool:
        if b.w * b.h < 0.04 * med_w * med_h:
            return False
        if b.w > 1.9 * med_w and b.h < 0.40 * med_h:
            return False        # 宽扁横线（台阶/栏线）
        if b.w > 1.10 * med_w and b.h < 0.15 * med_h:
            return False        # 细横线残段（不是「一」）
        if b.h > 2.2 * med_h and b.w < 0.30 * med_w:
            return False        # 细竖线
        return True

    def tight_x(ya, yb, xa, xb):
        cols = np.where(sub_u8[ya:yb, xa:xb].any(axis=0))[0]
        if len(cols) == 0:
            return xa, xb
        return xa + int(cols.min()), xa + int(cols.max()) + 1

    def y_boxes(xa, xb):
        prof = sub_u8[:, xa:xb].sum(axis=1)
        bands = _bands(prof, rh, max(2, 0.10 * med_h),
                       max(4, 0.12 * med_h), 150, valley=0.05)
        bands = _merge_bands(bands, med_h)
        # 本地字高：只有“数量够多、尺寸合理”的小字带才降 local_h；
        # 否则会被碎片带（笔画残段、污渍）带偏，把整字竖切成两半。
        bh_list = [d - c for c, d in bands]
        local_h = med_h
        if len(bh_list) >= 3:
            cand = [v for v in bh_list if 0.45 * med_h <= v <= 0.95 * med_h]
            if len(cand) >= 3 and len(cand) >= 0.30 * len(bh_list):
                local_h = float(np.median(cand))
        fixed = []
        for c, d in bands:
            tx0, tx1 = tight_x(c, d, xa, xb)
            ink_w = max(1, tx1 - tx0)
            # 高瘦带才是上下粘连的多个字；近似方形的超大带是大字，不切
            if d - c > 1.55 * med_h and \
               (ink_w <= 1.25 * med_w or (d - c) / ink_w >= 1.35):
                n = max(2, int(round((d - c) / local_h)))
                step = (d - c) / n
                fixed.extend((int(c + i * step), int(c + (i + 1) * step))
                             for i in range(n))
            else:
                fixed.append((c, d))
        boxes = []
        for c, d in fixed:
            tx0, tx1 = tight_x(c, d, xa, xb)
            b = CharBox(x0 + tx0, y0 + c, x0 + tx1, y0 + d)
            if keep(b):
                boxes.append(b)
        return boxes

    if rw > 1.45 * rh:                       # 横排文字行
        prof = sub_u8.sum(axis=0)
        bands = _bands(prof, rw, max(2, 0.06 * med_w),
                       max(4, 0.28 * med_h), 120, valley=0.05)
        bands = _merge_bands(bands, med_h)
        boxes = []
        for a, b in bands:
            rows = np.where(sub_u8[:, a:b].any(axis=1))[0]
            ty0 = int(rows.min()) if len(rows) else 0
            ty1 = int(rows.max()) + 1 if len(rows) else rh
            bx = CharBox(x0 + a, y0 + ty0, x0 + b, y0 + ty1)
            if keep(bx):
                boxes.append(bx)
        return boxes
    if rh > 1.45 * rw:                       # 竖排列
        return y_boxes(0, rw)
    # 方块/多列块：先看整块能否按 x 低谷真正拆成并排的几列
    b0 = _bands(sub_u8.sum(axis=1), rh, max(2, 0.10 * med_h),
                max(4, 0.12 * med_h), 120, valley=0.05)
    pairs = None
    if len(b0) >= 2 and rw > 1.35 * med_w:
        xb = _bands(sub_u8.sum(axis=0), rw, max(2, 0.08 * med_w),
                    max(8, 0.55 * med_w), 260, valley=0.05)
        if len(xb) >= 2:
            pairs = xb
    if pairs is None:
        bh = float(np.median([d - c for c, d in b0])) if b0 else med_h
        ncol = max(1, min(6, int(round(rw / max(bh, 0.55 * med_w)))))
        if ncol == 1:
            return y_boxes(0, rw)
        pairs = _split_x_n(sub_u8 * 255, CharBox(0, 0, rw, rh), ncol)
    out = []
    for xa, xb in pairs:
        out.extend(y_boxes(xa, xb))
    return [b for b in out if keep(b)]


def nms_regions(regions: list[dict], contain_thr: float = 0.40) -> list[dict]:
    """重叠检测框抑制：同处一个位置时保留更小的（更精细的）区域。

    DB 有时会同时给出“整块”和“单列”两个框；整块框会把多字并成一框。
    """
    def area(r):
        x0, y0, x1, y1 = r["bbox"]
        return max(1.0, (x1 - x0) * (y1 - y0))

    kept: list[dict] = []
    for r in sorted(regions, key=area):
        drop = False
        for k in kept:
            ax0, ay0, ax1, ay1 = r["bbox"]
            bx0, by0, bx1, by1 = k["bbox"]
            ix = max(0.0, min(ax1, bx1) - max(ax0, bx0))
            iy = max(0.0, min(ay1, by1) - max(ay0, by0))
            if ix * iy >= contain_thr * min(area(r), area(k)):
                drop = True
                break
        if not drop:
            kept.append(r)
    return kept


def groups_from_regions(mask: np.ndarray, regions: list[dict],
                        med_w: float, med_h: float,
                        frame=None) -> list[Group]:
    """把检测到的文字区域切成字框，再重新组织成行/列。"""
    regions = nms_regions(regions)
    groups_out: list[Group] = []
    pool: list[CharBox] = []
    for r in regions:
        bx0, by0, bx1, by1 = r["bbox"]
        if frame is not None:
            fx0, _, fx1, _ = frame
            cx = (bx0 + bx1) / 2
            if not (fx0 - 8 <= cx <= fx1 + 8):
                continue
        rw, rh = bx1 - bx0, by1 - by0
        if rw * rh < 0.15 * med_w * med_h:
            continue
        # 竖列标签：检测框常切掉末字底部，纵向放宽后再切
        bb = list(r["bbox"])
        if rh > 1.45 * rw:
            pad_y = int(0.30 * med_h)
            bb[1] -= pad_y
            bb[3] += pad_y
        boxes = segment_region(mask, bb, med_w, med_h)
        boxes = [b for b in boxes if b.w >= 4 and b.h >= 4]
        if not boxes:
            continue
        bh = float(np.median([b.h for b in boxes]))
        # 只有“大字横排”（标题）才单独成横排；正文行按列重排回竖排
        bw = float(np.median([b.w for b in boxes]))
        if rw > 1.45 * rh and bh >= 1.45 * med_h and bw >= 1.30 * med_w                 and len(boxes) >= 3:
            groups_out.append(Group(boxes=sorted(boxes, key=lambda b: -b.x0),
                                    orient="h"))
        else:
            pool.extend(boxes)

    if pool:
        pitch = _pitch(pool, "x")
        cols = _cluster_columns(pool, max(0.45 * pitch, 0.55 * med_w))
        for c in cols:
            c = sorted(c, key=lambda b: b.y0)
            runs = [[c[0]]]
            for b in c[1:]:
                if b.y0 - runs[-1][-1].y1 > 1.00 * med_h:
                    runs.append([b])
                else:
                    runs[-1].append(b)
            for run in runs:
                groups_out.append(Group(boxes=run, orient="v"))
    return groups_out


def _char_sized(b: CharBox, med_w: float, med_h: float) -> bool:
    if 0.55 * med_w <= b.w <= 1.50 * med_w and \
       0.55 * med_h <= b.h <= 1.50 * med_h and \
       b.w * b.h >= 0.18 * med_w * med_h:
        return True
    # 细横笔画（如「一」）
    if 0.60 * med_w <= b.w <= 1.00 * med_w and b.h >= 0.10 * med_h and \
       b.w / max(1.0, b.h) >= 2.2 and b.w * b.h >= 0.06 * med_w * med_h:
        return True
    return False


def drop_suspicious(groups: list[Group], med_w: float, med_h: float) -> list[Group]:
    """去掉明显不是单字的框：多字大块、宽扁的台阶/栏线块。"""
    out = []
    for g in groups:
        boxes = []
        for b in g.boxes:
            if b.w > 2.6 * med_w or b.h > 2.6 * med_h:
                continue
            if b.w > 1.8 * med_w and b.h < 0.85 * med_h:
                continue
            boxes.append(b)
        if boxes:
            g.boxes = boxes
            out.append(g)
    return out


def _tight_ink(mask: np.ndarray, bbox) -> CharBox | None:
    x0, y0, x1, y1 = (int(v) for v in bbox)
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(mask.shape[1], x1), min(mask.shape[0], y1)
    if x1 <= x0 or y1 <= y0:
        return None
    sub = mask[y0:y1, x0:x1] > 0
    if not sub.any():
        return None
    ys, xs = np.where(sub)
    return CharBox(x0 + int(xs.min()), y0 + int(ys.min()),
                   x0 + int(xs.max()) + 1, y0 + int(ys.max()) + 1)


def _cut_line(prof: np.ndarray, em: float, lo: float = 0.55, hi: float = 1.45,
              lam: float = 1.5, item_cost: float = 0.15) -> list[tuple[int, int]]:
    """沿一条字线的墨量投影切字（动态规划，切点选墨谷、字高向 em 收敛）。

    移植自参考项目 open-guji-cv 的 `free_cells.cut_line`：不假定字数，
    每个字有固定代价、字高偏离 em 有平方罚，切点墨量计入代价。
    """
    ys = np.where(prof > 0)[0]
    if len(ys) == 0:
        return []
    a, b = int(ys[0]), int(ys[-1]) + 1
    p = prof[a:b].astype(np.float64)
    n = len(p)
    peak = float(np.percentile(p[p > 0], 75)) + 1e-6
    cost = p / peak
    hmin, hmax = max(3, int(lo * em)), int(hi * em) + 1
    INF = 1e18
    D = np.full(n + 1, INF)
    P = np.zeros(n + 1, int)
    D[0] = 0.0
    for x in range(1, n + 1):
        j0 = max(0, x - hmax)
        j1 = x - 2 if x == n else x - hmin
        best, arg = INF, -1
        for j in range(j0, max(j0, j1) + 1):
            if D[j] >= INF:
                continue
            c = D[j] + lam * ((x - j - em) / em) ** 2 + item_cost + \
                (cost[x] if x < n else 0.0)
            if c < best:
                best, arg = c, j
        D[x], P[x] = best, arg
    if D[n] >= INF:
        return [(0, n)]
    cuts = [n]
    x = n
    while x > 0:
        x = int(P[x])
        cuts.append(x)
    cuts = cuts[::-1]
    out = []
    for i in range(len(cuts) - 1):
        y0, y1 = cuts[i] + a, cuts[i + 1] + a
        nz = np.where(prof[y0:y1] > 0)[0]
        if len(nz):
            out.append((y0 + int(nz[0]), y0 + int(nz[-1]) + 1))
    return out


def _cells_from_cuts(mask: np.ndarray, tb: CharBox,
                     cuts: list[tuple[int, int]], vertical: bool) -> list[CharBox]:
    """沿一条字线的切段 → 每段贴到墨迹的紧框（另一轴收紧）。"""
    cells = []
    for a, b in cuts:
        if vertical:
            sub = mask[tb.y0 + a:tb.y0 + b, tb.x0:tb.x1] > 0
            if not sub.any():
                continue
            xs = np.where(sub.any(axis=0))[0]
            cells.append(CharBox(tb.x0 + int(xs.min()), tb.y0 + a,
                                 tb.x0 + int(xs.max()) + 1, tb.y0 + b))
        else:
            sub = mask[tb.y0:tb.y1, tb.x0 + a:tb.x0 + b] > 0
            if not sub.any():
                continue
            ys = np.where(sub.any(axis=1))[0]
            cells.append(CharBox(tb.x0 + a, tb.y0 + int(ys.min()),
                                 tb.x0 + b, tb.y0 + int(ys.max()) + 1))
    return cells


def _ink_coverage(mask: np.ndarray, tb: CharBox, cells: list[CharBox]) -> float:
    total = float((mask[tb.y0:tb.y1, tb.x0:tb.x1] > 0).sum())
    if total <= 0:
        return 1.0
    cov = np.zeros((tb.h, tb.w), dtype=bool)
    for c in cells:
        ix0, iy0 = max(tb.x0, c.x0), max(tb.y0, c.y0)
        ix1, iy1 = min(tb.x1, c.x1), min(tb.y1, c.y1)
        if ix1 > ix0 and iy1 > iy0:
            cov[iy0 - tb.y0:iy1 - tb.y0, ix0 - tb.x0:ix1 - tb.x0] = True
    return float(((mask[tb.y0:tb.y1, tb.x0:tb.x1] > 0) & cov).sum()) / total


def recut_groups(groups: list[Group], mask: np.ndarray,
                 med_w: float, med_h: float) -> list[Group]:
    """按整行/整列的墨量投影重切每个组的字框（切点落墨谷，不按字数硬分）。

    组内框数不变时只挪切点，文字顺序保持；切不出相同字数就退回
    “每个框各自贴到墨迹紧框”，至少消掉偏移与空边。
    """
    if mask is None:
        return groups
    out = []
    for g in groups:
        tb = _tight_ink(mask, (g.x0, g.y0, g.x1, g.y1))
        if tb is None:
            out.append(g)
            continue
        n = len(g.boxes)
        if n < 1:
            out.append(g)
            continue
        vertical = (g.orient == "v") if n > 1 else (tb.h >= 1.05 * tb.w)
        span = tb.h if vertical else tb.w
        prof = (mask[tb.y0:tb.y1, tb.x0:tb.x1] > 0).sum(
            axis=1 if vertical else 0)
        unit = med_h if vertical else med_w
        em0 = span / n
        em0 = min(max(em0, 0.35 * unit), 2.4 * unit)
        best = None
        for f in (1.0, 0.88, 1.14, 0.78, 1.3):
            segs = _cut_line(prof, em0 * f)
            if not segs:
                continue
            cells = _cells_from_cuts(mask, tb, segs, vertical)
            if not cells:
                continue
            cov = _ink_coverage(mask, tb, cells)
            score = abs(len(cells) - n) * 2.0 + (1.0 - cov) * 2.0
            if best is None or score < best[0]:
                best = (score, cells, cov)
        ok = False
        if best is not None:
            cells, cov = best[1], best[2]
            if len(cells) == n and cov >= 0.85 and \
               all(min(c.w, c.h) >= 0.22 * unit for c in cells):
                g.boxes = cells
                g.orient = "v" if vertical else "h"
                g.note = (g.note + " recut").strip()
                ok = True
        if not ok:
            # 兜底：每个框贴自己的墨迹紧框（消偏移/空边）
            newb = []
            for b in g.boxes:
                t2 = _tight_ink(mask, (b.x0, b.y0, b.x1, b.y1))
                if t2 is None:
                    continue
                if t2.w <= 1.5 * b.w and t2.h <= 1.5 * b.h:
                    b = t2
                newb.append(b)
            if newb and len(newb) == len(g.boxes):
                g.boxes = newb
        out.append(g)
    return out


def _box_gap(a: CharBox, b: CharBox) -> float:
    dx = max(a.x0 - b.x1, b.x0 - a.x1, 0)
    dy = max(a.y0 - b.y1, b.y0 - a.y1, 0)
    return float(np.hypot(dx, dy))


def _line_like(mask: np.ndarray, b: CharBox) -> bool:
    """细长条（界栏、桌几横线）不是字。

    桌几条只对「宽扁」块判（多条贯穿横线、几乎无竖线）；竖长块多半是
    行书字（横画多、没有长竖），不能当线删掉。
    """
    sub = mask[b.y0:b.y1, b.x0:b.x1] > 0
    if sub.size == 0:
        return True
    if b.w >= 1.10 * b.h:
        rows = sub.sum(axis=1) >= 0.55 * b.w
        cols = sub.sum(axis=0) >= 0.55 * b.h
        runs = int(np.sum(rows[1:] & ~rows[:-1])) + int(rows[0])
        if runs >= 2 and int(cols.sum()) <= 2:
            return True
    return min(b.w, b.h) < 0.16 * max(b.w, b.h)


def ocr_box_texts(groups: list[Group], img_rgb: np.ndarray,
                  client_v) -> None:
    """逐字框重新识别文字（重切过、还没文字或全是□的组）。"""
    if client_v is None:
        for g in groups:
            if not (g.text or "").strip():
                g.text = "□" * len(g.boxes)
        return
    from concurrent.futures import ThreadPoolExecutor

    def _read(job):
        _g, b = job
        try:
            raw = client_v.chat(BIMAI_PROMPT, _crop_rgb(img_rgb, b, 6))
            t = clean_cjk(raw)
            return t[0] if t else ""
        except Exception:
            return ""

    jobs = [(g, b) for g in groups for b in g.boxes]
    if not jobs:
        return
    with ThreadPoolExecutor(max_workers=3) as ex:
        texts = list(ex.map(_read, jobs))
    k = 0
    for g in groups:
        chars = []
        for _ in g.boxes:
            chars.append(texts[k])
            k += 1
        g.text = "".join(chars)


def split_tall_boxes(groups: list[Group], mask: np.ndarray,
                     med_w: float, med_h: float) -> list[Group]:
    """把「一框套两字」的高框按墨谷拆开（竖排高框 / 横排宽框）。

    只拆内部有深墨谷、拆出的每格都接近一个字身的框；单字长笔画不会被拆。
    """
    if mask is None:
        return groups

    def _local_unit(b: CharBox) -> float:
        """同一片区的字身（用邻框的长边中位数），小注区不应拿整页大字当字身。"""
        vals = []
        for gg in groups:
            for c in gg.boxes:
                if c is b:
                    continue
                if abs(c.cx - b.cx) <= 1.6 * med_w and \
                   abs(c.cy - b.cy) <= 2.4 * med_h:
                    vals.append(max(c.w, c.h))
        return float(np.median(vals)) if len(vals) >= 3 else med_h

    for g in groups:
        boxes = []
        for b in g.boxes:
            tb = _tight_ink(mask, (b.x0 - 2, b.y0 - 2, b.x1 + 2, b.y1 + 2))
            if tb is None:
                boxes.append(b)
                continue
            unit0 = _local_unit(b)
            tall = tb.h >= 1.50 * unit0 and tb.w <= 1.45 * med_w
            wide = tb.w >= 1.70 * med_w and tb.h <= 1.35 * med_h
            if not (tall or wide):
                boxes.append(b)
                continue
            vertical = tall
            prof = (mask[tb.y0:tb.y1, tb.x0:tb.x1] > 0).sum(
                axis=1 if vertical else 0)
            if prof.max() <= 0:
                boxes.append(b)
                continue
            # 中间必须有深墨谷，才说明是两个字而不是一个长字
            lo, hi = int(0.28 * len(prof)), int(0.72 * len(prof))
            if hi <= lo or prof[lo:hi].min() > 0.14 * prof.max():
                boxes.append(b)
                continue
            unit = unit0 if vertical else med_w
            best = None
            for n in (2, 3, 4):
                em = (tb.h if vertical else tb.w) / n
                if not (0.55 * unit <= em <= 1.45 * unit):
                    continue
                cells = _cells_from_cuts(mask, tb, _cut_line(prof, em),
                                         vertical)
                if len(cells) != n:
                    continue
                if _ink_coverage(mask, tb, cells) < 0.88:
                    continue
                dims = [c.h if vertical else c.w for c in cells]
                if min(dims) < 0.55 * unit or max(dims) > 1.60 * unit:
                    continue
                best = cells
                break
            if best:
                boxes.extend(best)
                g.note = (g.note + " split_tall").strip()
            else:
                boxes.append(b)
        g.boxes = boxes
    return groups


def complete_uncovered(groups: list[Group], mask: np.ndarray,
                       med_w: float, med_h: float,
                       frame: tuple[int, int, int, int] | None = None
                       ) -> list[Group]:
    """覆盖校验补漏：没被任何字框盖住的墨迹 → 并框 / 同行重切 / 新建字框。

    贴着实框的碎笔画并入该框；离开实框但仍属同一字行的，和该行一起按
    墨量投影重切；孤立的字大小墨块单独成框；界栏、桌几线和插图不补。
    """
    if mask is None:
        return groups
    units = (med_w + med_h) / 2.0
    for _ in range(2):
        covered = np.zeros_like(mask, dtype=bool)
        for g in groups:
            for b in g.boxes:
                covered[max(0, b.y0):b.y1, max(0, b.x0):b.x1] = True
        uncovered = (mask > 0) & ~covered
        if not uncovered.any():
            break
        # 先把散碎墨点聚成簇（同一行的散笔），再判是不是整字
        pad = max(3, int(0.10 * units))
        dil = cv2.dilate(uncovered.astype(np.uint8),
                         np.ones((pad, pad), np.uint8))
        lbl, n = ndimage.label(dil > 0, structure=np.ones((3, 3),
                                                          dtype=np.uint8))
        objs = ndimage.find_objects(lbl)
        changed = False
        for k, sl in enumerate(objs, start=1):
            if sl is None:
                continue
            part = uncovered[sl] & (lbl[sl] == k)
            area = int(part.sum())
            if area < 60:
                continue
            ys, xs = np.where(part)
            b = CharBox(sl[1].start + int(xs.min()), sl[0].start + int(ys.min()),
                        sl[1].start + int(xs.max()) + 1,
                        sl[0].start + int(ys.max()) + 1)
            # 去掉少量拖尾（邻字的边角墨），高块按 x、宽块按 y 收到 96% 墨量内
            if b.h >= b.w:
                lo = int(np.percentile(xs, 2))
                hi = int(np.percentile(xs, 98)) + 1
                b = CharBox(sl[1].start + lo, b.y0, sl[1].start + hi, b.y1)
            else:
                lo = int(np.percentile(ys, 2))
                hi = int(np.percentile(ys, 98)) + 1
                b = CharBox(b.x0, sl[0].start + lo, b.x1, sl[0].start + hi)
            # 只补“整字大小”的墨块；碎笔画（三、散点）不是漏字
            if max(b.w, b.h) < 0.60 * med_h or \
               min(b.w, b.h) < 0.42 * med_h:
                continue
            if _line_like(mask, b):
                continue
            if frame is not None:
                fx0, _, fx1, _ = frame
                if b.x0 < fx0 + 6 or b.x1 > fx1 - 6:
                    continue
            if max(b.w, b.h) > 1.60 * med_h:
                # 高一点的漏块可能是几个字连成一列：按墨谷拆开补
                if max(b.w, b.h) > 3.60 * med_h:
                    continue
                vertical = b.h >= b.w
                prof = (mask[b.y0:b.y1, b.x0:b.x1] > 0).sum(
                    axis=1 if vertical else 0)
                added = False
                for nn in (2, 3, 4, 5):
                    em = (b.h if vertical else b.w) / nn
                    em_unit = med_h if vertical else med_w
                    if not (0.50 * em_unit <= em <= 1.45 * em_unit):
                        continue
                    cells = _cells_from_cuts(mask, b,
                                             _cut_line(prof, em), vertical)
                    if len(cells) == nn and \
                       _ink_coverage(mask, b, cells) >= 0.88:
                        groups.append(Group(boxes=cells,
                                            orient="v" if vertical else "h",
                                            text="□" * nn,
                                            note="cover_split"))
                        changed = True
                        added = True
                        break
                if added:
                    continue
                continue
            best = None
            for g in groups:
                for c in g.boxes:
                    d = _box_gap(b, c)
                    if best is None or d < best[0]:
                        best = (d, g, c)
            if best is None:
                continue
            d, g, c = best
            if b.h >= b.w:
                same_col = (min(g.x1, b.x1) - max(g.x0, b.x0)) >= \
                    0.40 * min(g.x1 - g.x0, b.w)
            else:
                same_col = (min(g.y1, b.y1) - max(g.y0, b.y0)) >= \
                    0.40 * min(g.y1 - g.y0, b.h)
            if d > 0.55 * units or not same_col:   # 另一列/另一行：独立成组
                vertical = b.h >= b.w
                cells = [b]
                if max(b.w, b.h) > 1.10 * med_h:
                    prof = (mask[b.y0:b.y1, b.x0:b.x1] > 0).sum(
                        axis=1 if vertical else 0)
                    for nn in (2, 3, 4):
                        em = (b.h if vertical else b.w) / nn
                        eu = med_h if vertical else med_w
                        if not (0.50 * eu <= em <= 1.45 * eu):
                            continue
                        cc = _cells_from_cuts(mask, b, _cut_line(prof, em),
                                              vertical)
                        if len(cc) == nn and \
                           _ink_coverage(mask, b, cc) >= 0.88:
                            cells = cc
                            break
                groups.append(Group(boxes=cells,
                                    orient="v" if vertical else "h",
                                    text="□" * len(cells),
                                    note="cover_new"))
                changed = True
                continue
            # 同一字行里缺的字：并到该组一起重切
            tb = _tight_ink(mask, (min(g.x0, b.x0), min(g.y0, b.y0),
                                   max(g.x1, b.x1), max(g.y1, b.y1)))
            if tb is None:
                continue
            nb = len(g.boxes) + 1
            vertical = g.orient == "v" or tb.h >= 1.1 * tb.w
            span = tb.h if vertical else tb.w
            prof = (mask[tb.y0:tb.y1, tb.x0:tb.x1] > 0).sum(
                axis=1 if vertical else 0)
            em = span / nb
            cells = _cells_from_cuts(mask, tb, _cut_line(prof, em), vertical)
            if len(cells) == nb and _ink_coverage(mask, tb, cells) >= 0.80:
                keep = clean_ocr(g.text or "")
                g.boxes = cells
                g.text = (keep[:nb] + "□" * nb)[:nb]
                g.orient = "v" if vertical else "h"
                g.note = (g.note + " cover_fill").strip()
                changed = True
        if not changed:
            break
    return groups


def drop_sliver_boxes(groups: list[Group], med_w: float,
                      med_h: float) -> list[Group]:
    """删掉压在界栏线上的细条框（高度不足 0.2 字身，或细长且与别的框重叠）。"""
    all_boxes = [b for g in groups for b in g.boxes]
    out = []
    for g in groups:
        chars = list(g.text or "")
        boxes, kept = [], []
        for j, b in enumerate(g.boxes):
            t = chars[j] if j < len(chars) else ""
            w, h = b.w, b.h
            md = min(w, h)
            drop = md < 0.20 * med_h
            if not drop and max(w, h) / max(1, md) >= 2.5 and \
               md < 0.40 * med_h:
                area = max(1.0, w * h)
                ov = 0.0
                for c in all_boxes:
                    if c is b:
                        continue
                    ov = max(ov, _inter_area(b, c))
                if ov >= 0.35 * area:
                    drop = True
            if drop:
                continue
            boxes.append(b)
            kept.append(t)
        if boxes:
            g.boxes = boxes
            if g.text:
                g.text = "".join(kept)
            out.append(g)
    return out


def drop_unknown_overlaps(groups: list[Group],
                          thr: float = 0.25) -> list[Group]:
    """没有识别文字、又与别的框大比例重叠的框：多为补漏误加，删掉。"""
    all_boxes = []
    for g in groups:
        chars = g.text or ""
        for j, b in enumerate(g.boxes):
            all_boxes.append((g, j, b, chars[j] if j < len(chars) else ""))
    drop = set()
    for i, (g, j, b, t) in enumerate(all_boxes):
        if t not in ("", "□"):
            continue
        area = max(1.0, b.w * b.h)
        for k, (g2, j2, b2, t2) in enumerate(all_boxes):
            if i == k:
                continue
            inter = _inter_area(b, b2)
            if inter >= thr * area and inter >= 0.20 * b2.w * b2.h:
                drop.add((id(g), j))
                break
    out = []
    for g in groups:
        chars = list(g.text or "")
        boxes, kept = [], []
        for j, b in enumerate(g.boxes):
            if (id(g), j) in drop:
                continue
            boxes.append(b)
            kept.append(chars[j] if j < len(chars) else "")
        if boxes:
            g.boxes = boxes
            if g.text:
                g.text = "".join(kept)
            out.append(g)
    return out


def _line_art_mask(gray: np.ndarray, med_w: float, med_h: float) -> np.ndarray:
    """长直线掩码（横线∪竖线），线条长度阈值大于单字笔画。

    移植自参考项目 open-guji-cv `free_blocks.thin_hlines/rule_hlines`：
    用局部背景归一化后做形态学开运算，只留比线宽长、比字宽更长的连续线。
    """
    bg = cv2.medianBlur(gray, 51).astype(np.float32) + 1.0
    d = np.clip(1.0 - gray.astype(np.float32) / bg, 0.0, 1.0)
    lo = max(160, int(2.20 * med_w))
    thin_h = d - cv2.morphologyEx(d, cv2.MORPH_OPEN,
                                  np.ones((9, 1), np.float32))
    thin_v = d - cv2.morphologyEx(d, cv2.MORPH_OPEN,
                                  np.ones((1, 9), np.float32))
    h = (thin_h > 0.03).astype(np.uint8)
    v = (thin_v > 0.03).astype(np.uint8)
    h = cv2.morphologyEx(h, cv2.MORPH_CLOSE, np.ones((1, 9), np.uint8))
    v = cv2.morphologyEx(v, cv2.MORPH_CLOSE, np.ones((9, 1), np.uint8))
    h = cv2.morphologyEx(h, cv2.MORPH_OPEN, np.ones((1, lo), np.uint8))
    v = cv2.morphologyEx(v, cv2.MORPH_OPEN, np.ones((lo, 1), np.uint8))
    m = (h | v).astype(np.float32)
    return cv2.dilate(m, np.ones((3, 3), np.uint8)) > 0


def drop_lineart_boxes(groups: list[Group], gray: np.ndarray,
                       mask: np.ndarray, med_w: float,
                       med_h: float) -> list[Group]:
    """框内墨迹大半落在长直线上的，是插图线稿（桌几、器物），删框。"""
    lin = _line_art_mask(gray, med_w, med_h)
    out = []
    for g in groups:
        chars = list(g.text or "")
        boxes, kept = [], []
        for j, b in enumerate(g.boxes):
            ink = mask[b.y0:b.y1, b.x0:b.x1] > 0
            if ink.sum() >= 60:
                frac = float((ink & lin[b.y0:b.y1, b.x0:b.x1]).sum()) / \
                    max(1, int(ink.sum()))
                if frac >= 0.55:
                    continue
            boxes.append(b)
            kept.append(chars[j] if j < len(chars) else "")
        if boxes:
            g.boxes = boxes
            if g.text:
                g.text = "".join(kept)
            out.append(g)
    return out


def drop_stroke_boxes(groups: list[Group], mask: np.ndarray,
                      med_w: float, med_h: float) -> list[Group]:
    """删除压在界栏/桌几线上的细条空框（文字未知、只有一两条墨带）。"""
    out = []
    for g in groups:
        chars = list(g.text or "")
        boxes, kept = [], []
        for j, b in enumerate(g.boxes):
            t = chars[j] if j < len(chars) else ""
            sub = mask[b.y0:b.y1, b.x0:b.x1] > 0
            hit = False
            if t in ("", "□") and sub.size:
                if b.w >= 2.0 * b.h and b.h <= 0.20 * med_h and \
                   int(sub.any(axis=1).sum()) <= 5:
                    hit = True
                elif b.h >= 2.0 * b.w and b.w <= 0.20 * med_w and \
                        int(sub.any(axis=0).sum()) <= 5:
                    hit = True
            if not hit:
                boxes.append(b)
                kept.append(t)
        if boxes:
            g.boxes = boxes
            if g.text:
                g.text = "".join(kept)
            out.append(g)
    return out


def merge_sliver_strips(groups: list[Group], comps: list[CharBox],
                        med_w: float, med_h: float) -> list[Group]:
    """把被切成细条的同一标签/同一个字并回去，孤立细条直接丢掉。

    识别后仍存在高度不足 0.6 字身的条框时：同列相距很近的条框合成一个组，
    再按标签字数规则重切；没有邻居的细条多为栏线残影，删除。
    """
    strips = [g for g in groups
              if len(g.boxes) == 1 and (g.y1 - g.y0) < 0.60 * med_h]
    if not strips:
        return groups
    used: set[int] = set()
    clusters: list[list[Group]] = []
    for g in strips:
        if id(g) in used:
            continue
        cl = [g]
        used.add(id(g))
        changed = True
        while changed:
            changed = False
            for s in strips:
                if id(s) in used:
                    continue
                for c in cl:
                    if abs(s.x0 - c.x0) > 0.45 * med_w or \
                       abs(s.x1 - c.x1) > 0.45 * med_w:
                        continue
                    gap = max(s.y0 - c.y1, c.y0 - s.y1)
                    if -0.25 * med_h <= gap <= 0.35 * med_h:
                        cl.append(s)
                        used.add(id(s))
                        changed = True
                        break
                if changed:
                    break
        clusters.append(cl)

    drop_ids: set[int] = set()
    replacements: dict[int, Group] = {}
    for cl in clusters:
        g = cl[0]
        u = CharBox(min(x.x0 for s in cl for x in s.boxes),
                    min(x.y0 for s in cl for x in s.boxes),
                    max(x.x1 for s in cl for x in s.boxes),
                    max(x.y1 for s in cl for x in s.boxes))
        if len(cl) == 1 and u.h < 0.40 * med_h:
            drop_ids.add(id(g))
            continue
        if len(cl) == 1:
            continue
        merged = Group(boxes=[u], orient="v", text="", flag=g.flag)
        cs = _boxes_from_comps(comps, (u.x0, u.y0, u.x1, u.y1), med_w, med_h)
        n = _label_count(merged, cs, med_w, med_h)
        if n and n >= 2 and _cell_ok(merged, n, med_w, med_h):
            merged.boxes = _equal_split_boxes(merged, n, med_w, med_h)
            merged.text = "□" * n
        else:
            merged.text = "□"
        merged.note = "sliver_merge"
        for s in cl:
            drop_ids.add(id(s))
        replacements[id(g)] = merged

    out = []
    for g in groups:
        if id(g) in replacements:
            out.append(replacements[id(g)])
        elif id(g) not in drop_ids:
            out.append(g)
    return out


def expand_boxes_to_ink(groups: list[Group], comps: list[CharBox],
                        med_w: float, med_h: float) -> list[Group]:
    """把切到字的框扩到字形边界；框里没有墨迹的碎框删除。

    只吸收「大部分像素落在框内」的连通块，避免把相邻字吞进来；
    扩张后的框不得超过原框 1.5 倍。
    """
    out = []
    for g in groups:
        chars = list(g.text or "")
        boxes, kept = [], []
        for j, b in enumerate(g.boxes):
            hit = [c for c in comps
                   if _inter_area(c, b) >= 0.50 * c.w * c.h]
            if not hit:
                any_ink = any(_inter_area(c, b) > 0 for c in comps)
                if any_ink:
                    boxes.append(b)
                    kept.append(chars[j] if j < len(chars) else "")
                # 完全没有墨迹的空框丢弃
                continue
            u = CharBox(min(c.x0 for c in hit), min(c.y0 for c in hit),
                        max(c.x1 for c in hit), max(c.y1 for c in hit))
            grows = (b.x0 - u.x0 > 6 or b.y0 - u.y0 > 6 or
                     u.x1 - b.x1 > 6 or u.y1 - b.y1 > 6)
            if grows and u.w <= 1.50 * b.w and u.h <= 1.50 * b.h:
                b = u
            boxes.append(b)
            kept.append(chars[j] if j < len(chars) else "")
        if boxes:
            g.boxes = boxes
            if g.text:
                g.text = "".join(kept)
            out.append(g)
    return out


def split_sparse_groups(groups: list[Group], med_h: float) -> list[Group]:
    """竖列里上下相距超过 0.55 字身的框属于不同标签，拆成独立组。"""
    out = []
    for g in groups:
        if g.orient != "v" or len(g.boxes) < 2:
            out.append(g)
            continue
        bs = sorted(g.boxes, key=lambda b: b.y0)
        runs = [[bs[0]]]
        for b in bs[1:]:
            if b.y0 - runs[-1][-1].y1 > 0.55 * med_h:
                runs.append([b])
            else:
                runs[-1].append(b)
        if len(runs) == 1:
            out.append(g)
        else:
            for r in runs:
                out.append(Group(boxes=r, orient="v", text="",
                                 flag=g.flag))
    return out


def drop_illustration(groups: list[Group], mask: np.ndarray,
                      med_w: float, med_h: float) -> list[Group]:
    """去掉压在插图/线条上的假字框。

    判据：框内主要墨迹所属连通块远大于字框（向框外长出去 ≥2 倍），
    说明这个框其实落在器物线条/桌几上，不是字。
    """
    lbl, n = ndimage.label(mask > 0,
                           structure=np.ones((3, 3), dtype=np.uint8))
    if not n:
        return groups
    objs = ndimage.find_objects(lbl)

    def _table_bars(b: CharBox) -> bool:
        """框内是桌几/台阶线稿：宽扁框里多条贯穿横线、几乎没有竖线。

        只对宽扁框生效，避免把「三」「王」这类竖排字误删。
        """
        if b.w < 1.25 * b.h:
            return False
        sub = mask[b.y0:b.y1, b.x0:b.x1] > 0
        if sub.size == 0:
            return False
        rows = sub.sum(axis=1) >= 0.55 * b.w
        cols = sub.sum(axis=0) >= 0.55 * b.h
        runs = int(np.sum(rows[1:] & ~rows[:-1])) + int(rows[0])
        return runs >= 2 and int(cols.sum()) <= 2

    out = []
    for g in groups:
        chars = list(g.text or "")
        boxes, kept_chars = [], []
        for j, b in enumerate(g.boxes):
            sub = lbl[b.y0:b.y1, b.x0:b.x1]
            ids, cnt = np.unique(sub[sub > 0], return_counts=True)
            drop = False
            if len(ids):
                sl = objs[int(ids[cnt.argmax()]) - 1]
                if sl is not None:
                    cw = sl[1].stop - sl[1].start
                    ch = sl[0].stop - sl[0].start
                    big = cw >= 2.0 * b.w or ch >= 2.0 * b.h
                    thin = min(b.w, b.h) < 0.35 * max(b.w, b.h)
                    if big and (thin or b.w * b.h < 0.25 * cw * ch):
                        drop = True
            if not drop and _table_bars(b):
                drop = True
            if not drop:
                boxes.append(b)
                kept_chars.append(chars[j] if j < len(chars) else "")
        if boxes:
            g.boxes = boxes
            if g.text:
                g.text = "".join(kept_chars)
            out.append(g)
    return out


def normalize_small_labels(groups: list[Group], comps: list[CharBox],
                           med_w: float, med_h: float) -> list[Group]:
    """压缩行书小标签：错位/重叠时按整块重新等分，并吸收重叠的散框。

    以「框上下整齐、互不重叠」为合格线；不合格的标签按高度估字数重切
    （每格仍须有半个字身），避免出现压框或一框多字。
    """
    def _iou(a: CharBox, b: CharBox) -> float:
        inter = _inter_area(a, b)
        if not inter:
            return 0.0
        return inter / max(1.0, a.w * a.h + b.w * b.h - inter)

    def _is_label(g) -> bool:
        h, w = g.y1 - g.y0, g.x1 - g.x0
        return 1.3 * med_h <= h <= 3.2 * med_h and w <= 1.55 * med_w

    cand = [g for g in groups if _is_label(g) and 2 <= len(g.boxes) <= 4]
    absorbed = set()
    for g in cand:
        for o in groups:
            if o is g or id(o) in absorbed:
                continue
            if len(o.boxes) > 2:
                continue
            ov = 0.0
            for b in o.boxes:
                for c in g.boxes:
                    ov = max(ov, _inter_area(b, c) /
                             max(1.0, min(b.w * b.h, c.w * c.h)))
            if ov >= 0.30:
                g.boxes.extend(o.boxes)
                g.text = (g.text or "") + (o.text or "")
                absorbed.add(id(o))
    groups = [g for g in groups if id(g) not in absorbed]

    for g in cand:
        if id(g) in absorbed:
            continue
        bs = sorted(g.boxes, key=lambda b: b.y0)
        neat = True
        for a, b in zip(bs, bs[1:]):
            ov = min(a.x1, b.x1) - max(a.x0, b.x0)
            if ov < 0.60 * min(a.w, b.w) or b.y0 < a.y0 + 0.40 * min(a.h, b.h):
                neat = False
                break
        if neat and len(bs) <= 3:
            if _iou(bs[0], bs[-1]) > 0.02:
                neat = False
        if neat:
            continue
        cs = _boxes_from_comps(comps, (g.x0, g.y0, g.x1, g.y1), med_w, med_h)
        n = _label_count(g, cs, med_w, med_h)
        if not n or not _cell_ok(g, n, med_w, med_h):
            continue
        keep = clean_ocr(g.text or "")
        tb = (CharBox(min(c.x0 for c in cs), min(c.y0 for c in cs),
                      max(c.x1 for c in cs), max(c.y1 for c in cs))
              if cs else None)
        g.boxes = _equal_split_boxes(g, n, med_w, med_h, tb)
        g.orient = "v"
        g.text = (keep + "□" * n)[:n] if keep else "□" * n
        g.note = (g.note + " lbl_norm").strip()
    return groups


def _covered_frac(c: CharBox, boxes: list[CharBox], mask: np.ndarray) -> float:
    crop = mask[c.y0:c.y1, c.x0:c.x1] > 0
    if not crop.any():
        return 1.0
    cov = np.zeros_like(crop, dtype=bool)
    for b in boxes:
        ix0, iy0 = max(c.x0, b.x0), max(c.y0, b.y0)
        ix1, iy1 = min(c.x1, b.x1), min(c.y1, b.y1)
        if ix1 > ix0 and iy1 > iy0:
            cov[iy0 - c.y0:iy1 - c.y0, ix0 - c.x0:ix1 - c.x0] = True
    return float((crop & cov).sum()) / float(crop.sum())


def fill_missing(groups: list[Group], seeds: list[CharBox],
                 mask: np.ndarray, med_w: float, med_h: float) -> int:
    """把“字块大小但没被任何框覆盖”的种子补成单字框（自愈漏框）。"""
    boxes = [b for g in groups for b in g.boxes]
    added = 0
    for s in seeds:
        if not _char_sized(s, med_w, med_h):
            continue
        if any(_inter_area(s, b) >= 0.50 * s.w * s.h for b in boxes):
            continue
        if _covered_frac(s, boxes, mask) >= 0.80:
            continue
        groups.append(Group(boxes=[s], orient="v"))
        boxes.append(s)
        added += 1
    return added


def _fill_ratio(mask: np.ndarray, b: CharBox) -> float:
    crop = mask[b.y0:b.y1, b.x0:b.x1]
    return float((crop > 0).mean()) if crop.size else 0.0


def estimate_char_size(comps: list[CharBox]) -> tuple[float, float]:
    """用面积前 30% 的连通块估计字尺寸（噪点/碎线大多面积小）。"""
    if not comps:
        return 50.0, 50.0
    areas = sorted(b.w * b.h for b in comps)
    thr = areas[int(len(areas) * 0.70)]
    big = [b for b in comps if b.w * b.h >= thr]
    ws = sorted(b.w for b in big)
    hs = sorted(b.h for b in big)
    return float(ws[len(ws) // 2]), float(hs[len(hs) // 2])


def _is_seal(gray: np.ndarray, b: CharBox) -> bool:
    """钤印（圆形印章）不画字框：近方形、墨够、Hough 检测到完整圆。"""
    if not (0.75 <= b.w / max(1.0, b.h) <= 1.35):
        return False
    pad = 8
    h, w = gray.shape
    crop = gray[max(0, b.y0 - pad):min(h, b.y1 + pad),
                max(0, b.x0 - pad):min(w, b.x1 + pad)]
    if crop.size == 0:
        return False
    blur = cv2.GaussianBlur(crop, (5, 5), 0)
    rmin = max(12, int(0.22 * max(b.w, b.h)))
    rmax = int(0.85 * max(b.w, b.h))
    circles = cv2.HoughCircles(blur, cv2.HOUGH_GRADIENT, dp=1.2,
                               minDist=max(30, int(0.8 * max(b.w, b.h))),
                               param1=120, param2=40,
                               minRadius=rmin, maxRadius=rmax)
    if circles is None:
        return False
    cx, cy = crop.shape[1] / 2.0, crop.shape[0] / 2.0
    for x, y, r in circles[0]:
        if abs(x - cx) <= 0.35 * max(b.w, b.h) and abs(y - cy) <= 0.35 * max(b.w, b.h):
            return True
    return False


def _bg_median(gray: np.ndarray, b: CharBox, pad: int = 6) -> float:
    """字块外圈背景的中位亮度；文字应落在浅色纸面上。"""
    h, w = gray.shape
    x0, y0 = max(0, b.x0 - pad), max(0, b.y0 - pad)
    x1, y1 = min(w, b.x1 + pad), min(h, b.y1 + pad)
    crop = gray[y0:y1, x0:x1]
    if crop.size == 0:
        return 255.0
    ring = np.concatenate([crop[0, :], crop[-1, :], crop[:, 0], crop[:, -1]])
    return float(np.median(ring))


def filter_chars(mask: np.ndarray, comps: list[CharBox],
                 med_w: float | None = None, med_h: float | None = None,
                 frame: tuple[int, int, int, int] | None = None,
                 gray: np.ndarray | None = None
                 ) -> tuple[list[CharBox], dict]:
    """按页面中位字尺寸过滤：去掉插图碎线、过小噪点、过大图形、框外版心字。"""
    if med_w is None or med_h is None:
        med_w, med_h = estimate_char_size(comps)
    kept = []
    for b in comps:
        if b.w > 3.0 * med_w or b.h > 3.0 * med_h:
            continue
        if b.w < 0.42 * med_w or b.h < 0.42 * med_h:
            continue
        if b.w * b.h < 0.11 * med_w * med_h:
            continue
        aspect = b.w / max(1.0, b.h)
        if aspect > 3.2 or aspect < 0.30:
            continue
        fill = _fill_ratio(mask, b)
        if fill < 0.075 or fill > 0.78:
            continue
        if gray is not None and _bg_median(gray, b) < 105:
            continue     # 落在深色插图/黑边上，不是纸面文字
        if gray is not None and _is_seal(gray, b):
            continue     # 钤印不画字框
        if frame is not None:
            # 只用左右边界排除版心/书耳；上下不裁，避免漏掉地脚文字
            fx0, _, fx1, _ = frame
            m = 8
            if not (fx0 - m <= b.cx <= fx1 + m):
                continue
        kept.append(b)
    meta = {"med_w": int(med_w), "med_h": int(med_h),
            "n_comp": len(comps), "n_kept": len(kept)}
    return kept, meta


def _merge_split_chars(mask: np.ndarray, boxes: list[CharBox],
                       med_w: float, med_h: float) -> list[CharBox]:
    """把同一字被拆开的部件（如「圖」「齒」）合并回一个框。

    相邻两字（各占一个字身）合并后会超过 1.3 倍字宽/字高，因此不会被误并。
    """
    boxes = sorted(boxes, key=lambda b: (b.y0, b.x0))
    used = [False] * len(boxes)
    out = []
    for i, a in enumerate(boxes):
        if used[i]:
            continue
        cur = a
        used[i] = True
        changed = True
        while changed:
            changed = False
            for j, b in enumerate(boxes):
                if used[j]:
                    continue
                ux0, uy0 = min(cur.x0, b.x0), min(cur.y0, b.y0)
                ux1, uy1 = max(cur.x1, b.x1), max(cur.y1, b.y1)
                uw, uh = ux1 - ux0, uy1 - uy0
                # 大字（标题/人名）的部件合并后可到约两倍字身；相邻两字之间
                # 有 >=0.16 字身的墨距，靠 gap 判据区分，不靠尺寸上限。
                if uw > 2.05 * med_w or uh > 2.05 * med_h:
                    continue
                gx = max(0, max(cur.x0, b.x0) - min(cur.x1, b.x1))
                gy = max(0, max(cur.y0, b.y0) - min(cur.y1, b.y1))
                if gx <= 0.16 * med_w and gy <= 0.16 * med_h:
                    cur = CharBox(ux0, uy0, ux1, uy1)
                    used[j] = True
                    changed = True
        out.append(cur)
    return out


# ---------------------------------------------------------------- 分组

def _v_overlap(a: CharBox, b: CharBox) -> float:
    inter = max(0, min(a.y1, b.y1) - max(a.y0, b.y0))
    return inter / max(1.0, min(a.h, b.h))


def _h_overlap(a: CharBox, b: CharBox) -> float:
    inter = max(0, min(a.x1, b.x1) - max(a.x0, b.x0))
    return inter / max(1.0, min(a.w, b.w))


def _pitch(boxes: list[CharBox], axis: str) -> float:
    """估计列间距：在纵向重叠的相邻字之间取横向中心距的中位数。"""
    ds = []
    for i, a in enumerate(boxes):
        best = None
        for j, b in enumerate(boxes):
            if i == j or _v_overlap(a, b) < 0.45:
                continue
            d = abs(a.cx - b.cx)
            if d > 2 and (best is None or d < best):
                best = d
        if best:
            ds.append(best)
    if not ds:
        return max(20.0, float(np.median([b.w for b in boxes] or [40])))
    return float(np.median(ds))


def _cluster_columns(boxes: list[CharBox], tol: float) -> list[list[CharBox]]:
    cols: list[list[CharBox]] = []
    for b in sorted(boxes, key=lambda b: b.cx):
        placed = False
        for c in cols:
            ccx = sum(x.cx for x in c) / len(c)
            if abs(b.cx - ccx) <= tol:
                c.append(b)
                placed = True
                break
        if not placed:
            cols.append([b])
    return cols


def _split_runs(col: list[CharBox], med_h: float) -> list[list[CharBox]]:
    """同列内按上下墨距切分成段；>0.55 字身视为不同标签/标题与正文。"""
    col = sorted(col, key=lambda b: b.y0)
    runs = [[col[0]]]
    for b in col[1:]:
        gap = b.y0 - runs[-1][-1].y1
        if gap > 0.55 * med_h:
            runs.append([b])
        else:
            runs[-1].append(b)
    return runs


def extract_large_rows(boxes: list[CharBox], med_h: float
                       ) -> tuple[list[Group], list[CharBox]]:
    """先提取「大字横排标题」：字高 >=1.5 倍字身且横向排成一行（>=3 字）。

    这样标题不会被下方同 x 的小字列吸进去（第 6 页标题即此情况）。
    """
    large = [b for b in boxes if b.h >= 1.5 * med_h]
    rest = [b for b in boxes if b.h < 1.5 * med_h]
    rows: list[list[CharBox]] = []
    for b in sorted(large, key=lambda b: b.x0):
        placed = False
        for r in rows:
            def _vo(x):
                vo = max(0, min(x.y1, b.y1) - max(x.y0, b.y0))
                return vo / max(1.0, min(x.h, b.h))
            same = any(_vo(x) >= 0.50 and
                       0.65 <= (b.h / max(1.0, x.h)) <= 1.55 for x in r)
            if not same:
                continue
            nearest = min(r, key=lambda x: min(abs(b.x0 - x.x1), abs(x.x0 - b.x1)))
            gap = min(abs(b.x0 - nearest.x1), abs(nearest.x0 - b.x1))
            if -0.2 * med_h <= gap <= 1.40 * med_h:
                r.append(b)
                placed = True
                break
        if not placed:
            rows.append([b])
    groups = []
    for r in rows:
        if len(r) >= 3:
            groups.append(Group(boxes=sorted(r, key=lambda b: -b.x0), orient="h"))
        else:
            rest.extend(r)
    return groups, rest


def build_groups(boxes: list[CharBox], med_w: float, med_h: float) -> list[Group]:
    large_rows, boxes = extract_large_rows(boxes, med_h)
    pitch = _pitch(boxes, "x")
    tol = max(0.30 * pitch, 0.40 * med_w)
    cols = _cluster_columns(boxes, tol)

    groups: list[Group] = list(large_rows)
    singles: list[CharBox] = []
    for col in cols:
        for run in _split_runs(col, med_h):
            if len(run) == 1:
                singles.append(run[0])
            else:
                groups.append(Group(boxes=sorted(run, key=lambda b: b.y0),
                                    orient="v"))

    # 横排单字行（标题）：>=3 个单字，纵向大部分重叠、x 相邻、间距均匀
    singles.sort(key=lambda b: (b.cy, b.cx))
    rows: list[list[CharBox]] = []
    for b in singles:
        placed = False
        for r in rows:
            def _vo(x):
                vo = max(0, min(x.y1, b.y1) - max(x.y0, b.y0))
                return vo / max(1.0, min(x.h, b.h))
            same_row = any(_vo(x) >= 0.60 and
                           0.70 <= (b.h / max(1.0, x.h)) <= 1.45 for x in r)
            if not same_row:
                continue
            nearest = min(r, key=lambda x: min(abs(b.x0 - x.x1), abs(x.x0 - b.x1)))
            gap = min(abs(b.x0 - nearest.x1), abs(nearest.x0 - b.x1))
            if -0.25 * med_w <= gap <= 1.15 * med_h:
                r.append(b)
                placed = True
                break
        if not placed:
            rows.append([b])

    for r in rows:
        # 横排按古籍习惯从右到左读，字序也按 x 从大到小排
        r = sorted(r, key=lambda b: -b.x0)
        if len(r) >= 3:
            groups.append(Group(boxes=r, orient="h"))
        else:
            for b in r:
                groups.append(Group(boxes=[b], orient="v"))
    return groups


def _bands(prof: np.ndarray, span: float, min_gap: float,
           min_size: float, min_area: int,
           max_size: float | None = None,
           valley: float = 0.02) -> list[tuple[int, int]]:
    """一维投影 → 字符区间：合并小间隙，去掉装饰性小点，超长带按字高拆开。"""
    if prof.size == 0 or prof.max() == 0:
        return []
    thr = max(1, valley * prof.max())
    on = prof > thr
    runs = []
    s = None
    for i, v in enumerate(on):
        if v and s is None:
            s = i
        elif not v and s is not None:
            runs.append((s, i))
            s = None
    if s is not None:
        runs.append((s, len(on)))
    merged = []
    for a, b in runs:
        if merged and a - merged[-1][1] <= min_gap:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    out = []
    for a, b in merged:
        if b - a < min_size:
            continue
        if int(prof[a:b].sum()) < min_area:
            continue
        if max_size and b - a > max_size:
            n = max(2, int(round((b - a) / (max_size / 1.6))))
            step = (b - a) / n
            out.extend((int(a + i * step), int(a + (i + 1) * step)) for i in range(n))
        else:
            out.append((int(a), int(b)))
    return out


def _tight_x(mask: np.ndarray, y0: int, y1: int, x0: int, x1: int,
             pad: int = 2) -> tuple[int, int]:
    sub = mask[y0:y1, x0:x1]
    cols = np.where((sub > 0).any(axis=0))[0]
    if len(cols) == 0:
        return x0, x1
    return max(x0, x0 + int(cols.min()) - pad), min(x1, x0 + int(cols.max()) + 1 + pad)


def refine_groups(mask: np.ndarray, groups: list[Group],
                  med_w: float, med_h: float) -> list[Group]:
    """用列内投影重排每个字的框：纠正错位、补齐被过滤掉的细笔画字。

    竖列若宽度超过 1.5 字身，说明粘连了两列小字，按 x 投影拆成独立列。
    """
    out: list[Group] = []
    for g in groups:
        if g.orient == "h":
            # 大字标题：保留原始紧框，只把同一字的碎框合并（字号规则优先）
            boxes = sorted(g.boxes, key=lambda b: b.x0)
            merged: list[CharBox] = []
            for b in boxes:
                if merged:
                    a = merged[-1]
                    gap = b.x0 - a.x1
                    vo = max(0, min(a.y1, b.y1) - max(a.y0, b.y0))
                    if gap <= 0.25 * med_w and vo >= 0.50 * min(a.h, b.h):
                        merged[-1] = CharBox(min(a.x0, b.x0), min(a.y0, b.y0),
                                             max(a.x1, b.x1), max(a.y1, b.y1))
                        continue
                merged.append(b)
            g.boxes = sorted(merged, key=lambda b: -b.x0)
            out.append(g)
            continue

        prof_x = (mask[g.y0:g.y1, g.x0:g.x1] > 0).sum(axis=0)
        if g.x1 - g.x0 > 1.55 * med_w:
            xbands = _bands(prof_x, g.x1 - g.x0, max(2, 0.10 * med_w),
                            max(10, 0.45 * med_w), 300)
        else:
            xbands = [(0, g.x1 - g.x0)]
        if not xbands:
            xbands = [(0, g.x1 - g.x0)]
        sub_groups = []
        total = 0
        for a, b in xbands:
            xa, xb = g.x0 + a, g.x0 + b
            prof_y = (mask[g.y0:g.y1, xa:xb] > 0).sum(axis=1)
            bands = _bands(prof_y, g.y1 - g.y0, max(2, 0.10 * med_h),
                           max(4, 0.10 * med_h), 180, max_size=1.55 * med_h)
            boxes = []
            for c, d in bands:
                yy0, yy1 = g.y0 + c, g.y0 + d
                tx0, tx1 = _tight_x(mask, yy0, yy1, xa, xb)
                boxes.append(CharBox(tx0, yy0, tx1, yy1))
            if boxes:
                sub_groups.append(Group(boxes=boxes, orient="v"))
                total += len(boxes)
        if sub_groups and total >= len(g.boxes):
            out.extend(sub_groups)
        else:
            out.append(g)
    return out


def dedup_groups(groups: list[Group], med_w: float, med_h: float,
                 iou_thr: float = 0.30) -> list[Group]:
    """去掉重复框：重叠/包含的一对里保留更接近正常字大小的那个。"""
    entries = [(gi, b) for gi, g in enumerate(groups) for b in g.boxes]
    target = med_w * med_h
    drop: set[int] = set()
    for i in range(len(entries)):
        if i in drop:
            continue
        gi, b = entries[i]
        for j in range(i + 1, len(entries)):
            if j in drop:
                continue
            gj, k = entries[j]
            inter = _inter_area(b, k)
            if not inter:
                continue
            union = b.w * b.h + k.w * k.h - inter
            iou = inter / union if union else 0.0
            small, large = (b, k) if b.w * b.h <= k.w * k.h else (k, b)
            contained = inter >= 0.80 * small.w * small.h
            if not contained and iou < iou_thr:
                continue
            if contained:
                # 被完全包住的小框是碎片：保留外框
                drop.add(j if small is k else i)
                continue
            small_ok = (small.w >= 0.50 * med_w and small.h >= 0.50 * med_h)
            if small_ok and abs(small.w * small.h - target) < \
                    abs(large.w * large.h - target):
                drop.add(j if large is k else i)
            else:
                drop.add(j if small is k else i)
    out = []
    for gi, g in enumerate(groups):
        boxes = [b for ei, (gj, b) in enumerate(entries)
                 if gj == gi and ei not in drop]
        if boxes:
            g.boxes = boxes
            out.append(g)
    return out


# ---------------------------------------------------------------- 排序

def order_groups(groups: list[Group], med_h: float) -> list[Group]:
    """标题/横排先行；其余按“从上到下、从右到左”分带排序。"""
    horiz = sorted([g for g in groups if g.orient == "h"], key=lambda g: g.y0)
    vert = [g for g in groups if g.orient == "v"]
    band = max(1.0, 2.2 * med_h)
    vert.sort(key=lambda g: (int(g.y0 // band), -g.cx))
    return horiz + vert


# ---------------------------------------------------------------- 识别

def _crop_rgb(img_rgb: np.ndarray, b: CharBox, pad: int) -> np.ndarray:
    h, w = img_rgb.shape[:2]
    return img_rgb[max(0, b.y0 - pad):min(h, b.y1 + pad),
                   max(0, b.x0 - pad):min(w, b.x1 + pad)]


def _tight_box(g: Group, mask: np.ndarray) -> CharBox:
    """组内墨迹的紧包围盒，避免邻字/钤印墨迹进入识别裁图。"""
    sub = mask[g.y0:g.y1, g.x0:g.x1] > 0
    if not sub.any():
        return CharBox(g.x0, g.y0, g.x1, g.y1)
    cols = np.where(sub.any(axis=0))[0]
    rows = np.where(sub.any(axis=1))[0]
    return CharBox(g.x0 + int(cols.min()), g.y0 + int(rows.min()),
                   g.x0 + int(cols.max()) + 1, g.y0 + int(rows.max()) + 1)


def _crop_group(img_rgb: np.ndarray, g: Group, pad: int) -> np.ndarray:
    h, w = img_rgb.shape[:2]
    return img_rgb[max(0, g.y0 - pad):min(h, g.y1 + pad),
                   max(0, g.x0 - pad):min(w, g.x1 + pad)]


def _merge_tiny_boxes(boxes: list[CharBox], med_w: float,
                      med_h: float) -> list[CharBox]:
    """把同一字的偏旁碎块并回一个字框（并后仍不超过 1.3 字身）。"""
    boxes = [CharBox(b.x0, b.y0, b.x1, b.y1) for b in boxes]
    changed = True
    while changed:
        changed = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                u = CharBox(min(a.x0, b.x0), min(a.y0, b.y0),
                            max(a.x1, b.x1), max(a.y1, b.y1))
                if u.w > 1.30 * med_w or u.h > 1.30 * med_h:
                    continue
                gx = max(a.x0, b.x0) - min(a.x1, b.x1)
                gy = max(a.y0, b.y0) - min(a.y1, b.y1)
                ovx = min(a.x1, b.x1) - max(a.x0, b.x0)
                ovy = min(a.y1, b.y1) - max(a.y0, b.y0)
                near = ((gx <= 0.06 * med_w and ovy >= 0.40 * min(a.h, b.h)) or
                        (gy <= 0.06 * med_h and ovx >= 0.40 * min(a.w, b.w)))
                if near:
                    boxes[i] = u
                    del boxes[j]
                    changed = True
                    break
            if changed:
                break
    return boxes


def _boxes_from_comps(comps: list[CharBox], bbox, med_w: float,
                      med_h: float) -> list[CharBox]:
    """取组内“字大小”的连通块，作为逐字框（用于修正横条切片框）。"""
    x0, y0, x1, y1 = bbox
    cs = [c for c in comps
          if max(c.w, c.h) <= 1.30 * med_h and min(c.w, c.h) >= 0.15 * med_h
          and c.w * c.h >= 0.03 * med_w * med_h
          and c.x0 >= x0 - 0.15 * med_w and c.x1 <= x1 + 0.15 * med_w
          and c.y0 >= y0 - 0.15 * med_h and c.y1 <= y1 + 0.15 * med_h]
    cs = _merge_tiny_boxes(cs, med_w, med_h)
    return [c for c in cs if max(c.w, c.h) >= 0.45 * med_h]


def _label_count(g: Group, comps: list[CharBox], med_w: float,
                 med_h: float) -> int | None:
    """短标签应切成几个字：先看干净连通块，再看压缩行书的高度比例。

    · 两个等高、字大小的连通块 → 2 字（如「祖考」「盤香」）；
    · 单个宽大于高的连通块 → 行书两个字并写在一起；
    · 其余按标签高度 / 压缩字高（0.68 字身）估算，只用于明显压扁的标签。
    """
    h = g.y1 - g.y0
    clean = [c for c in comps
             if max(c.w, c.h) >= 0.62 * med_h
             and c.w * c.h >= 0.25 * med_w * med_h]
    if len(clean) == 2:
        h1, h2 = sorted(max(c.w, c.h) for c in clean)
        if h1 >= 0.75 * med_h and (h2 - h1) <= 0.35 * h2:
            return 2
    if len(clean) == 1:
        c = clean[0]
        if c.w >= 1.35 * c.h and c.h <= 1.05 * med_h:
            return 2
    if h >= 1.70 * med_h:
        return min(3, max(2, int(round(h / (0.68 * med_h)))))
    return None


def _is_sliced_group(g: Group, med_w: float, med_h: float) -> bool:
    """组内框是不是“等厚横条”——多半是把小字/竖列按字数切碎了。"""
    if len(g.boxes) < 2:
        return False
    span = (g.y1 - g.y0) if g.orient == "v" else (g.x1 - g.x0)
    dims = [b.h if g.orient == "v" else b.w for b in g.boxes]
    if not dims:
        return False
    unit = med_h if g.orient == "v" else med_w
    uniform = (max(dims) - min(dims)) <= max(3.0, 0.10 * max(dims))
    # 只有明显矮于 0.70 字身的等厚条才判定为切片；正常小字行书约 0.75–1 字身
    small = max(dims) <= 0.70 * unit
    return span >= 1.25 * unit and uniform and small


def _align_text(text: str, n: int) -> list[str]:
    """把识别文字对齐到 n 个字框；对不上就尽量给，缺的留空。"""
    text = clean_ocr(text)
    if not text:
        return [""] * n
    if len(text) == n:
        return list(text)
    out = [""] * n
    sm = difflib.SequenceMatcher(None, text, "　" * n, autojunk=False)
    # 简单按比例均摊（仅供展示/复核，字数不一致会进入 report）
    for i in range(n):
        j = int(round(i * len(text) / n))
        out[i] = text[j] if j < len(text) else ""
    return out


def _equal_split_boxes(g: Group, n: int, med_w: float, med_h: float,
                       bbox: CharBox | None = None) -> list[CharBox]:
    """按识别出的字数等分该列的框（小字标签投影切不动时的兜底）。

    bbox 传墨迹紧包围盒时，切出来的框不会把检测区域里的空白/邻字包进来。
    """
    if bbox is not None:
        x0, y0, x1, y1 = bbox.x0, bbox.y0, bbox.x1, bbox.y1
    else:
        x0, y0, x1, y1 = g.x0, g.y0, g.x1, g.y1
    if g.orient == "v":
        h = (y1 - y0) / n
        return [CharBox(x0, int(round(y0 + i * h)), x1,
                        int(round(y0 + (i + 1) * h))) for i in range(n)]
    w = (x1 - x0) / n
    # 横排从右到左
    return [CharBox(int(round(x1 - (i + 1) * w)), y0,
                    int(round(x1 - i * w)), y1) for i in range(n)]


def _cell_ok(g: Group, n: int, med_w: float, med_h: float) -> bool:
    """按字数等分后，每格是否仍有半个字身的尺寸（防止切成横条压字）。"""
    if n < 1:
        return False
    if g.orient == "v":
        return (g.y1 - g.y0) / n >= 0.55 * med_h
    return (g.x1 - g.x0) / n >= 0.55 * med_w


def _n_plausible(g: Group, n: int, mask: np.ndarray | None,
                 med_w: float, med_h: float) -> bool:
    """识别出的字数是否与这一列的几何/墨量相符（防模型幻觉导致框爆炸）。"""
    if n < 1 or n > 64:
        return False
    if g.orient == "v":
        limit = int((g.y1 - g.y0) / (0.42 * med_h)) + 1
    else:
        limit = int((g.x1 - g.x0) / (0.42 * med_w)) + 1
    if n > limit:
        return False
    if mask is not None:
        bx0 = max(0, min(b.x0 for b in g.boxes))
        bx1 = min(mask.shape[1], max(b.x1 for b in g.boxes))
        area = float((mask[g.y0:g.y1, bx0:bx1] > 0).sum())
        bbox_area = max(1.0, (bx1 - bx0) * (g.y1 - g.y0))
        if area / bbox_area <= 0.30:      # 深底反色列整块都是墨，墨量估计不可用
            unit = max(1.0, 0.18 * med_w * med_h)
            est = area / unit
            # 只拦“墨量明显多于字数”（把多字块当一个字）；低对比页墨量偏低不拦
            if est > 1.8 * n:
                return False
    return True


def recognize_groups(groups: list[Group], img_rgb: np.ndarray, client_v,
                     client_h=None, pad: int = 8,
                     med_w: float = 70, med_h: float = 70,
                     mask: np.ndarray | None = None) -> None:
    """竖列用 BiMai 整列；横排逐字识别（每字再取一次整行第二意见）。

    OCR 结果字数与几何框数不一致时，以识别字数为准等分该列（通用兜底），
    但需通过几何+墨量约束，避免模型幻觉把一列拆成几十个框。
    """
    from concurrent.futures import ThreadPoolExecutor

    def _read_vertical(g: Group):
        n = len(g.boxes)
        gb = _tight_box(g, mask) if mask is not None else g
        # 单字用单字提示；2–3 字短标签（多为行书连写）用 BIMAI 提示最稳；
        # 长列用整列提示。
        big = (g.x1 - g.x0) > 1.30 * med_w or (g.y1 - g.y0) > 1.30 * med_h
        prompt = CHAR_PROMPT if (n == 1 and not big) else BIMAI_PROMPT
        try:
            for p in (pad, pad + 8):
                crop = _crop_rgb(img_rgb, gb, p)
                if crop.shape[0] < 0.90 * med_h:      # 小字放大后再识别
                    crop = cv2.resize(crop, None, fx=2.0, fy=2.0,
                                      interpolation=cv2.INTER_CUBIC)
                raw = client_v.chat(prompt, crop)
                text = clean_ocr(raw)
                if text:
                    if n == 1:
                        text = text[:1]          # 单字列只取第一个字
                    elif len(text) > n + 2:
                        text = text[:n + 2]      # 防止幻觉长文本
                    return g, text, ""
            return g, "", "empty"
        except Exception as e:
            return g, "", f"ocr_error:{e}"

    def _read_char(args):
        g, b = args
        crop = _crop_rgb(img_rgb, b, 6)
        try:
            raw = client_v.chat(BIMAI_PROMPT, crop)
            t = clean_cjk(raw)
            return t[0] if t else ""
        except Exception:
            return ""

    vertical = [g for g in groups if g.orient == "v"]
    horizontal = [g for g in groups if g.orient != "v"]
    # llama-server 有 4 个并发槽；3 路并发把整页识别时间压到约 1/3
    if vertical:
        with ThreadPoolExecutor(max_workers=3) as ex:
            for g, text, err in ex.map(_read_vertical, vertical):
                if err:
                    g.note = err
                n_text = len(clean_text(text))
                nb = len(g.boxes)
                diff = abs(n_text - nb)
                landscape = ((g.x1 - g.x0) > 1.25 * med_w and
                             (g.y1 - g.y0) < 1.60 * med_h)
                unk = text.count("□")
                big_ok = (n_text >= 4 and nb >= 4 and
                          unk <= 0.30 * max(1, n_text) and
                          diff <= 0.25 * max(n_text, nb))
                small_ok = diff <= 2
                max_w = (2.6 * med_w if (g.y1 - g.y0) > 3 * med_h
                         else 1.6 * med_w)
                # 行书小标签常比字宽：只要每个字格高不低于半字身、且整块
                # 明显高于一个字，就允许按识别字数等分（否则会叠压相邻字）。
                tall_label = ((g.y1 - g.y0) >= 1.30 * med_h and
                              _cell_ok(g, n_text, med_w, med_h))
                if n_text >= 2 and n_text != nb and not landscape and \
                   (big_ok or small_ok) and \
                   ((g.x1 - g.x0) <= max_w or tall_label) and \
                   _cell_ok(g, n_text, med_w, med_h) and \
                   _n_plausible(g, n_text, mask, med_w, med_h):
                    tb = _tight_box(g, mask) if mask is not None else None
                    g.boxes = _equal_split_boxes(g, n_text, med_w, med_h, tb)
                chars = _align_text(text, len(g.boxes))
                if n_text != len(g.boxes):
                    g.note = (g.note + f" len{n_text}!={len(g.boxes)}").strip()
                g.text = "".join(chars)

    def _ocr_boxes(gs):
        """按单个字框重新识别文字（重切过的组用）。"""
        if client_v is None or not gs:
            return
        jobs = [(g, b) for g in gs for b in g.boxes]
        with ThreadPoolExecutor(max_workers=3) as ex:
            texts = list(ex.map(_read_char, jobs))
        k = 0
        for g in gs:
            chars = []
            for _ in g.boxes:
                chars.append(texts[k])
                k += 1
            g.text = "".join(chars)

    def _resegment_sliced():
        """等厚横条框改成按连通块逐字重切（小字/行书标签被切成条的修正）。"""
        if mask is None:
            return
        comps = _components(mask)
        changed = []
        for g in vertical:
            if not _is_sliced_group(g, med_w, med_h):
                continue
            cb = _boxes_from_comps(comps, (g.x0, g.y0, g.x1, g.y1),
                                   med_w, med_h)
            if not (2 <= len(cb) <= 12) or len(cb) == len(g.boxes):
                continue
            dx = max(c.x1 for c in cb) - min(c.x0 for c in cb)
            dy = max(c.y1 for c in cb) - min(c.y0 for c in cb)
            if dy >= dx:
                g.boxes = sorted(cb, key=lambda b: b.y0)
                g.orient = "v"
            else:
                g.boxes = sorted(cb, key=lambda b: -b.x0)
                g.orient = "h"
            g.text = ""
            g.note = (g.note + " reseg").strip()
            changed.append(g)
        _ocr_boxes(changed)

    _resegment_sliced()

    # 与相邻同排标签对齐字数：祖先牌位“考/妣”成对，同一排标签字数一致。
    # 用相邻标签文本作为提示，让 BiMai 复核短标签，避免连写小字被并成一框。
    def _hint_pass():
        cand_map = {}
        for g in vertical:
            if len(g.boxes) > 2 or (g.y1 - g.y0) < 1.3 * med_h:
                continue
            if len(clean_ocr(g.text)) >= 3:
                continue
            cands = []
            for h in vertical:
                if h is g or len(h.boxes) < 3:
                    continue
                yo = max(0, min(h.y1, g.y1) - max(h.y0, g.y0))
                if yo < 0.5 * min(h.h if hasattr(h, 'h') else h.y1 - h.y0,
                                  g.y1 - g.y0):
                    continue
                if abs(h.x0 - g.x0) > 2.5 * med_w:
                    continue
                t = clean_ocr(h.text)
                if len(t) < 3:
                    continue
                cands.append(t)
                if t[-1] in "考妣":
                    cands.append(t[:-1] + ("妣" if t[-1] == "考" else "考"))
            if not cands:
                continue
            gb = _tight_box(g, mask) if mask is not None else g
            for cand in dict.fromkeys(cands):
                try:
                    raw = client_v.chat(COLUMN_HINT_PROMPT.format(line=cand),
                                        _crop_rgb(img_rgb, gb, 10))
                except Exception:
                    continue
                t = clean_ocr(raw)
                if len(t) == len(cand) and _cell_ok(g, len(cand), med_w, med_h) and (
                        t == cand or
                        difflib.SequenceMatcher(None, t, cand).ratio() >= 0.60):
                    tb = _tight_box(g, mask) if mask is not None else None
                    g.boxes = _equal_split_boxes(g, len(cand), med_w, med_h, tb)
                    g.text = cand
                    g.note = (g.note + " hint").strip()
                    cand_map[id(g)] = cand
                    break

    def _fix_kaobi_pairs():
        """成对牌位（考/妣）：若相邻两列识别成同一串，按右考左妣纠正。"""
        for i, a in enumerate(vertical):
            ta = clean_ocr(a.text)
            if len(ta) < 2 or ta[-1] not in "考妣":
                continue
            for b in vertical:
                if b is a:
                    continue
                tb2 = clean_ocr(b.text)
                if tb2 != ta:
                    continue
                yo = max(0, min(a.y1, b.y1) - max(a.y0, b.y0))
                if yo < 0.5 * min(a.y1 - a.y0, b.y1 - b.y0):
                    continue
                if abs(a.x0 - b.x0) > 2.5 * med_w:
                    continue
                right, left = (a, b) if a.x0 > b.x0 else (b, a)
                if len(clean_ocr(right.text)) == len(right.boxes):
                    right.text = clean_ocr(right.text)[:-1] + "考"
                if len(clean_ocr(left.text)) == len(left.boxes):
                    left.text = clean_ocr(left.text)[:-1] + "妣"
                right.note = (right.note + " kaobi").strip()
                left.note = (left.note + " kaobi").strip()

    def _align_short_labels():
        """短标签兜底：优先按连通块逐字切；切不开的压缩行书标签按高度估字数。

        绝不按相邻标签的字数改几何（旧版会把「盤香」切成六条、把单字
        「玆」切成五条，造成框压字）。每格仍须有半个字身。
        """
        lb_comps = _components(mask) if mask is not None else []
        for g in vertical:
            if len(g.boxes) > 2 or (g.y1 - g.y0) < 1.3 * med_h:
                continue
            changed = False
            cb = _boxes_from_comps(lb_comps, (g.x0, g.y0, g.x1, g.y1),
                                   med_w, med_h) if lb_comps else []
            n = _label_count(g, cb, med_w, med_h)
            if n and n != len(g.boxes) and _cell_ok(g, n, med_w, med_h):
                if len(cb) == n:
                    g.boxes = sorted(cb, key=lambda b: b.y0)
                else:
                    tb = _tight_box(g, mask) if mask is not None else None
                    g.boxes = _equal_split_boxes(g, n, med_w, med_h, tb)
                g.orient = "v"
                changed = True
            if changed:
                g.text = ""
                g.note = (g.note + " label_split").strip()
                _ocr_boxes([g])
            n = len(g.boxes)
            t = clean_ocr(g.text) or ""
            if len(t) > n:
                t = t[:n]
            g.text = (t + "□" * n)[:n]

    _align_short_labels()



    char_jobs = [(g, b) for g in horizontal for b in g.boxes]
    if char_jobs:
        with ThreadPoolExecutor(max_workers=3) as ex:
            texts = list(ex.map(_read_char, char_jobs))
        k = 0
        for g in horizontal:
            chars = []
            for _ in g.boxes:
                chars.append(texts[k]); k += 1
            g.text = "".join(chars)
            if client_h is not None:
                try:
                    raw = client_h.chat(
                        "图中是一行横排古籍文字。请严格按从上到下、从右到左的古籍习惯，"
                        "逐字输出这一行文字，只输出文字本身，不要标点、不要解释。",
                        _crop_group(img_rgb, g, 8))
                    g.alt = clean_text(raw)
                except Exception:
                    pass


def repair_coverage(groups: list[Group], seeds: list[CharBox],
                    mask: np.ndarray, med_w: float, med_h: float) -> int:
    """漏框自愈：没被框包住的字块，扩最近框或补一个框（文字留空待校）。"""
    boxes = [b for g in groups for b in g.boxes]
    added = 0
    for sd in seeds:
        if _covered_frac(sd, boxes, mask) >= 0.85:
            continue
        best, best_i = None, 0.0
        for b in boxes:
            it = _inter_area(sd, b)
            if it > best_i:
                best, best_i = b, it
        if best is not None and best_i >= 0.25 * sd.w * sd.h:
            u = CharBox(min(best.x0, sd.x0), min(best.y0, sd.y0),
                        max(best.x1, sd.x1), max(best.y1, sd.y1))
            if u.w <= 1.60 * med_w and u.h <= 1.60 * med_h:
                best.x0, best.y0, best.x1, best.y1 = u.x0, u.y0, u.x1, u.y1
                boxes = [b for g in groups for b in g.boxes]
                continue
        groups.append(Group(boxes=[CharBox(sd.x0, sd.y0, sd.x1, sd.y1)],
                            orient="v", text="", note="auto_box"))
        boxes.append(sd)
        added += 1
    return added


def cleanup_overlap_boxes(groups: list[Group], med_w: float = 70,
                         med_h: float = 70, iou_thr: float = 0.30
                         ) -> list[Group]:
    """识别后清理重叠框：同一位置重复框保留更完整（框更多）的一组。"""
    all_boxes = [b for g in groups for b in g.boxes]
    narrow = [b for b in all_boxes if b.w <= 1.20 * med_w]
    order = sorted(range(len(groups)), key=lambda i: -len(groups[i].boxes))
    kept: list[CharBox] = []
    out_by_idx = {}
    for i in order:
        g = groups[i]
        chars = list(g.text or "")
        nb, nc = [], []
        for j, b in enumerate(g.boxes):
            dup = False
            if b.w > 1.35 * med_w:
                for k in narrow:
                    inter = _inter_area(b, k)
                    if inter >= 0.20 * k.w * k.h:
                        dup = True
                        break
            if dup:
                continue
            for k in kept:
                inter = _inter_area(b, k)
                if not inter:
                    continue
                union = b.w * b.h + k.w * k.h - inter
                if inter / union >= iou_thr or inter >= 0.80 * b.w * b.h:
                    dup = True
                    break
            if not dup:
                nb.append(b)
                nc.append(chars[j] if j < len(chars) else "")
        if nb:
            g.boxes = nb
            if g.text:
                g.text = "".join(nc)
            out_by_idx[i] = g
            kept.extend(nb)
    return [out_by_idx[i] for i in range(len(groups)) if i in out_by_idx]


# ---------------------------------------------------------------- 生成结果

def _to_page_coord(b: CharBox, sx: float, sy: float, margin: float = 1.5) -> list[float]:
    return [round(b.x0 / sx - margin, 1), round(b.y0 / sy - margin, 1),
            round(b.x1 / sx + margin, 1), round(b.y1 / sy + margin, 1)]


def build_result(groups: list[Group], page: dict, img_w: int, img_h: int) -> dict:
    sx = img_w / float(page["width"])
    sy = img_h / float(page["height"])
    lines = []
    for g in groups:
        words = []
        chars = list(g.text) if g.text else [""] * len(g.boxes)
        if len(chars) != len(g.boxes):
            chars = (chars + [""] * len(g.boxes))[:len(g.boxes)]
        for b, ch in zip(g.boxes, chars):
            words.append({
                "position": _to_page_coord(b, sx, sy),
                "text": ch, "wordFlag": g.flag, "wordType": "Common",
                "score": 100, "choices": "", "scores": [],
            })
        if words:
            words[-1]["isLineEnd"] = True
            lines.append({
                "position": [min(w["position"][0] for w in words),
                             min(w["position"][1] for w in words),
                             max(w["position"][2] for w in words),
                             max(w["position"][3] for w in words)],
                "words": words,
            })
    out = {k: v for k, v in page.items() if k != "lines"}
    out["lines"] = lines
    return out


# ---------------------------------------------------------------- 自检与渲染

def _inter_area(a: CharBox, b: CharBox) -> int:
    ix = min(a.x1, b.x1) - max(a.x0, b.x0)
    iy = min(a.y1, b.y1) - max(a.y0, b.y0)
    return ix * iy if ix > 0 and iy > 0 else 0


def validate(groups: list[Group], img_gray: np.ndarray, mask: np.ndarray,
             meta: dict, comps: list[CharBox] | None = None,
             check_text: bool = True,
             char_comps: list[CharBox] | None = None) -> dict:
    """返回自检报告：漏框、一框多字、框重叠、空字、字数不符。

    以检测出的字块为基准做几何判定（不逐像素扫描整页，避免超慢）。
    """
    med_w, med_h = meta.get("med_w", 60), meta.get("med_h", 60)
    if comps is None:
        comps, _ = filter_chars(mask, _components(mask))
        comps = _merge_split_chars(mask, comps, med_w, med_h)

    boxes = [b for g in groups for b in g.boxes]

    # 漏框：字块的墨迹没有被“字框并集”覆盖 ≥80%（逐字块局部栅格，速度快）
    missing = []
    for c in comps:
        if c.h < 0.25 * med_h and c.w > 0.90 * med_w:
            continue           # 极细横线残段，不算漏字
        if c.w < 0.25 * med_w:
            continue           # 竖细碎线
        crop = mask[c.y0:c.y1, c.x0:c.x1] > 0
        if not crop.any():
            continue
        cov = np.zeros_like(crop, dtype=bool)
        for b in boxes:
            ix0, iy0 = max(c.x0, b.x0), max(c.y0, b.y0)
            ix1, iy1 = min(c.x1, b.x1), min(c.y1, b.y1)
            if ix1 > ix0 and iy1 > iy0:
                cov[iy0 - c.y0:iy1 - c.y0, ix0 - c.x0:ix1 - c.x0] = True
        frac = float((crop & cov).sum()) / float(crop.sum())
        if frac < 0.80:
            missing.append({"box": c.as_tuple(), "covered": round(frac, 2)})

    # 一框多字：一个框内含有 ≥2 个完整字块（用严格字块，不用宽松种子）
    chars = char_comps if char_comps is not None else comps
    multi = []
    for b in boxes:
        cnt = 0
        for c in chars:
            if not (0.55 * med_w <= c.w <= 1.55 * med_w and
                    0.55 * med_h <= c.h <= 1.55 * med_h):
                continue
            if c.x0 >= b.x0 - 2 and c.y0 >= b.y0 - 2 and \
               c.x1 <= b.x1 + 2 and c.y1 <= b.y1 + 2:
                cnt += 1
        if cnt >= 2:
            multi.append({"box": b.as_tuple(), "n_comps": cnt})

    # 框重叠（IoU>0.18）
    overlaps = []
    flat = sorted(boxes, key=lambda b: b.x0)
    for i in range(len(flat)):
        for j in range(i + 1, len(flat)):
            a, b = flat[i], flat[j]
            if b.x0 >= a.x1:
                break
            inter = _inter_area(a, b)
            if not inter:
                continue
            union = a.w * a.h + b.w * b.h - inter
            if union > 0 and inter / union > 0.18:
                overlaps.append((a.as_tuple(), b.as_tuple(), round(inter / union, 2)))

    empties = []
    len_mismatch = []
    unknown = []
    if check_text:
        for g in groups:
            if not g.text or any(c == "" for c in g.text):
                empties.append({"x": g.x0, "y": g.y0, "text": g.text,
                                "note": g.note})
            if len(clean_text(g.text)) != len(g.boxes):
                len_mismatch.append({"x": g.x0, "y": g.y0, "text": g.text,
                                     "n_boxes": len(g.boxes)})
            if "□" in (g.text or ""):
                unknown.append({"x": g.x0, "y": g.y0, "text": g.text})

    geom_ok = not missing and not multi and not overlaps
    text_ok = (not empties and not len_mismatch and not unknown) if check_text else True
    ok = geom_ok and text_ok
    return {
        "ok": ok, "geom_ok": geom_ok, "text_ok": text_ok,
        "n_groups": len(groups), "n_words": len(boxes),
        "missing": missing, "multi": multi, "overlaps": overlaps,
        "empties": empties, "len_mismatch": len_mismatch, "unknown": unknown,
        "median": [med_w, med_h],
    }


_FLAG_COLORS = {"Big": (0, 0, 255), "LeftSmall": (0, 200, 255),
                "RightSmall": (255, 120, 0)}


def render_overlay(img: Image.Image, groups: list[Group], path: Path,
                   show_text: bool = True) -> None:
    a = np.array(img.convert("RGB"))
    for gi, g in enumerate(groups):
        color = _FLAG_COLORS.get(g.flag, (0, 0, 255))
        for bi, b in enumerate(g.boxes):
            cv2.rectangle(a, (b.x0, b.y0), (b.x1, b.y1), color, 2)
        if show_text:
            ch = g.text or f"#{gi}"
            y = max(14, g.y0 - 4)
            cv2.putText(a, ch, (g.x0, y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, (0, 128, 0), 1, cv2.LINE_AA)
            cv2.putText(a, str(gi), (g.x1 + 2, g.y0 + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 0, 180), 1, cv2.LINE_AA)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(a).save(path, quality=92)


def groups_from_report(rep: dict) -> list[Group]:
    """从 probe/run 写出的报告 JSON 还原 groups（用于审核通过后免重跑 OCR 落库）。"""
    groups = []
    for gd in rep.get("groups") or []:
        if "auto_box" in (gd.get("note") or "") and not (gd.get("text") or "").strip():
            continue        # 自动补的空框不落库（避免重框/空字）
        boxes = [CharBox(*[int(round(v)) for v in b]) for b in gd.get("boxes") or []]
        if not boxes:
            continue
        boxes.sort(key=lambda b: b.y0) if gd.get("orient") == "v" \
            else boxes.sort(key=lambda b: -b.x0)
        groups.append(Group(boxes=boxes, orient=gd.get("orient", "v"),
                            text=gd.get("text") or "", note=gd.get("note") or ""))
    return groups


def run_from_groups(img: Image.Image, page: dict, groups: list[Group],
                    ink_thr: int = 135) -> tuple[dict, dict, dict]:
    """不重跑 OCR，按已有 groups 生成页面结果并自检。"""
    gray = load_gray(img)
    paper = paper_bbox(gray)
    frame = frame_bbox(gray, paper, ink_thr)
    mask = text_mask(gray, ink_thr=ink_thr)
    px0, py0, px1, py1 = paper
    inside = np.zeros_like(mask)
    inside[py0:py1, px0:px1] = mask[py0:py1, px0:px1]
    comps = _components(inside)
    med_w, med_h = estimate_char_size(comps)
    for c in comps:            # 钤印不参与切字/识别（避免多出印章上的字）
        if 0.8 * med_w <= max(c.w, c.h) <= 1.8 * med_h and _is_seal(gray, c):
            inside[c.y0:c.y1, c.x0:c.x1] = 0
    seeds = seed_boxes(inside, comps, med_w, med_h, frame=frame, gray=gray)
    clean = mask_from_boxes(inside, seeds)
    strict, _ = filter_chars(inside, comps, med_w, med_h, frame=frame, gray=gray)
    strict = _merge_split_chars(inside, strict, med_w, med_h)
    meta = {"med_w": int(med_w), "med_h": int(med_h),
            "paper": list(paper), "frame": list(frame) if frame else None}
    groups = dedup_groups(groups, med_w, med_h)
    groups = drop_sliver_boxes(groups, med_w, med_h)
    groups = order_groups(groups, med_h)
    result_page = build_result(groups, page, img.width, img.height)
    val_seeds = [s for s in seeds if _char_sized(s, med_w, med_h)]
    report = validate(groups, gray, clean, meta, comps=val_seeds,
                      check_text=True, char_comps=strict)
    return result_page, groups, report


def run_page(img: Image.Image, page: dict, client_v, client_h=None,
             ink_thr: int = 135, include_outside_frame: bool = False,
             use_det: bool = True, det_limit_side_len: int = 1600
             ) -> tuple[dict, list[Group], dict, dict]:
    """完整流程；返回 (page_result, groups, validation, meta)。"""
    gray = load_gray(img)
    img_rgb = np.asarray(img.convert("RGB"))
    paper = paper_bbox(gray)
    frame = None if include_outside_frame else frame_bbox(gray, paper, ink_thr)
    mask = text_mask(gray, ink_thr=ink_thr)
    px0, py0, px1, py1 = paper
    inside = np.zeros_like(mask)
    inside[py0:py1, px0:px1] = mask[py0:py1, px0:px1]

    comps = _components(inside)
    med_w, med_h = estimate_char_size(comps)
    for c in comps:            # 钤印不参与切字/识别（避免多出印章上的字）
        if 0.8 * med_w <= max(c.w, c.h) <= 1.8 * med_h and _is_seal(gray, c):
            inside[c.y0:c.y1, c.x0:c.x1] = 0
    seeds = seed_boxes(inside, comps, med_w, med_h, frame=frame, gray=gray)
    clean = mask_from_boxes(inside, seeds)
    meta = {"med_w": int(med_w), "med_h": int(med_h),
            "n_comp": len(comps), "n_seeds": len(seeds),
            "paper": list(paper), "frame": list(frame) if frame else None}

    strict, _ = filter_chars(inside, comps, med_w, med_h, frame=frame, gray=gray)
    strict = _merge_split_chars(inside, strict, med_w, med_h)

    regions = None
    if use_det:
        try:
            from . import textdet
            regions = textdet.detect_regions(img_rgb,
                                             limit_side_len=det_limit_side_len)
        except Exception as e:      # 检测层不可用时退回形态学切分
            meta["det_error"] = str(e)
    if regions:
        meta["n_regions"] = len(regions)
        # 区域已由检测层确定为文字区，区域内用去线后的原始墨迹切字（更贴合字形）
        groups = groups_from_regions(inside, regions, med_w, med_h, frame)
    else:
        meta["n_regions"] = 0
        groups = detect_groups(clean, med_w, med_h)
    groups = drop_suspicious(groups, med_w, med_h)
    groups = drop_illustration(groups, inside, med_w, med_h)
    meta["n_filled"] = fill_missing(groups, seeds, clean, med_w, med_h)
    groups = dedup_groups(groups, med_w, med_h)
    groups = split_sparse_groups(groups, med_h)
    groups = split_tall_boxes(groups, inside, med_w, med_h)
    groups = order_groups(groups, med_h)
    recognize_groups(groups, img_rgb, client_v, client_h,
                     med_w=med_w, med_h=med_h, mask=inside)
    groups = cleanup_overlap_boxes(groups, med_w, med_h)
    val_seeds0 = [s for s in seeds if _char_sized(s, med_w, med_h)]
    meta["n_repaired"] = repair_coverage(groups, val_seeds0, clean, med_w, med_h)
    groups = drop_illustration(groups, inside, med_w, med_h)
    groups = merge_sliver_strips(groups, comps, med_w, med_h)
    groups = normalize_small_labels(groups, comps, med_w, med_h)
    groups = recut_groups(groups, inside, med_w, med_h)
    groups = complete_uncovered(groups, inside, med_w, med_h, frame=frame)
    groups = drop_stroke_boxes(groups, inside, med_w, med_h)
    before = {id(g): g.note for g in groups}
    groups = split_tall_boxes(groups, inside, med_w, med_h)
    changed = [g for g in groups if before.get(id(g)) != g.note]
    ocr_box_texts(changed, img_rgb, client_v)
    fill = [g for g in groups if (g.text or "") and set(g.text) <= {"□"}]
    ocr_box_texts(fill, img_rgb, client_v)
    groups = cleanup_overlap_boxes(groups, med_w, med_h, iou_thr=0.40)
    if client_v is not None:       # 没跑 OCR 时无法区分“未知框”和“正常框”
        groups = drop_unknown_overlaps(groups, thr=0.25)
    groups = drop_sliver_boxes(groups, med_w, med_h)
    for g in groups:            # 未识别出字的框按平台惯例记「□」
        if not (g.text or "").strip():
            g.text = "□" * len(g.boxes)
    groups = order_groups(groups, med_h)
    result_page = build_result(groups, page, img.width, img.height)
    val_seeds = [s for s in seeds if _char_sized(s, med_w, med_h)]
    report = validate(groups, gray, clean, meta, comps=val_seeds,
                      check_text=client_v is not None, char_comps=strict)
    return result_page, groups, report, meta
