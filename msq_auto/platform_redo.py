# -*- coding: utf-8 -*-
"""platform_redo.py —— 以平台自带识别为底稿，只补平台不做的人工项。

流程：
  1. POST /api/ocrResults/manualReOCROne   （V2 古籍 / 不增强 / 竖排 / R1）
  2. 每行最后一个字写 isLineEnd=true       （等同平台「每行末字加换行」按钮）
  3. 同字号相邻字之间约一个字高的空隙补空白框 text=" "
  4. 交给 run.py 加密保存并回读校验

不使用任何本地 OCR 模型，框和字全部来自平台。
"""
from __future__ import annotations

import json
from statistics import median

import numpy as np
import requests
from scipy import ndimage

from . import api

RESULT_KEYS = ("correctAngle", "direction", "name", "order", "page",
               "remainAmount", "size", "timeTake", "zoom")


def reocr(token: str, book_id, page_num: int, direction: int = 0,
          enhance: int = 0, det_model: int = 1, cls_model: int = 0,
          timeout: int = 300) -> dict:
    """调用平台重新识别，返回可直接保存的 result 对象。"""
    body = {
        "bookId": str(book_id), "pageNum": str(page_num),
        "direction": direction, "original": 0, "imgEnhance": enhance,
        "detModelId": det_model, "clsModelId": cls_model, "isTiltCorrection": 0,
    }
    r = requests.post(f"{api.BASE}/api/ocrResults/manualReOCROne", json=body,
                      headers=api._headers(token), timeout=timeout)
    r.raise_for_status()
    data = r.json()
    files = data.get("files") or (data.get("data") or {}).get("files") or []
    if not files:
        raise RuntimeError(f"重新识别无返回：{json.dumps(data, ensure_ascii=False)[:300]}")
    f = files[0]
    return {k: f[k] for k in RESULT_KEYS if k in f}


def add_line_ends(result: dict) -> int:
    """每行最后一个字加换行标识（竖排取最下，横排取最右）。

    平台按钮按数组末字标；V2 在图表页把多个小列并进同一 line，数组末字可能是
    上方标签，所以这里按几何位置取真正的最末字。
    """
    page = result.get("page") or {}
    horizontal = page.get("direction") == "H"
    n = 0
    for line in page.get("lines") or []:
        words = [w for w in (line.get("words") or []) if w.get("position")]
        for w in words:
            w.pop("isLineEnd", None)
        if not words:
            continue
        last = (max(words, key=lambda w: w["position"][2]) if horizontal
                else max(words, key=lambda w: w["position"][3]))
        last["isLineEnd"] = True
        n += 1
    return n


def _size(words) -> float:
    hs = [w["position"][3] - w["position"][1] for w in words if w.get("position")]
    return median(hs) if hs else 0.0


def _ink_mask(arr: np.ndarray) -> np.ndarray:
    """深色墨 + 红色批点/圆圈都算墨。"""
    r = arr[..., 0].astype(np.int32)
    g = arr[..., 1].astype(np.int32)
    b = arr[..., 2].astype(np.int32)
    lum = (r * 299 + g * 587 + b * 114) // 1000
    dark = lum < 110
    red = (r > 90) & (r - g > 35) & (r - b > 35)
    return ndimage.binary_closing(dark | red, structure=np.ones((2, 2), dtype=bool))


def _classify_gap(arr: np.ndarray, sx: float, sy: float, gap, cw: float, ch: float,
                  horizontal: bool):
    """看空隙里是什么：blank / one / circle / missing / skip。"""
    if horizontal:
        ctx = [gap[0] - 0.10 * cw, gap[1] - 0.60 * ch,
               gap[2] + 0.10 * cw, gap[3] + 0.60 * ch]
    else:
        ctx = [gap[0] - 0.60 * cw, gap[1] - 0.10 * ch,
               gap[2] + 0.60 * cw, gap[3] + 0.10 * ch]
    x0 = max(0, int(ctx[0] * sx)); y0 = max(0, int(ctx[1] * sy))
    x1 = min(arr.shape[1], int(ctx[2] * sx)); y1 = min(arr.shape[0], int(ctx[3] * sy))
    if x1 <= x0 or y1 <= y0:
        return "skip", None, 0.0
    crop = arr[y0:y1, x0:x1]
    mask = _ink_mask(crop)
    rr = crop[..., 0].astype(np.int32); gg = crop[..., 1].astype(np.int32)
    bb = crop[..., 2].astype(np.int32)
    red_mask = (rr > 90) & (rr - gg > 35) & (rr - bb > 35)
    h, w = mask.shape
    if mask.sum() < 6:
        return "blank", gap, 0.0
    # 空隙在 crop 内的像素范围
    gm = np.zeros((h, w), dtype=bool)
    gx0 = max(0, int(gap[0] * sx) - x0); gx1 = min(w, int(gap[2] * sx) - x0)
    gy0 = max(0, int(gap[1] * sy) - y0); gy1 = min(h, int(gap[3] * sy) - y0)
    if gx1 > gx0 and gy1 > gy0:
        gm[gy0:gy1, gx0:gx1] = True
    lbl, n = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
    cands = []
    line_like = False
    for idx in range(1, n + 1):
        sub = lbl == idx
        area = int(sub.sum())
        if area < 6:
            continue
        ys, xs = np.nonzero(sub)
        bx0, by0, bx1, by1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
        inter = int((sub & gm).sum())
        spans = (bx0 <= 1 and bx1 >= w - 1) if not horizontal else (by0 <= 1 and by1 >= h - 1)
        if spans:
            if inter > 0.15 * area:
                line_like = True
            continue
        # 与空隙本体有足够交集（排除上下文里带进来的邻字）
        if inter < 0.30 * area:
            continue
        px0, py0, px1, py1 = x0 + bx0, y0 + by0, x0 + bx1, y0 + by1
        bbox = [px0 / sx, py0 / sy, px1 / sx, py1 / sy]
        cands.append({"bbox": bbox, "area": area, "mask": sub,
                      "cbox": (bx0, by0, bx1, by1),
                      "red": float(red_mask[sub].mean()) if area else 0.0,
                      "fill": area / max(1.0, (px1 - px0) * (py1 - py0))})
    if not cands:
        return ("skip" if line_like else "blank"), None, 0.0
    # 去掉旁边带进来的小碎点，只留主体墨块
    biggest = max(c["area"] for c in cands)
    gap_area_px = max(1, (gx1 - gx0) * (gy1 - gy0))
    if biggest < max(12, 0.02 * gap_area_px):
        return "skip", None, 0.0
    cands = [c for c in cands if c["area"] >= max(12, 0.20 * biggest)]
    if len(cands) > 1:
        ux0 = min(c["bbox"][0] for c in cands); uy0 = min(c["bbox"][1] for c in cands)
        ux1 = max(c["bbox"][2] for c in cands); uy1 = max(c["bbox"][3] for c in cands)
        uw, uh = ux1 - ux0, uy1 - uy0
        cx0 = min(c["cbox"][0] for c in cands); cy0 = min(c["cbox"][1] for c in cands)
        cx1 = max(c["cbox"][2] for c in cands); cy1 = max(c["cbox"][3] for c in cands)
        comb = np.zeros_like(cands[0]["mask"])
        for c in cands:
            comb |= c["mask"]
        cwp, chp = cx1 - cx0, cy1 - cy0
        mx0 = cx0 + int(cwp * 0.30); mx1 = cx0 + max(int(cwp * 0.30) + 1, int(cwp * 0.70))
        my0 = cy0 + int(chp * 0.30); my1 = cy0 + max(int(chp * 0.30) + 1, int(chp * 0.70))
        center = float(comb[my0:my1, mx0:mx1].mean()) if comb[my0:my1, mx0:mx1].size else 1.0
        total = sum(c["area"] for c in cands)
        fill = total / max(1.0, cwp * chp)
        red_frac = sum(c["area"] * c["red"] for c in cands) / max(1, total)
        aspect = uw / max(uh, 1e-6)
        if red_frac >= 0.5:
            is_circle = (0.12 * cw <= uw <= 1.15 * cw and 0.12 * ch <= uh <= 1.15 * ch
                         and 0.55 <= aspect <= 1.80 and center < 0.25 and fill < 0.60)
        else:
            is_circle = (len(cands) <= 2 and 0.15 * cw <= uw <= 0.85 * cw
                         and 0.15 * ch <= uh <= 0.85 * ch
                         and 0.70 <= aspect <= 1.50 and center < 0.15 and fill < 0.40)
        if is_circle:
            return "circle", [ux0, uy0, ux1, uy1], total
        if uw <= 1.35 * cw and uh <= 1.35 * ch and uw >= 0.35 * cw and uh >= 0.35 * ch:
            return "missing", [ux0, uy0, ux1, uy1], sum(c["area"] for c in cands)
        return "skip", None, 0.0
    c = cands[0]
    bx0, by0, bx1, by1 = c["bbox"]
    bw, bh = bx1 - bx0, by1 - by0
    if bh <= 0.35 * ch and bw >= 0.40 * cw and c["fill"] > 0.35 and c["red"] < 0.5:
        return "one", c["bbox"], c["area"]
    # 圆圈：中心基本空、外圈有墨
    sub = c["mask"]
    bx0, by0, bx1, by1 = c["cbox"]
    cw_px, ch_px = bx1 - bx0, by1 - by0
    cx0 = bx0 + int(cw_px * 0.30); cx1 = bx0 + max(int(cw_px * 0.30) + 1, int(cw_px * 0.70))
    cy0 = by0 + int(ch_px * 0.30); cy1 = by0 + max(int(ch_px * 0.30) + 1, int(ch_px * 0.70))
    center_ratio = float(sub[cy0:cy1, cx0:cx1].mean()) if sub[cy0:cy1, cx0:cx1].size else 1.0
    aspect = bw / max(bh, 1e-6)
    if c["red"] >= 0.5:
        is_circle = (0.12 * cw <= bw <= 1.15 * cw and 0.12 * ch <= bh <= 1.15 * ch
                     and 0.55 <= aspect <= 1.80 and center_ratio < 0.25
                     and c["fill"] < 0.60)
    else:
        is_circle = (0.15 * cw <= bw <= 0.85 * cw and 0.15 * ch <= bh <= 0.85 * ch
                     and 0.70 <= aspect <= 1.50 and center_ratio < 0.15
                     and c["fill"] < 0.40)
    if is_circle:
        return "circle", c["bbox"], c["area"]
    if bw >= 0.35 * cw and bh >= 0.35 * ch:
        return "missing", c["bbox"], c["area"]
    return "skip", None, c["area"]


def _make_word(text: str, pos, flag, order_number=0) -> dict:
    w = {"text": text, "position": [round(float(v), 1) for v in pos],
         "wordFlag": flag, "wordType": "Common", "score": 100,
         "choices": "", "scores": [], "orderNumber": order_number}
    if text == "□":
        w["score"] = 50
        w["undis"] = 1
    return w


def _match_override(bbox, overrides) -> str | None:
    if not overrides or not bbox:
        return None
    cx = (bbox[0] + bbox[2]) / 2; cy = (bbox[1] + bbox[3]) / 2
    for o in overrides:
        p = o.get("bbox") or o.get("pos")
        if not p:
            continue
        ox = (p[0] + p[2]) / 2; oy = (p[1] + p[3]) / 2
        ow = max(1.0, p[2] - p[0]); oh = max(1.0, p[3] - p[1])
        if abs(cx - ox) <= 0.6 * ow and abs(cy - oy) <= 0.6 * oh:
            return o.get("text")
    return None


def fill_gaps(result: dict, img, lo: float = 0.55, hi: float = 1.45,
              overrides=None, allow_missing: bool = True) -> dict:
    """同字号相邻字之间空隙分类填充：空白 / 一 / ○ / □存疑。"""
    page = result.get("page") or {}
    horizontal = page.get("direction") == "H"
    arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    sx = arr.shape[1] / float(page.get("width") or 1500)
    sy = arr.shape[0] / float(page.get("height") or 2988)
    stats = {"blank": 0, "one": 0, "circle": 0, "missing": 0, "skipped": 0}
    events = []
    for line in page.get("lines") or []:
        words = line.get("words") or []
        i = 0
        while i < len(words) - 1:
            a, b = words[i], words[i + 1]
            pa, pb = a.get("position"), b.get("position")
            if not pa or not pb or a.get("wordFlag") != b.get("wordFlag"):
                i += 1
                continue
            if (a.get("text") or "").strip() in ("", "○", "一", "□") or \
                    (b.get("text") or "").strip() in ("", "○", "一", "□"):
                i += 1
                continue
            flag_words = [w for w in words if w.get("wordFlag") == a.get("wordFlag")
                          and w.get("position")]
            ch = _size(flag_words)
            cw = median([w["position"][2] - w["position"][0] for w in flag_words]) \
                if flag_words else 0.0
            if not ch or not cw:
                i += 1
                continue
            if horizontal:
                gap = pb[0] - pa[2]
                overlap = min(pa[3], pb[3]) - max(pa[1], pb[1])
                pos = [pa[2], min(pa[1], pb[1]), pb[0], max(pa[3], pb[3])]
                size = cw
            else:
                gap = pb[1] - pa[3]
                overlap = min(pa[2], pb[2]) - max(pa[0], pb[0])
                pos = [min(pa[0], pb[0]), pa[3], max(pa[2], pb[2]), pb[1]]
                size = ch
            narrow = min(pa[2] - pa[0], pb[2] - pb[0])
            if not (lo * size <= gap <= hi * size) or overlap < 0.5 * narrow:
                i += 1
                continue
            if pos[2] <= pos[0] or pos[3] <= pos[1]:
                i += 1
                continue
            kind, bbox, _ = _classify_gap(arr, sx, sy, pos, cw, ch, horizontal)
            if kind == "skip":
                stats["skipped"] += 1
                events.append({"kind": "skip", "prev": a.get("text"), "next": b.get("text"),
                               "pos": [round(v, 1) for v in pos]})
                i += 1
                continue
            if kind == "missing" and not allow_missing:
                stats["skipped"] += 1
                events.append({"kind": "skip", "reason": "missing_disabled",
                               "prev": a.get("text"), "next": b.get("text"),
                               "pos": [round(v, 1) for v in pos]})
                i += 1
                continue
            if kind == "blank":
                newpos = pos
                text = " "
            elif kind == "one":
                bh = bbox[3] - bbox[1]
                pad = max(0.0, (0.35 * ch - bh) / 2)
                newpos = [min(bbox[0], pos[0]), max(pos[1], bbox[1] - pad),
                          max(bbox[2], pos[2]), min(pos[3], bbox[3] + pad)]
                text = "一"
            elif kind == "circle":
                mx = 0.15 * (bbox[2] - bbox[0]); my = 0.15 * (bbox[3] - bbox[1])
                newpos = [max(pos[0], bbox[0] - mx), max(pos[1], bbox[1] - my),
                          min(pos[2], bbox[2] + mx), min(pos[3], bbox[3] + my)]
                text = "○"
            else:  # missing
                newpos = pos
                text = _match_override(bbox or pos, overrides) or "□"
            if newpos[2] <= newpos[0] or newpos[3] <= newpos[1]:
                i += 1
                continue
            words.insert(i + 1, _make_word(text, newpos, a.get("wordFlag"),
                                            a.get("orderNumber", 0)))
            stats[kind] += 1
            events.append({"kind": kind, "text": text, "prev": a.get("text"),
                           "next": b.get("text"), "pos": [round(v, 1) for v in newpos]})
            i += 2
    return {"stats": stats, "events": events}


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / max(1.0, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def _inter_ratio(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / max(1.0, (a[2] - a[0]) * (a[3] - a[1]))


def _ctr(p):
    return ((p[0] + p[2]) / 2, (p[1] + p[3]) / 2)


def find_fusion_candidates(base: dict, model_results: list[dict], img) -> list[dict]:
    """在当前页已有框的前提下，找多模型提出、但当前未覆盖且框内有墨的候选。"""
    page = base.get("page") or {}
    cur_words = [w for l in page.get("lines") or [] for w in (l.get("words") or [])
                 if w.get("position")]
    cur_boxes = [w["position"] for w in cur_words]
    dims = {}
    for w in cur_words:
        f = w.get("wordFlag") or "Big"; p = w["position"]
        dims.setdefault(f, []).append((p[2] - p[0], p[3] - p[1]))
    med = {f: (median([d[0] for d in v]), median([d[1] for d in v])) for f, v in dims.items()}
    allw = [d[0] for v in dims.values() for d in v]
    allh = [d[1] for v in dims.values() for d in v]
    gw, gh = (median(allw), median(allh)) if allw else (80.0, 80.0)
    arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    sx = arr.shape[1] / float(page.get("width") or 1500)
    sy = arr.shape[0] / float(page.get("height") or 2988)
    ink = _ink_mask(arr)

    raw = []
    for mr in model_results:
        for l in (mr.get("page") or {}).get("lines") or []:
            for w in l.get("words") or []:
                p = w.get("position"); t = (w.get("text") or "").strip()
                if not p or not t or len(t) > 2:
                    continue
                f = w.get("wordFlag") or "Big"
                mw, mh = med.get(f, (gw, gh))
                bw, bh = p[2] - p[0], p[3] - p[1]
                if not (0.25 * mw <= bw <= 2.0 * mw and 0.25 * mh <= bh <= 2.0 * mh):
                    continue
                if max((_inter_ratio(p, cb) for cb in cur_boxes), default=0) > 0.35:
                    continue
                ccx, ccy = _ctr(p)
                if any(cb[0] - 2 <= ccx <= cb[2] + 2 and cb[1] - 2 <= ccy <= cb[3] + 2
                       for cb in cur_boxes):
                    continue
                if max((_iou(p, cb) for cb in cur_boxes), default=0) > 0.25:
                    continue
                if any((cw.get("text") or "").strip() == t
                       and abs((cw["position"][0] + cw["position"][2]) / 2 - ccx) < 0.6 * mw
                       and abs((cw["position"][1] + cw["position"][3]) / 2 - ccy) < 0.6 * mh
                       for cw in cur_words):
                    continue
                x0 = max(0, int(p[0] * sx + 0.1 * bw * sx)); x1 = min(arr.shape[1], int(p[2] * sx - 0.1 * bw * sx))
                y0 = max(0, int(p[1] * sy + 0.1 * bh * sy)); y1 = min(arr.shape[0], int(p[3] * sy - 0.1 * bh * sy))
                if x1 <= x0 or y1 <= y0:
                    continue
                ir = float(ink[y0:y1, x0:x1].mean())
                if ir < 0.02:
                    continue
                raw.append({"text": t, "pos": [round(v, 1) for v in p], "flag": f,
                            "score": w.get("score"), "ink": round(ir, 3)})
    clusters = []
    for c in sorted(raw, key=lambda x: -x["ink"]):
        for cl in clusters:
            if _iou(c["pos"], cl["pos"]) > 0.35 or (
                    abs(_ctr(c["pos"])[0] - _ctr(cl["pos"])[0]) < 0.35 * gw
                    and abs(_ctr(c["pos"])[1] - _ctr(cl["pos"])[1]) < 0.35 * gh):
                cl["items"].append(c)
                break
        else:
            clusters.append({"pos": c["pos"], "items": [c]})
    merged = []
    for cl in clusters:
        texts = {}
        for it in cl["items"]:
            texts[it["text"]] = texts.get(it["text"], 0) + 1
        best = max(texts, key=texts.get)
        merged.append({"pos": cl["pos"], "text": best, "texts": texts,
                       "n_models": len(cl["items"]), "ink": max(i["ink"] for i in cl["items"]),
                       "score": max((i["score"] or 0) for i in cl["items"]),
                       "flag": cl["items"][0]["flag"]})
    merged.sort(key=lambda x: (-x["n_models"], -x["ink"]))
    return merged


def filter_fusion_candidates(cands: list[dict], page_num: int, cfg: dict) -> list[dict]:
    """文字页自动取高置信候选；图表/插图页只取配置允许的候选。"""
    allow = (cfg.get("fuse_allow") or {}).get(str(page_num))
    if allow:
        out = []
        for rule in allow:
            p = rule.get("bbox")
            if not p:
                continue
            rc = _ctr(p); rw = max(1.0, p[2] - p[0]); rh = max(1.0, p[3] - p[1])
            best = None
            for c in cands:
                cx, cy = _ctr(c["pos"])
                if abs(cx - rc[0]) <= 0.7 * rw and abs(cy - rc[1]) <= 0.7 * rh:
                    best = c
                    break
            if best:
                item = dict(best)
                item["text"] = rule.get("text") or best["text"]
                out.append(item)
        return out
    out = []
    for c in cands:
        t = c["text"]
        if t == "○":
            keep = c["ink"] >= 0.04
        elif t == "一":
            keep = c["ink"] >= 0.05 and c["n_models"] >= 2
        else:
            keep = c["n_models"] >= 2 and c["ink"] >= 0.12 and (c["score"] or 0) >= 25
        if keep:
            out.append(c)
    return out


def apply_fusion_candidates(base: dict, cands: list[dict]) -> int:
    """把候选插进当前页已有行；只加不删，保持已有字不动。"""
    page = base.get("page") or {}
    lines = page.get("lines") or []
    horizontal = page.get("direction") == "H"
    n = 0
    for c in cands:
        p = c["pos"]; cx, cy = _ctr(p)
        # 找目标行：中心落在行内优先，否则按横向重叠/距离最近
        target = None
        for l in lines:
            lp = l.get("position") or [0, 0, 0, 0]
            if lp[0] - 2 <= cx <= lp[2] + 2 and lp[1] - 2 <= cy <= lp[3] + 2:
                target = l
                break
        if target is None:
            def score(l):
                lp = l.get("position") or [0, 0, 0, 0]
                ox = max(0.0, min(cx, lp[2]) - max(cx, lp[0]))
                return ox - 0.001 * abs((lp[1] + lp[3]) / 2 - cy)
            target = max(lines, key=score) if lines else None
        if target is None:
            target = {"position": list(p), "words": []}
            lines.append(target)
        ws = target.get("words") or []
        # 与已有字框重叠则不补，避免重复框
        ccx, ccy = _ctr(p)
        overlap = False
        for ex in ws:
            ep = ex.get("position")
            if not ep:
                continue
            if ep[0] - 2 <= ccx <= ep[2] + 2 and ep[1] - 2 <= ccy <= ep[3] + 2:
                overlap = True; break
            if _iou(p, ep) > 0.3:
                overlap = True; break
        if overlap:
            continue
        flag = c.get("flag") or "Big"
        idx = len(ws)
        same = [i for i, w in enumerate(ws) if (w.get("wordFlag") or "Big") == flag
                and w.get("position")]
        pool = same or list(range(len(ws)))
        for i in pool:
            wp = ws[i]["position"]
            key = _ctr(wp)[1] if not horizontal else _ctr(wp)[0]
            val = cy if not horizontal else cx
            if key > val:
                idx = i
                break
        word = {"text": c["text"], "position": [round(float(v), 1) for v in p],
                "wordFlag": flag, "wordType": "Common",
                "score": c.get("score") or 100, "choices": "", "scores": [],
                "orderNumber": 0, "isNew": True}
        ws.insert(idx, word)
        target["words"] = ws
        lp = target.get("position") or list(p)
        target["position"] = [min(lp[0], p[0]), min(lp[1], p[1]),
                              max(lp[2], p[2]), max(lp[3], p[3])]
        n += 1
    return n


def drop_lineart_words(result: dict, img) -> list[dict]:
    """删掉落在插图线稿上的假字框。

    线稿特征：连通块很多、最大块跨度小、墨密度低；真字通常块少且最大块跨大半框。
    """
    page = result.get("page") or {}
    words = [w for l in page.get("lines") or [] for w in (l.get("words") or []) if w.get("position")]
    if not words:
        return []
    med_w = median([w["position"][2] - w["position"][0] for w in words]) or 80
    med_h = median([w["position"][3] - w["position"][1] for w in words]) or 80
    arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    sx = arr.shape[1] / float(page.get("width") or 1500)
    sy = arr.shape[0] / float(page.get("height") or 2988)
    horizontal = page.get("direction") == "H"

    def isolated(w) -> bool:
        p = w["position"]
        cx, cy = _ctr(p); ww, hh = p[2] - p[0], p[3] - p[1]
        for o in words:
            if o is w:
                continue
            q = o["position"]
            ox, oy = _ctr(q)
            if horizontal:
                ovy = min(p[3], q[3]) - max(p[1], q[1])
                if ovy > 0.35 * min(hh, q[3] - q[1]) and abs(cx - ox) <= 1.8 * med_w:
                    return False
            else:
                ovx = min(p[2], q[2]) - max(p[0], q[0])
                if ovx > 0.35 * min(ww, q[2] - q[0]) and abs(cy - oy) <= 1.8 * med_h:
                    return False
        return True

    removed = []
    for line in page.get("lines") or []:
        keep = []
        for w in line.get("words") or []:
            p = w.get("position"); t = (w.get("text") or "").strip()
            if not p or t in ("", "○", "一", "□", " "):
                keep.append(w)
                continue
            x0 = max(0, int(p[0] * sx)); y0 = max(0, int(p[1] * sy))
            x1 = min(arr.shape[1], int(p[2] * sx)); y1 = min(arr.shape[0], int(p[3] * sy))
            if x1 <= x0 or y1 <= y0:
                keep.append(w)
                continue
            crop = arr[y0:y1, x0:x1]
            r = crop[..., 0].astype(np.int32); g = crop[..., 1].astype(np.int32)
            b = crop[..., 2].astype(np.int32)
            lum = (r * 299 + g * 587 + b * 114) // 1000
            ink = ndimage.binary_closing(lum < 115, structure=np.ones((2, 2), bool))
            h, wd = ink.shape
            ink_ratio = float(ink.mean())
            lbl, n = ndimage.label(ink, structure=np.ones((3, 3), bool))
            comps = []
            for i in range(1, n + 1):
                sub = lbl == i
                a = int(sub.sum())
                if a < 5:
                    continue
                ys, xs = np.nonzero(sub)
                cw = xs.max() - xs.min() + 1
                ch = ys.max() - ys.min() + 1
                comps.append((a, cw, ch))
            comps.sort(reverse=True)
            if not comps:
                keep.append(w)
                continue
            ba, bcw, bch = comps[0]
            big_span = max(bcw / max(1, wd), bch / max(1, h))
            box_h = p[3] - p[1]
            lineart = isolated(w) and (
                (len(comps) >= 12 and big_span < 0.45 and ink_ratio < 0.22)
                or (box_h > 2.5 * med_h and ink_ratio < 0.20 and big_span < 0.55))
            if lineart:
                removed.append({"text": t, "pos": p, "ncomp": len(comps),
                                "big_span": round(big_span, 2),
                                "ink": round(ink_ratio, 3)})
                continue
            keep.append(w)
        line["words"] = keep
    page["lines"] = [l for l in page.get("lines") or [] if l.get("words")]
    return removed


def remove_words(result: dict, bbox, text: str | None = None) -> int:
    """按位置删框（只删与给定 bbox 中心/重叠匹配的字）。"""
    page = result.get("page") or {}
    n = 0
    for line in page.get("lines") or []:
        keep = []
        for w in line.get("words") or []:
            p = w.get("position")
            ok = False
            if p:
                cx, cy = _ctr(p)
                inside = bbox[0] - 2 <= cx <= bbox[2] + 2 and bbox[1] - 2 <= cy <= bbox[3] + 2
                if inside or _iou(p, bbox) > 0.4:
                    ok = text is None or (w.get("text") or "") == text
            if ok:
                n += 1
                continue
            keep.append(w)
        line["words"] = keep
    page["lines"] = [l for l in page.get("lines") or [] if l.get("words")]
    return n


def ensure_line_ends(result: dict) -> int:
    """已有换行保留；没有换行的行补该行几何最末字。"""
    page = result.get("page") or {}
    horizontal = page.get("direction") == "H"
    n = 0
    for line in page.get("lines") or []:
        words = [w for w in (line.get("words") or []) if w.get("position")]
        if not words or any(w.get("isLineEnd") for w in words):
            continue
        last = (max(words, key=lambda w: w["position"][2]) if horizontal
                else max(words, key=lambda w: w["position"][3]))
        last["isLineEnd"] = True
        n += 1
    return n


def render_overlay(result: dict, img, out_path, page_num: int | None = None):
    """把框画在原图上看漏框/换行/空白框。"""
    from PIL import ImageDraw
    page = result.get("page") or {}
    lines = page.get("lines") or []
    if not lines:
        img.save(out_path)
        return
    pw = float(page.get("width") or 1500)
    sx = img.width / pw
    sy = img.height / float(page.get("height") or 2988)
    im = img.convert("RGB")
    d = ImageDraw.Draw(im, "RGBA")
    colors = {"Big": (255, 0, 0, 220), "LeftSmall": (255, 166, 49, 230),
              "RightSmall": (75, 92, 196, 230), None: (255, 0, 0, 220)}
    for line in lines:
        for w in line.get("words") or []:
            p = w.get("position")
            if not p:
                continue
            box = [p[0] * sx, p[1] * sy, p[2] * sx, p[3] * sy]
            flag = w.get("wordFlag")
            col = colors.get(flag, (0, 160, 0, 255))
            txt = w.get("text") or ""
            if w.get("isLineEnd"):
                d.rectangle(box, fill=(128, 128, 128, 120), outline=(90, 90, 90, 255), width=2)
            elif w.get("isNew"):
                d.rectangle(box, fill=(0, 200, 0, 90), outline=(0, 150, 0, 255), width=2)
            elif txt == " ":
                d.rectangle(box, fill=(255, 255, 0, 100), outline=(200, 160, 0, 255), width=2)
            elif txt == "○":
                d.rectangle(box, fill=(0, 200, 200, 80), outline=(0, 140, 140, 255), width=2)
            elif txt == "一":
                d.rectangle(box, fill=(220, 0, 220, 80), outline=(150, 0, 150, 255), width=2)
            elif txt == "□":
                d.rectangle(box, fill=(255, 140, 0, 100), outline=(200, 100, 0, 255), width=2)
            else:
                d.rectangle(box, outline=col, width=2)
    if page_num:
        d.text((8, 8), f"page {page_num}", fill=(0, 0, 0, 255))
    im.save(out_path)
