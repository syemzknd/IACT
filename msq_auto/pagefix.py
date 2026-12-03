# -*- coding: utf-8 -*-
"""pagefix.py —— 在平台已保存页面上做最小修框：合并拆字、补漏框、删框。

老师验收只指出局部缺陷时，整页重建往往比原框更差；这里保留原框与原文，
只动指出的地方。配置见 config.json 的 page_fixes[N]：
  "merge":  [{"bbox": [x0,y0,x1,y1], "text": "齡"}]        # 页坐标，合并为一框
  "insert": [{"bbox": [x0,y0,x1,y1], "text": "此",
              "after": [x0,y0,x1,y1]}]                      # after=前一字的框
  "drop":   [{"bbox": [x0,y0,x1,y1]}]
bbox 一律用平台 page 坐标；需要图像坐标时加 "image": true。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import rebuild


# ---------------------------------------------------------------- 基础编辑

def _center(p):
    return ((p[0] + p[2]) / 2.0, (p[1] + p[3]) / 2.0)


def _inside(pt, b, tol=6.0):
    return b[0] - tol <= pt[0] <= b[2] + tol and b[1] - tol <= pt[1] <= b[3] + tol


def _new_word(bbox, text, flag="Big"):
    return {"position": [round(float(v), 1) for v in bbox], "text": text,
            "wordFlag": flag, "wordType": "Common", "score": 100,
            "choices": "", "scores": []}


def _line_of(page, bbox):
    """返回 (li, wi)：框中心落在 bbox 内的字；优先取含字最多的行。"""
    best = None
    for li, l in enumerate(page.get("lines") or []):
        hits = [wi for wi, w in enumerate(l.get("words") or [])
                if _inside(_center(w["position"]), bbox)]
        if hits and (best is None or len(hits) > best[2]):
            best = (li, hits, len(hits))
    return (best[0], best[1]) if best else (None, [])


def _sort_words(line):
    ws = line["words"]
    pos = line.get("position") or [0, 0, 1, 1]
    vertical = (pos[3] - pos[1]) >= (pos[2] - pos[0])
    ws.sort(key=(lambda w: (w["position"][1], -w["position"][0])) if vertical
            else (lambda w: -w["position"][0]))


def _refresh_line(line):
    ws = line.get("words") or []
    if not ws:
        return False
    line["position"] = [min(w["position"][0] for w in ws),
                        min(w["position"][1] for w in ws),
                        max(w["position"][2] for w in ws),
                        max(w["position"][3] for w in ws)]
    return True


def merge_words(page, bbox, text=None, flag="Big"):
    """把中心落在 bbox 内的字（可跨行）合并成一个框，放在命中最多的一行。

    用于“同一个字被拆成两框”和“新增列与旧框重复”两种情形。
    """
    hits = [(li, w) for li, l in enumerate(page.get("lines") or [])
            for w in (l.get("words") or []) if _inside(_center(w["position"]), bbox)]
    if not hits:
        return 0
    target_idx = max(range(len(page["lines"])), key=lambda i: sum(
        1 for li, _ in hits if li == i))
    target = page["lines"][target_idx]
    keep_text = text if text is not None else hits[0][1].get("text")
    ids = {id(w) for _, w in hits}
    for l in page.get("lines") or []:
        l["words"] = [w for w in (l.get("words") or []) if id(w) not in ids]
    page["lines"] = [l for l in page.get("lines") or [] if l.get("words")] or [target]
    if target not in page["lines"]:
        page["lines"].append(target)
    new = _new_word(bbox, keep_text or "", flag)
    pos = bbox[1]
    idx = sum(1 for w in (target.get("words") or [])
              if _center(w["position"])[1] < pos)
    target.setdefault("words", []).insert(idx, new)
    _refresh_line(target)
    return 1


def insert_word(page, bbox, text, after=None, flag="Big"):
    """在 after 框所指字的后面插入一个新字框（同列）。"""
    if after is not None:
        li, wis = _line_of(page, after)
        if li is None:
            return 0
        line = page["lines"][li]
        idx = max(wis) + 1
    else:
        # 无锚点：放进与 bbox 纵向重叠最多的一行
        best, idx = None, 0
        for li, l in enumerate(page.get("lines") or []):
            for wi, w in enumerate(l.get("words") or []):
                p = w["position"]
                ov = max(0.0, min(p[3], bbox[3]) - max(p[1], bbox[1]))
                if ov > 0 and (best is None or ov > best):
                    best, idx, line = ov, wi + 1, l
        if best is None:
            return 0
    line["words"].insert(idx, _new_word(bbox, text, flag))
    _refresh_line(line)
    return 1


def drop_words(page, bbox):
    n = 0
    for l in page.get("lines") or []:
        keep = [w for w in (l.get("words") or [])
                if not _inside(_center(w["position"]), bbox)]
        n += len(l.get("words") or []) - len(keep)
        l["words"] = keep
    page["lines"] = [l for l in page.get("lines") or [] if l.get("words")]
    return n


def resize_word(page, old, new_pos):
    """把位置最接近 old 的字框改成 new_pos（用于消除相邻框重叠）。"""
    best = None
    for l in page.get("lines") or []:
        for w in (l.get("words") or []):
            d = sum(abs(a - b) for a, b in zip(w["position"], old))
            if best is None or d < best[0]:
                best = (d, l, w)
    if not best or best[0] > 40:
        return 0
    best[2]["position"] = [round(float(v), 1) for v in new_pos]
    _refresh_line(best[1])
    return 1


def add_line(page, boxes, texts, flag="Big"):
    """新增一列：boxes 为 page 坐标的逐字框，texts 等长。"""
    if len(boxes) != len(texts) or not boxes:
        return 0
    words = [_new_word(b, t, flag) for b, t in zip(boxes, texts)]
    line = {"position": [min(b[0] for b in boxes), min(b[1] for b in boxes),
                         max(b[2] for b in boxes), max(b[3] for b in boxes)],
            "words": words}
    page.setdefault("lines", []).append(line)
    return len(words)


def normalize(page):
    """重算行框、按阅读顺序重排字、重编 orderNumber、补 isLineEnd。"""
    lines = page.get("lines") or []
    for l in lines:
        _sort_words(l)
        _refresh_line(l)
    lines.sort(key=lambda l: -(l.get("position") or [0])[0])
    for l in lines:
        for i, w in enumerate(l.get("words") or []):
            w["orderNumber"] = i
            w.pop("isLineEnd", None)
        if l.get("words"):
            l["words"][-1]["isLineEnd"] = True
    page["lines"] = lines
    return len(lines), sum(len(l.get("words") or []) for l in lines)


def _bbox(spec_item, sx, sy):
    b = spec_item["bbox"]
    if spec_item.get("image"):
        return [b[0] / sx, b[1] / sy, b[2] / sx, b[3] / sy]
    return b


def _covered_by_words(page, box):
    """该框内是否已有字（用字框中心点判断），用于新增列的去重。"""
    for l in page.get("lines") or []:
        for w in l.get("words") or []:
            if _inside(_center(w["position"]), box, tol=0):
                return True
    return False


def apply_ops(result, spec, sx=1.0, sy=1.0):
    page = result["page"]
    done = {"merge": 0, "insert": 0, "drop": 0, "add_line": 0, "resize": 0}
    # 先删后加；merge 放在最后，便于把 add_line 与已有框的重复字合并
    for op in spec.get("drop") or []:
        done["drop"] += drop_words(page, _bbox(op, sx, sy))
    for op in spec.get("resize") or []:
        done["resize"] += resize_word(
            page, _bbox(op, sx, sy),
            _bbox({"bbox": op["position"], "image": op.get("image")}, sx, sy))
    for op in spec.get("insert") or []:
        after = None
        if op.get("after"):
            after = _bbox({"bbox": op["after"], "image": op.get("image")}, sx, sy)
        done["insert"] += insert_word(page, _bbox(op, sx, sy), op.get("text"),
                                      after=after, flag=op.get("flag", "Big"))
    for op in spec.get("add_line") or []:
        spec_boxes = [_bbox({"bbox": b, "image": op.get("image")}, sx, sy)
                      for b in op["boxes"]]
        if sum(_covered_by_words(page, b) for b in spec_boxes) >= 0.8 * len(spec_boxes):
            done["add_line"] += 1        # 已经加过，跳过（幂等）
            continue
        done["add_line"] += 1 if add_line(page, spec_boxes, op["texts"],
                                          op.get("flag", "Big")) else 0
    for op in spec.get("merge") or []:
        done["merge"] += merge_words(page, _bbox(op, sx, sy), op.get("text"))
    normalize(page)
    for k in ("merge", "insert", "drop", "add_line", "resize"):
        want = len(spec.get(k) or [])
        if want and done[k] != want:
            raise RuntimeError(f"{k} 操作定位失败：{done[k]}/{want}（{spec.get(k)}）")
    return done


# ---------------------------------------------------------------- 检测建议

def _page_mask(img, page):
    gray = rebuild.load_gray(img)
    paper = rebuild.paper_bbox(gray)
    mask = rebuild.text_mask(gray)
    inside = np.zeros_like(mask)
    inside[paper[1]:paper[3], paper[0]:paper[2]] = \
        mask[paper[1]:paper[3], paper[0]:paper[2]]
    comps = rebuild._components(inside)
    med_w, med_h = rebuild.estimate_char_size(comps)
    return gray, inside, comps, med_w, med_h


def uncovered_chars(img, page, groups, min_ratio=0.45, max_ratio=1.9,
                    cover_thr=0.80):
    """页面上“像字但没被任何框覆盖”的墨迹块（补漏框候选）。"""
    gray, mask, comps, med_w, med_h = _page_mask(img, page)
    boxes = [b for g in groups for b in g.boxes]
    out = []
    for c in comps:
        if not (min_ratio * med_w <= c.w <= max_ratio * med_w and
                min_ratio * med_h <= c.h <= max_ratio * med_h):
            continue
        if c.w * c.h < 0.10 * med_w * med_h:
            continue
        if rebuild._bg_median(gray, c) < 105 or rebuild._is_seal(gray, c):
            continue
        frac = rebuild._covered_frac(c, boxes, mask)
        if frac < cover_thr:
            out.append({"box": c.as_tuple(), "covered": round(frac, 2),
                        "w": c.w, "h": c.h})
    return sorted(out, key=lambda r: -r["w"] * r["h"])


# ---------------------------------------------------------------- 自检

def groups_from_page(page, sx=1.0, sy=1.0):
    groups = []
    for l in page.get("lines") or []:
        boxes, texts = [], []
        for w in l.get("words") or []:
            x0, y0, x1, y1 = [int(round(v * (sx if i % 2 == 0 else sy)))
                              for i, v in enumerate(w["position"])]
            boxes.append(rebuild.CharBox(x0, y0, x1, y1))
            texts.append(w.get("text") or "")
        if boxes:
            groups.append(rebuild.Group(boxes=boxes, orient="v", text="".join(texts)))
    return groups


def check(img, page):
    """几何自检：一框多字 / 重叠 / 漏框（分页内文字带内与边缘两类）。"""
    sx, sy = img.width / float(page["width"]), img.height / float(page["height"])
    groups = groups_from_page(page, sx, sy)
    _, groups, report = rebuild.run_from_groups(img, page, groups)
    return sx, sy, report


def render(img, page, path):
    sx, sy = img.width / float(page["width"]), img.height / float(page["height"])
    groups = groups_from_page(page, sx, sy)
    rebuild.render_overlay(img, groups, Path(path))


# ---------------------------------------------------------------- 自动补漏字

CHAR_PROMPT = ("图中只有一个汉字（古籍刻本字形）。只输出这一个字，繁体，"
               "不要解释、不要标点。看不清就输出 □。")


def _ocr_char(client, rgb, box, upscale=2.0):
    import cv2
    cr = rgb[max(0, box[1] - 6):box[3] + 6, max(0, box[0] - 6):box[2] + 6]
    if cr.size == 0:
        return ""
    if cr.shape[0] < 120:
        cr = cv2.resize(cr, None, fx=upscale, fy=upscale,
                        interpolation=cv2.INTER_CUBIC)
    return (client.chat(CHAR_PROMPT, cr) or "").strip()[:1]


def fill_missing(page, img, client, min_ratio=0.45, max_ratio=1.35,
                 cover_thr=0.50, min_fill=0.12, margin=0.03, dry_text="□",
                 texts=None):
    """把“像字但没框”的墨迹块补成字框：识别后插到最近的列。

    texts: {(x0,y0): "字"} 人工/视觉复核后的覆盖表（page 坐标取整）。
    识别不出（□/空）的块视为框线/污渍/残字，不补，只列入 skipped 供人工复核。
    返回 {"added": [...], "skipped": [...]}（page 坐标）。
    """
    sx, sy = img.width / float(page["width"]), img.height / float(page["height"])
    groups = groups_from_page(page, sx, sy)
    cands = uncovered_chars(img, page, groups, min_ratio=min_ratio,
                            max_ratio=max_ratio, cover_thr=cover_thr)
    texts = texts or {}
    W, H = img.width, img.height
    words = [(l, w) for l in (page.get("lines") or []) for w in (l.get("words") or [])]
    rgb = np.asarray(img.convert("RGB"))
    _, mask, _, _, _ = _page_mask(img, page)
    added, skipped = [], []
    for c in cands:
        x0, y0, x1, y1 = c["box"]
        if x0 < margin * W or x1 > (1 - margin) * W or \
           y0 < margin * H or y1 > (1 - margin) * H:
            continue
        if not words:
            continue
        sub = mask[y0:y1, x0:x1] > 0
        if sub.size == 0 or sub.mean() < min_fill:
            continue
        pbox = [round(x0 / sx, 1), round(y0 / sy, 1),
                round(x1 / sx, 1), round(y1 / sy, 1)]
        if _covered_by_words(page, pbox):
            continue                       # 已经补过（幂等）
        text = texts.get("%.0f,%.0f" % (pbox[0], pbox[1])) or \
            _ocr_char(client, rgb, (x0, y0, x1, y1))
        if not text or text == dry_text:
            skipped.append({"bbox": pbox, "covered": c["covered"]})
            continue
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        near = min(words, key=lambda lw: (
            ((lw[1]["position"][0] + lw[1]["position"][2]) / 2 * sx - cx) ** 2 +
            ((lw[1]["position"][1] + lw[1]["position"][3]) / 2 * sy - cy) ** 2))
        insert_word(page, pbox, text, after=near[1]["position"])
        added.append({"bbox": pbox, "text": text})
        words = [(l, w) for l in (page.get("lines") or [])
                 for w in (l.get("words") or [])]
    normalize(page)
    return {"added": added, "skipped": skipped}
