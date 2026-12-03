# -*- coding: utf-8 -*-
"""古籍 OCR 结果 <-> 美斯齐标注平台 page JSON 互转。

平台 page 结构（从前端 bundle 还原）：
  page = {width, height, direction: "V",
          lines: [{left, top, width, height, indexSort, sortIndex,
                   words: [{text, left, top, width, height, orderNumber,
                            score, choices, undis}]}]}
坐标是原图像素；lines 按 indexSort 顺序（竖排从右到左），
words 按 orderNumber 顺序（列内从上到下）。
"""
from __future__ import annotations

import difflib
from typing import Iterable


def _num(v, default=0):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _word(text, left, top, width, height, order, score=100):
    text = text or ""
    return {
        "text": text,
        "left": round(left, 2),
        "top": round(top, 2),
        "width": round(width, 2),
        "height": round(height, 2),
        "orderNumber": order,
        "score": score,
        "choices": [text],
        "undis": False,
        "wordFlag": "Big",
    }


def _ink_span(gray, x0, x1, edge_threshold=40):
    """在一列里找真正有字的纵向范围。

    用横向梯度而不是「暗度」：天头/装订处的阴影整片都暗但没有笔画边缘，
    文字行则有大量横竖笔画造成的强梯度，能避开空白和阴影。
    """
    import numpy as np
    arr = np.asarray(gray).astype(np.int16)
    h, w = arr.shape[:2]
    x0, x1 = max(0, int(x0)), min(w, int(x1))
    if x1 - x0 < 2:
        return None
    crop = arr[:, x0:x1]
    inner = crop[:, 2:-2] if crop.shape[1] > 6 else crop
    edges = (np.abs(np.diff(inner, axis=1)) > edge_threshold).sum(axis=1)
    need = max(2, int((x1 - x0) * 0.02))
    rows = np.where(edges >= need)[0]
    if len(rows) == 0:
        return None
    # 去掉零星的噪点行：只保留连续 ≥3 行都像文字的区域
    groups, start = [], rows[0]
    prev = rows[0]
    for r in rows[1:]:
        if r - prev > 2:
            groups.append((start, prev))
            start = r
        prev = r
    groups.append((start, prev))
    groups = [g for g in groups if g[1] - g[0] >= 3] or groups
    return int(groups[0][0]), int(groups[-1][1]) + 1


def build_page(result: dict, image_path=None) -> dict:
    """把 guji_ocr_app 的逐列结果转成平台 page。

    result: {"width","height","column_texts":[...],"column_boxes":[{x0,x1,y0,y1}]}
    column_texts / column_boxes 已按竖排阅读顺序（右到左）排列。
    传 image_path 时按列内墨迹范围均分逐字框；否则按列框均分。
    真实作业建议保留平台已有字框，只回填文字。
    """
    width = _num(result.get("width"))
    height = _num(result.get("height"))
    texts = list(result.get("column_texts") or [])
    boxes = list(result.get("column_boxes") or [])
    gray = None
    sx = sy = 1.0
    if image_path:
        from PIL import Image
        with Image.open(image_path) as im:
            gray = im.convert("L")
            if width and height and (im.width != width or im.height != height):
                sx, sy = im.width / width, im.height / height
            width, height = im.width, im.height
    lines = []
    for i, box in enumerate(boxes):
        x0, x1 = _num(box.get("x0")) * sx, _num(box.get("x1")) * sx
        y0, y1 = _num(box.get("y0")) * sy, _num(box.get("y1")) * sy
        col = texts[i] if i < len(texts) else ""
        chars = [c for c in col if c not in "\r\n"]
        if not chars:
            chars = [""]
        span = _ink_span(gray, x0, x1) if gray is not None else None
        if span and span[1] > span[0]:
            y0, y1 = span
        step = (y1 - y0) / len(chars)
        words = [
            _word(c, x0, y0 + k * step, x1 - x0, step, k)
            for k, c in enumerate(chars)
        ]
        lines.append({
            "left": round(x0, 2),
            "top": round(y0, 2),
            "width": round(x1 - x0, 2),
            "height": round(y1 - y0, 2),
            "indexSort": i,
            "sortIndex": i + 1,
            "words": words,
        })
    return {"width": width, "height": height, "direction": "V", "lines": lines}


def _sorted_words(line):
    return sorted(line.get("words") or [],
                  key=lambda w: (w.get("orderNumber") is None,
                                 _num(w.get("orderNumber"))))


def _split_word(word, texts):
    """把一个字框竖向拆成 len(texts) 个框，用于补字。"""
    n = len(texts)
    left, top = _num(word.get("left")), _num(word.get("top"))
    w, h = _num(word.get("width")), _num(word.get("height"))
    step = h / n
    out = []
    for k, t in enumerate(texts):
        nw = dict(word)
        nw.update({
            "text": t, "left": left, "top": top + k * step,
            "width": w, "height": step,
            "orderNumber": _num(word.get("orderNumber")) + k,
            "score": 100, "choices": [t], "undis": False,
        })
        out.append(nw)
    return out


def fill_line(words: list[dict], col_text: str) -> tuple[int, int, int]:
    """把整列文字按平台已有字框对齐回填。

    以平台字框的原识别文字为锚点做字符序列对齐；只改文字，不动坐标。
    返回 (改动数, 新增框数, 空缺框数)。
    """
    src = [(w.get("text") or "") for w in words]
    dst = [c for c in (col_text or "") if c not in "\r\n"]
    sm = difflib.SequenceMatcher(None, src, dst, autojunk=False)
    out = [None] * len(words)
    extra_before = {}
    changed = added = blank = 0

    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                out[i1 + k] = dst[j1 + k]
        elif tag == "replace":
            n = min(i2 - i1, j2 - j1)
            for k in range(n):
                out[i1 + k] = dst[j1 + k]
            if j2 - j1 > n:  # 我们的文字比字框多，塞进最后一个框
                extra_before.setdefault(i2 - 1, []).extend(dst[j1 + n:j2])
            for k in range(i1 + n, i2):
                out[k] = ""
        elif tag == "delete":  # 字框多出来，留空待人工
            for k in range(i1, i2):
                out[k] = ""
        elif tag == "insert":  # 字框不够，在最近框后补字
            pos = max(0, i1 - 1)
            extra_before.setdefault(pos, []).extend(dst[j1:j2])

    new_words = []
    for idx, w in enumerate(words):
        add = extra_before.get(idx)
        if add:
            parts = ([out[idx]] if out[idx] else []) + add
            new_words.extend(_split_word(w, parts))
            added += len(parts) - 1
            continue
        text = out[idx]
        if text is None:
            text = w.get("text") or ""
        if text != (w.get("text") or ""):
            w = dict(w)
            w["text"] = text
            old = w.get("choices") or []
            w["choices"] = [text] + [c for c in old if c != text]
            changed += 1
        if not text:
            blank += 1
        new_words.append(w)

    for k, w in enumerate(new_words):
        w["orderNumber"] = k
    words[:] = new_words
    return changed, added, blank


def fill_page(page: dict, column_texts: Iterable[str]) -> dict:
    lines = sorted(page.get("lines") or [],
                   key=lambda l: (l.get("indexSort") is None,
                                  _num(l.get("indexSort")),
                                  _num(l.get("sortIndex"))))
    cols = [t for t in column_texts]
    stats = {"lines": len(lines), "columns": len(cols),
             "changed": 0, "added": 0, "blank": 0, "skipped": 0,
             "paired_small": 0}
    used = set()
    ci = 0
    for line in lines:
        if ci >= len(cols):
            continue
        used.add(id(line))
        words = _sorted_words(line)
        flags = {(w.get("wordFlag") or "") for w in words}
        paired = "RightSmall" in flags and "LeftSmall" in flags
        if paired and ci + 1 < len(cols):
            # 平台把双行小字的右列、左列放在同一条 line 里，字号顺序也是右后左；
            # 本地版面把两列拆成了两列，这里按同样顺序拼回去。
            col = cols[ci] + cols[ci + 1]
            ci += 2
            stats["paired_small"] += 1
        else:
            col = cols[ci]
            ci += 1
        c, a, b = fill_line(words, col)
        line["words"] = words
        stats["changed"] += c
        stats["added"] += a
        stats["blank"] += b
    stats["skipped"] = sum(1 for l in lines if id(l) not in used)
    page["lines"] = lines
    return stats


def page_text(page: dict, line_sep="\n") -> str:
    lines = sorted(page.get("lines") or [],
                   key=lambda l: (l.get("indexSort") is None,
                                  _num(l.get("indexSort")),
                                  _num(l.get("sortIndex"))))
    out = []
    for line in lines:
        out.append("".join((w.get("text") or "") for w in _sorted_words(line)))
    return line_sep.join(out)


def validate(page: dict) -> list[str]:
    problems = []
    if not page.get("lines"):
        problems.append("page.lines 为空")
    if not _num(page.get("width")) or not _num(page.get("height")):
        problems.append("page.width/height 缺失")
    for i, line in enumerate(page.get("lines") or []):
        if not line.get("words"):
            problems.append(f"第 {i + 1} 列没有字框")
            continue
        for j, w in enumerate(line["words"]):
            if not (w.get("text") or ""):
                problems.append(f"第 {i + 1} 列第 {j + 1} 字为空框")
            if _num(w.get("width")) <= 0 or _num(w.get("height")) <= 0:
                problems.append(f"第 {i + 1} 列第 {j + 1} 字框尺寸为 0")
    return problems
