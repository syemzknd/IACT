# -*- coding: utf-8 -*-
"""layout.py —— 版式层：重新切列、换行标识、空白框。

平台表示（前端实测）：
  · 换行：某列最后一个字 word["isLineEnd"] = true
  · 空白框：补一个 word，text=" "（空格）
"""
from __future__ import annotations

from statistics import median


def _xov(a, b) -> float:
    inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    narrow = max(1.0, min(a[2] - a[0], b[2] - b[0]))
    return inter / narrow


def rebuild_columns(result: dict, max_words_per_line: int = 40) -> int:
    """平台列切分异常（某列字数过多）时，按字框 x 重叠重新聚列。

    返回重建后的列数；未触发返回 0。
    """
    page = result.get("page") or {}
    lines = page.get("lines") or []
    if not any(len(l.get("words") or []) > max_words_per_line for l in lines):
        return 0
    words = [w for l in lines for w in (l.get("words") or []) if w.get("position")]
    if not words:
        return 0
    words.sort(key=lambda w: w["position"][0])
    clusters: list[list[dict]] = []
    for w in words:
        p = w["position"]
        placed = False
        for c in clusters:
            cx0 = min(x["position"][0] for x in c)
            cx1 = max(x["position"][2] for x in c)
            if _xov((p[0], p[1], p[2], p[3]), (cx0, 0, cx1, 0)) > 0.45:
                c.append(w)
                placed = True
                break
        if not placed:
            clusters.append([w])

    new_lines = []
    for c in clusters:
        c.sort(key=lambda w: w["position"][1])
        x0 = min(w["position"][0] for w in c)
        y0 = min(w["position"][1] for w in c)
        x1 = max(w["position"][2] for w in c)
        y1 = max(w["position"][3] for w in c)
        new_lines.append({"position": [x0, y0, x1, y1], "words": c})
    new_lines.sort(key=lambda l: -l["position"][0])   # 竖排右到左
    page["lines"] = new_lines
    return len(new_lines)


def _median_char_height(lines) -> float:
    hs = [w["position"][3] - w["position"][1]
          for l in lines for w in (l.get("words") or []) if w.get("position")]
    return median(hs) if hs else 40.0


def add_line_ends(result: dict, gap_ratio: float = 1.2) -> int:
    """给“列末留大段空白”的最后一字、以及本页最后一字加 isLineEnd。"""
    page = result.get("page") or {}
    lines = page.get("lines") or []
    mh = _median_char_height(lines)
    n = 0
    for li, l in enumerate(lines):
        ws = l.get("words") or []
        if not ws:
            continue
        last = ws[-1]
        p = last.get("position") or [0, 0, 0, 0]
        line_bottom = (l.get("position") or [0, 0, 0, 0])[3]
        tail = line_bottom - p[3]
        force = (li == len(lines) - 1)
        if (tail > gap_ratio * mh or force) and not last.get("isLineEnd"):
            last["isLineEnd"] = True
            n += 1
    return n


def blank_gaps(result: dict, min_ratio: float = 0.5, max_ratio: float = 1.6) -> list[dict]:
    """列内相邻字之间、空格大小像“一个字宽”的空白 → 空白框候选。"""
    page = result.get("page") or {}
    lines = page.get("lines") or []
    mh = _median_char_height(lines)
    out = []
    for li, l in enumerate(lines):
        ws = sorted((w for w in (l.get("words") or []) if w.get("position")),
                    key=lambda w: w["position"][1])
        for i in range(len(ws) - 1):
            a = ws[i]["position"]; b = ws[i + 1]["position"]
            gap = b[1] - a[3]
            if min_ratio * mh <= gap <= max_ratio * mh:
                out.append({"li": li, "after_wi": i, "gap": round(gap, 1),
                            "x0": min(a[0], b[0]), "x1": max(a[2], b[2]),
                            "y0": a[3], "y1": b[1]})
    return out


def reversed_boxes(result: dict, bands: list[list[float]],
                   char_h: float | None = None) -> int:
    """反色列：按中位字高把每列等分成逐字框（text 留空，先补框）。"""
    page = result.get("page") or {}
    lines = page.get("lines") or []
    allw = [w for l in lines for w in (l.get("words") or []) if w.get("position")]
    if not allw:
        return 0
    if not char_h:
        hs = sorted(w["position"][3] - w["position"][1] for w in allw)
        char_h = hs[len(hs) // 2] or 60.0
    y0 = min(w["position"][1] for w in allw)
    y1 = max(w["position"][3] for w in allw)
    span = max(1.0, y1 - y0)
    band_x0 = min(b[0] for b in bands); band_x1 = max(b[1] for b in bands)
    # 删除反色带内的旧字
    kept = []
    for l in lines:
        ws = []
        for w in (l.get("words") or []):
            p = w.get("position") or [0, 0, 0, 0]
            cx = (p[0] + p[2]) / 2
            if band_x0 - 6 <= cx <= band_x1 + 6:
                continue
            ws.append(w)
        if ws:
            l["words"] = ws
            l["position"] = [min(w["position"][0] for w in ws), (l.get("position") or [0, 0, 0, 0])[1],
                             max(w["position"][2] for w in ws), (l.get("position") or [0, 0, 0, 0])[3]]
            kept.append(l)
    new_lines = []
    for (bx0, bx1) in bands:
        n = max(1, int(round(span / char_h)))
        h = span / n
        ws = []
        for i in range(n):
            ws.append({"position": [round(bx0, 1), round(y0 + i * h, 1),
                                    round(bx1, 1), round(y0 + (i + 1) * h, 1)],
                       "text": "", "wordFlag": "Big", "wordType": "Common",
                       "score": 0, "choices": "", "scores": []})
        new_lines.append({"position": [bx0, y0, bx1, y1], "words": ws})
    page["lines"] = kept + new_lines
    page["lines"].sort(key=lambda l: -(l.get("position") or [0])[0])
    return sum(len(l["words"]) for l in new_lines)


def mark_table_page(result: dict, text: str = "[=此处为表格=]") -> bool:
    """把整页按“表格/图表”处理：合并为一个标注框，避免把图表标签当正文。"""
    page = result.get("page") or {}
    words = [w for l in (page.get("lines") or []) for w in (l.get("words") or []) if w.get("position")]
    if not words:
        return False
    x0 = min(w["position"][0] for w in words); y0 = min(w["position"][1] for w in words)
    x1 = max(w["position"][2] for w in words); y1 = max(w["position"][3] for w in words)
    bbox = [x0, y0, x1, y1]
    page["lines"] = [{"position": bbox, "words": [{
        "position": bbox, "text": text, "wordFlag": "Big", "wordType": "Common",
        "score": 100, "choices": "", "scores": [],
    }]}]
    return True


def add_blank_boxes(result: dict, extra: list[dict] | None = None) -> int:
    """按 blank_gaps 候选补空白框（text=' '）。返回补的个数。"""
    page = result.get("page") or {}
    lines = page.get("lines") or []
    gaps = extra if extra is not None else blank_gaps(result)
    if not gaps:
        return 0
    by_line: dict[int, list[dict]] = {}
    for g in gaps:
        by_line.setdefault(g["li"], []).append(g)
    n = 0
    for li, gs in by_line.items():
        l = lines[li]
        ws = l.get("words") or []
        ws.sort(key=lambda w: (w.get("position") or [0, 0, 0, 0])[1])
        # 从后往前插，避免索引变化
        for g in sorted(gs, key=lambda x: -x["after_wi"]):
            blank = {
                "position": [g["x0"], g["y0"], g["x1"], g["y1"]],
                "text": " ", "wordFlag": "Big", "wordType": "Common",
                "score": 100, "choices": "", "scores": [],
            }
            ws.insert(g["after_wi"] + 1, blank)
            n += 1
        l["words"] = ws
        if ws:
            p = l["position"]
            p[1] = min(p[1], min(w["position"][1] for w in ws))
            p[3] = max(p[3], max(w["position"][3] for w in ws))
    return n
