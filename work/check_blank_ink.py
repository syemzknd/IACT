# -*- coding: utf-8 -*-
"""只读：检查每个空白框区域里的墨迹比例。"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, ".")
from msq_auto import api, boxfix  # noqa: E402

pages = [5, 6, 7, 15]
token = api.load_token("msq_auto/.msq_token.json")
out = {}
for page in pages:
    cur = api.read_page(token, 3892, page, 1491)
    pageobj = cur["result"].get("page") or {}
    lines = pageobj.get("lines") or []
    img = boxfix.load_page_image(3892, page, Path("msq_auto/产出/images") / f"page_{page}.jpg")
    sx = img.width / float(pageobj.get("width") or 1500)
    sy = img.height / float(pageobj.get("height") or 2988)
    g = np.asarray(img.convert("L"), dtype=np.uint8)
    rows = []
    for li, l in enumerate(lines):
        ws = l.get("words") or []
        for wi, w in enumerate(ws):
            if (w.get("text") or "") != " ":
                continue
            p = w["position"]
            # 收缩 12%，避开相邻字框边
            dx, dy = (p[2] - p[0]) * 0.12, (p[3] - p[1]) * 0.12
            x0, y0 = int((p[0] + dx) * sx), int((p[1] + dy) * sy)
            x1, y1 = int((p[2] - dx) * sx), int((p[3] - dy) * sy)
            crop = g[max(0, y0):max(0, y1), max(0, x0):max(0, x1)]
            ratio = float((crop < 115).mean()) if crop.size else 1.0
            prev = ws[wi - 1] if wi else {}
            nxt = ws[wi + 1] if wi + 1 < len(ws) else {}
            rows.append({"li": li, "wi": wi, "prev": prev.get("text"), "next": nxt.get("text"),
                         "flag": w.get("wordFlag"), "h": round(p[3] - p[1], 1),
                         "ink": round(ratio, 4)})
    out[page] = rows
with open("work/blank_ink.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print("done")
