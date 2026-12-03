# -*- coding: utf-8 -*-
"""只读：找当前字框未覆盖的墨迹块，画图供核对。"""
import json
import sys
from pathlib import Path

import numpy as np
import requests
from PIL import Image, ImageDraw
from scipy import ndimage

sys.path.insert(0, ".")
from msq_auto.api import BASE, load_token, read_page  # noqa: E402

PAGES = [int(x) for x in sys.argv[1:]] or [5, 6, 7, 10, 15]
token = load_token("msq_auto/.msq_token.json")
out = {}
for page in PAGES:
    cur = read_page(token, 3892, page, 1491)
    pageobj = cur["result"]["page"]
    lines = pageobj.get("lines") or []
    img_path = Path("msq_auto/产出/images") / f"page_{page}.jpg"
    if not img_path.exists():
        r = requests.get(f"{BASE}/api/bookImages/3892/{page}", timeout=120)
        img_path.write_bytes(r.content)
    im = Image.open(img_path).convert("RGB")
    arr = np.asarray(im)
    sx = im.width / float(pageobj["width"]); sy = im.height / float(pageobj["height"])
    r = arr[..., 0].astype(np.int32); g = arr[..., 1].astype(np.int32); b = arr[..., 2].astype(np.int32)
    lum = (r * 299 + g * 587 + b * 114) // 1000
    ink = (lum < 115) | ((r > 90) & (r - g > 35) & (r - b > 35))
    ink = ndimage.binary_closing(ink, structure=np.ones((2, 2), bool))
    boxmask = np.zeros(ink.shape, bool)
    for l in lines:
        for w in l.get("words") or []:
            p = w.get("position")
            if not p:
                continue
            x0 = max(0, int(p[0] * sx) - 3); y0 = max(0, int(p[1] * sy) - 3)
            x1 = min(ink.shape[1], int(p[2] * sx) + 3); y1 = min(ink.shape[0], int(p[3] * sy) + 3)
            boxmask[y0:y1, x0:x1] = True
    unc = ink & ~boxmask
    lbl, n = ndimage.label(unc, structure=np.ones((3, 3), bool))
    comps = []
    for idx in range(1, n + 1):
        sub = lbl == idx
        area = int(sub.sum())
        if area < 20:
            continue
        ys, xs = np.nonzero(sub)
        bx0, by0, bx1, by1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
        w_px, h_px = bx1 - bx0, by1 - by0
        if w_px > ink.shape[1] * 0.5 or h_px > ink.shape[0] * 0.5:
            continue
        comps.append({"idx": idx, "area": area, "bbox_px": [int(bx0), int(by0), int(bx1), int(by1)],
                      "bbox": [round(bx0 / sx, 1), round(by0 / sy, 1),
                               round(bx1 / sx, 1), round(by1 / sy, 1)],
                      "w": round(w_px / sx, 1), "h": round(h_px / sy, 1)})
    comps.sort(key=lambda c: c["area"], reverse=True)
    ov = im.convert("RGB")
    d = ImageDraw.Draw(ov, "RGBA")
    for l in lines:
        for w in l.get("words") or []:
            p = w.get("position")
            if p:
                d.rectangle([p[0] * sx, p[1] * sy, p[2] * sx, p[3] * sy],
                            outline=(0, 80, 255, 160), width=1)
    for c in comps[:80]:
        x0, y0, x1, y1 = c["bbox_px"]
        d.rectangle([x0, y0, x1, y1], outline=(0, 220, 0, 255), width=3)
    out_path = f"work/uncovered_page_{page}.png"
    ov.save(out_path)
    out[page] = {"components": comps[:120], "n": len(comps), "overlay": out_path}
with open("work/uncovered.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print("done", {p: len(v["components"]) for p, v in out.items()})
