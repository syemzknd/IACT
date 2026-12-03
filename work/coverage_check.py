# -*- coding: utf-8 -*-
"""只读：融合后残留的像字未覆盖墨迹。"""
import json
import sys
from statistics import median

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

sys.path.insert(0, ".")
from msq_auto.api import load_token, read_page  # noqa: E402

PAGES = [5, 6, 7, 10, 15]
token = load_token("msq_auto/.msq_token.json")
out = {}
for page in PAGES:
    p = read_page(token, 3892, page, 1491)["result"]["page"]
    words = [w for l in p.get("lines") or [] for w in (l.get("words") or []) if w.get("position")]
    im = Image.open(f"msq_auto/产出/images/page_{page}.jpg").convert("RGB")
    arr = np.asarray(im)
    sx = im.width / float(p["width"]); sy = im.height / float(p["height"])
    r = arr[..., 0].astype(np.int32); g = arr[..., 1].astype(np.int32); b = arr[..., 2].astype(np.int32)
    lum = (r * 299 + g * 587 + b * 114) // 1000
    ink = (lum < 115) | ((r > 90) & (r - g > 35) & (r - b > 35))
    ink = ndimage.binary_closing(ink, structure=np.ones((2, 2), bool))
    box = np.zeros(ink.shape, bool)
    dims = []
    for w in words:
        q = w["position"]
        dims.append(((q[2] - q[0]) * sx, (q[3] - q[1]) * sy))
        x0 = max(0, int(q[0] * sx) - 2); y0 = max(0, int(q[1] * sy) - 2)
        x1 = min(ink.shape[1], int(q[2] * sx) + 2); y1 = min(ink.shape[0], int(q[3] * sy) + 2)
        box[y0:y1, x0:x1] = True
    mw, mh = (median([d[0] for d in dims]), median([d[1] for d in dims])) if dims else (80, 80)
    unc = ink & ~box
    unc = ndimage.binary_dilation(unc, iterations=2) & ~box
    lbl, n = ndimage.label(unc, structure=np.ones((3, 3), bool))
    rows = []
    for i in range(1, n + 1):
        sub = lbl == i
        area = int(sub.sum())
        if area < 20:
            continue
        ys, xs = np.nonzero(sub)
        bx0, by0, bx1, by1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
        wpx, hpx = bx1 - bx0, by1 - by0
        if not (0.35 * mw <= wpx <= 1.8 * mw and 0.35 * mh <= hpx <= 1.8 * mh):
            continue
        if hpx > 60 and wpx < hpx * 0.15:
            continue
        if wpx > 60 and hpx < wpx * 0.15:
            continue
        rows.append({"bbox": [round(bx0 / sx, 1), round(by0 / sy, 1),
                              round(bx1 / sx, 1), round(by1 / sy, 1)],
                     "area": area, "w": round(wpx / sx, 1), "h": round(hpx / sy, 1)})
    rows.sort(key=lambda x: -x["area"])
    ov = im.convert("RGB"); d = ImageDraw.Draw(ov, "RGBA")
    for q in words:
        pp = q["position"]
        d.rectangle([pp[0] * sx, pp[1] * sy, pp[2] * sx, pp[3] * sy], outline=(0, 80, 255, 90), width=1)
    for c in rows[:60]:
        x0, y0, x1, y1 = c["bbox"]
        d.rectangle([x0 * sx, y0 * sy, x1 * sx, y1 * sy], outline=(0, 220, 0, 255), width=3)
    ov.save(f"work/coverage_page_{page}.png")
    out[page] = {"n": len(rows), "top": rows[:30]}
with open("work/coverage.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print("done", {p: v["n"] for p, v in out.items()})
