# -*- coding: utf-8 -*-
"""调试圆圈判定指标。"""
import sys

import numpy as np
from PIL import Image
from scipy import ndimage

sys.path.insert(0, ".")
from msq_auto.api import load_token, read_page  # noqa: E402

TESTS = [
    (8, [901, 2236, 968, 2349], "p8 gap dot", 67.0, 113.0),
    (7, [344, 2184, 454, 2285], "p7 huang missing", 110.0, 88.0),
    (7, [273, 1441, 326, 1486], "p7 gap rongpian", 52.0, 50.0),
    (7, [273, 1631, 328, 1681], "p7 gap deyu", 52.0, 50.0),
    (7, [276, 1258, 325, 1295], "p7 note red circle", 50.0, 50.0),
    (15, [1215, 2095, 1291, 2213], "p15 black circle", 90.0, 97.0),
    (6, [627, 569, 753, 665], "p6 chen-gun", 100.0, 96.0),
]
token = load_token("msq_auto/.msq_token.json")
for page, gap, label, cw, ch in TESTS:
    im = Image.open(f"msq_auto/产出/images/page_{page}.jpg").convert("RGB")
    p = read_page(token, 3892, page, 1491)["result"]["page"]
    sx, sy = im.width / float(p["width"]), im.height / float(p["height"])
    arr = np.asarray(im)
    ctx = [gap[0] - 0.6 * cw, gap[1] - 0.1 * ch, gap[2] + 0.6 * cw, gap[3] + 0.1 * ch]
    x0 = max(0, int(ctx[0] * sx)); y0 = max(0, int(ctx[1] * sy))
    x1 = min(arr.shape[1], int(ctx[2] * sx)); y1 = min(arr.shape[0], int(ctx[3] * sy))
    crop = arr[y0:y1, x0:x1]
    r = crop[..., 0].astype(np.int32); g = crop[..., 1].astype(np.int32); b = crop[..., 2].astype(np.int32)
    lum = (r * 299 + g * 587 + b * 114) // 1000
    mask = (lum < 110) | ((r > 90) & (r - g > 35) & (r - b > 35))
    mask = ndimage.binary_closing(mask, structure=np.ones((2, 2), bool))
    lbl, n = ndimage.label(mask, structure=np.ones((3, 3), bool))
    gm = np.zeros(mask.shape, bool)
    gx0 = max(0, int(gap[0] * sx) - x0); gx1 = min(mask.shape[1], int(gap[2] * sx) - x0)
    gy0 = max(0, int(gap[1] * sy) - y0); gy1 = min(mask.shape[0], int(gap[3] * sy) - y0)
    gm[gy0:gy1, gx0:gx1] = True
    print("===", label, "crop", crop.shape, "mask", int(mask.sum()), "gap px",
          (gx0, gy0, gx1, gy1))
    for idx in range(1, n + 1):
        sub = lbl == idx
        area = int(sub.sum())
        if area < 6:
            continue
        ys, xs = np.nonzero(sub)
        bx0, by0, bx1, by1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
        inter = int((sub & gm).sum())
        if inter < 0.3 * area:
            continue
        bw = (bx1 - bx0) / sx; bh = (by1 - by0) / sy
        cw_px, ch_px = bx1 - bx0, by1 - by0
        cx0 = bx0 + int(cw_px * 0.30); cx1 = bx0 + max(int(cw_px * 0.30) + 1, int(cw_px * 0.70))
        cy0 = by0 + int(ch_px * 0.30); cy1 = by0 + max(int(ch_px * 0.30) + 1, int(ch_px * 0.70))
        center = float(sub[cy0:cy1, cx0:cx1].mean())
        fill = area / max(1.0, cw_px * ch_px)
        print(" comp", idx, "area", area, "inter", inter, "w", round(bw, 1), "h", round(bh, 1),
              "aspect", round(bw / max(bh, 1e-6), 2), "fill", round(fill, 2),
              "center", round(center, 2))
