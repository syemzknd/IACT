# -*- coding: utf-8 -*-
"""调试空隙分类：打印上下文里的墨块。"""
import sys

import numpy as np
from PIL import Image
from scipy import ndimage

sys.path.insert(0, ".")
from msq_auto.api import load_token, read_page  # noqa: E402

TESTS = [
    (5, [1243, 1248, 1329, 1336], "p5 ten-yue", 85.0, 70.0, False),
    (7, [1099, 1526, 1199, 1620], "p7 title", 100.0, 90.0, False),
    (7, [344, 2184, 454, 2285], "p7 zi-nv", 110.0, 88.0, False),
]
token = load_token("msq_auto/.msq_token.json")
for page, gap, label, cw, ch, horizontal in TESTS:
    im = Image.open(f"msq_auto/产出/images/page_{page}.jpg").convert("RGB")
    p = read_page(token, 3892, page, 1491)["result"]["page"]
    sx, sy = im.width / float(p["width"]), im.height / float(p["height"])
    arr = np.asarray(im, dtype=np.uint8)
    ctx = [gap[0] - 0.6 * cw, gap[1] - 0.1 * ch, gap[2] + 0.6 * cw, gap[3] + 0.1 * ch]
    x0 = max(0, int(ctx[0] * sx)); y0 = max(0, int(ctx[1] * sy))
    x1 = min(arr.shape[1], int(ctx[2] * sx)); y1 = min(arr.shape[0], int(ctx[3] * sy))
    crop = arr[y0:y1, x0:x1]
    r = crop[..., 0].astype(np.int32); g = crop[..., 1].astype(np.int32); b = crop[..., 2].astype(np.int32)
    lum = (r * 299 + g * 587 + b * 114) // 1000
    mask = (lum < 110) | ((r > 90) & (r - g > 35) & (r - b > 35))
    mask = ndimage.binary_closing(mask, structure=np.ones((2, 2), bool))
    lbl, n = ndimage.label(mask, structure=np.ones((3, 3), bool))
    print("===", label, "crop", crop.shape, "mask", int(mask.sum()), "n", n)
    for idx in range(1, n + 1):
        ys, xs = np.nonzero(lbl == idx)
        area = len(xs)
        if area < 6:
            continue
        bx0, by0, bx1, by1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
        px0, py0, px1, py1 = x0 + bx0, y0 + by0, x0 + bx1, y0 + by1
        gx0, gy0, gx1, gy1 = gap[0] * sx, gap[1] * sy, gap[2] * sx, gap[3] * sy
        ox = max(0.0, min(px1, gx1) - max(px0, gx0))
        oy = max(0.0, min(py1, gy1) - max(py0, gy0))
        print(" comp", idx, "bbox_px", (bx0, by0, bx1, by1), "area", area,
              "touches LR", bx0 <= 1 and bx1 >= crop.shape[1] - 1,
              "overlap", round(ox * oy, 1), "ov/area", round(ox * oy / area, 2))
