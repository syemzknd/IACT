# -*- coding: utf-8 -*-
"""复现 fill_gaps 对第 7 页小注空隙的判定。"""
import sys
from statistics import median

import numpy as np
from PIL import Image

sys.path.insert(0, ".")
from msq_auto import api, platform_redo as pr  # noqa: E402

token = api.load_token("msq_auto/.msq_token.json")
redo = pr.reocr(token, 3892, 7)
page = redo["page"]
img = Image.open("msq_auto/产出/images/page_7.jpg").convert("RGB")
arr = np.asarray(img, dtype=np.uint8)
sx = img.width / float(page["width"]); sy = img.height / float(page["height"])
for li, line in enumerate(page["lines"]):
    ws = line.get("words") or []
    for i in range(len(ws) - 1):
        a, b = ws[i], ws[i + 1]
        if (a.get("text"), b.get("text")) != ("其", "形"):
            continue
        pa, pb = a["position"], b["position"]
        flag_words = [w for w in ws if w.get("wordFlag") == a.get("wordFlag") and w.get("position")]
        ch = pr._size(flag_words)
        cw = median([w["position"][2] - w["position"][0] for w in flag_words])
        gap = [min(pa[0], pb[0]), pa[3], max(pa[2], pb[2]), pb[1]]
        print("line", li, "flag", a.get("wordFlag"), "cw", cw, "ch", ch, "gap", gap)
        print("classify", pr._classify_gap(arr, sx, sy, gap, cw, ch, False))
        # 打印上下文 mask
        ctx = [gap[0] - 0.6 * cw, gap[1] - 0.1 * ch, gap[2] + 0.6 * cw, gap[3] + 0.1 * ch]
        x0 = max(0, int(ctx[0] * sx)); y0 = max(0, int(ctx[1] * sy))
        x1 = min(arr.shape[1], int(ctx[2] * sx)); y1 = min(arr.shape[0], int(ctx[3] * sy))
        crop = arr[y0:y1, x0:x1]
        mask = pr._ink_mask(crop)
        print("crop", crop.shape, "mask", int(mask.sum()))
