# -*- coding: utf-8 -*-
"""只读：比较多类字框的线条/墨迹特征，找线稿过滤阈值。"""
import json
import sys
from statistics import median

import numpy as np
from PIL import Image
from scipy import ndimage

sys.path.insert(0, ".")
from msq_auto.api import load_token, read_page  # noqa: E402

token = load_token("msq_auto/.msq_token.json")


def feats(im, q, sx, sy):
    x0 = max(0, int(q[0] * sx)); y0 = max(0, int(q[1] * sy))
    x1 = min(im.width, int(q[2] * sx)); y1 = min(im.height, int(q[3] * sy))
    a = np.asarray(im.crop((x0, y0, x1, y1)).convert("RGB"))
    r = a[..., 0].astype(np.int32); g = a[..., 1].astype(np.int32); b = a[..., 2].astype(np.int32)
    lum = (r * 299 + g * 587 + b * 114) // 1000
    ink = lum < 115
    ink = ndimage.binary_closing(ink, structure=np.ones((2, 2), bool))
    h, w = ink.shape
    area = int(ink.sum())
    lbl, n = ndimage.label(ink, structure=np.ones((3, 3), bool))
    comps = []
    for i in range(1, n + 1):
        sub = lbl == i
        ar = int(sub.sum())
        if ar < 5:
            continue
        ys, xs = np.nonzero(sub)
        cw, ch = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
        comps.append((ar, cw, ch, ar / max(1.0, cw * ch)))
    comps.sort(reverse=True)
    biggest = comps[0] if comps else (0, 1, 1, 0)
    return {"box": [w, h], "ink": round(area / max(1.0, w * h), 3),
            "ncomp": len(comps), "big_area": biggest[0],
            "big_span": round(max(biggest[1] / max(1, w), biggest[2] / max(1, h)), 2),
            "big_fill": round(biggest[3], 2)}


checks = {
    10: [("霏", [596, 616, 692, 879]), ("浴", [694, 756, 781, 833]),
         ("滁", [872, 1070, 938, 1126]), ("州", [876, 1130, 934, 1178]),
         ("巴", [883, 1179, 926, 1220]), ("戟", [878, 1222, 934, 1283]),
         ("天", [878, 1279, 934, 1329]), ("巴左", [348, 1216, 429, 1273])],
    6: [("髙", [307, 632, 355, 667]), ("茶", [577, 734, 625, 800]),
        ("考", [306, 685, 357, 733]), ("妣", [649, 693, 717, 732]),
        ("階", [1096, 1718, 1158, 1788])],
    5: [("天", [1243, 903, 1330, 988]), ("子", [1243, 990, 1330, 1075])],
}
out = {}
for page, items in checks.items():
    p = read_page(token, 3892, page, 1491)["result"]["page"]
    im = Image.open(f"msq_auto/产出/images/page_{page}.jpg").convert("RGB")
    sx = im.width / float(p["width"]); sy = im.height / float(p["height"])
    out[page] = {}
    for name, q in items:
        out[page][name] = feats(im, q, sx, sy)
with open("work/lineart_features.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print("ok")
