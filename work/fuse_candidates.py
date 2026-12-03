# -*- coding: utf-8 -*-
"""只读：多模型候选融合（只找现有框未覆盖的候选）。"""
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

sys.path.insert(0, ".")
from msq_auto.api import load_token, read_page  # noqa: E402

PAGES = [5, 6, 7, 10, 15]
MODELS = [0, 1, 2, 4, 5]
token = load_token("msq_auto/.msq_token.json")


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / max(1.0, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def inter_ratio(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / max(1.0, (a[2] - a[0]) * (a[3] - a[1]))


def center(b):
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


out = {}
for page in PAGES:
    cur = read_page(token, 3892, page, 1491)["result"]
    pageobj = cur["page"]
    cur_words = [w for l in pageobj.get("lines") or [] for w in (l.get("words") or [])
                 if w.get("position")]
    cur_boxes = [w["position"] for w in cur_words]
    flag_dims = {}
    for w in cur_words:
        f = w.get("wordFlag") or "Big"
        p = w["position"]
        flag_dims.setdefault(f, []).append((p[2] - p[0], p[3] - p[1]))
    med = {f: (median([d[0] for d in v]), median([d[1] for d in v]))
           for f, v in flag_dims.items()}
    allw = [d[0] for v in flag_dims.values() for d in v]
    allh = [d[1] for v in flag_dims.values() for d in v]
    gw, gh = (median(allw), median(allh))
    im = Image.open(Path("msq_auto/产出/images") / f"page_{page}.jpg").convert("RGB")
    arr = np.asarray(im)
    sx = im.width / float(pageobj["width"]); sy = im.height / float(pageobj["height"])
    r = arr[..., 0].astype(np.int32); g = arr[..., 1].astype(np.int32); b = arr[..., 2].astype(np.int32)
    lum = (r * 299 + g * 587 + b * 114) // 1000
    ink = (lum < 115) | ((r > 90) & (r - g > 35) & (r - b > 35))

    raw = []
    for m in MODELS:
        path = Path(f"work/model_matrix/p{page}_det{m}.json")
        if not path.exists():
            continue
        mr = json.loads(path.read_text(encoding="utf-8"))
        for l in (mr.get("page") or {}).get("lines") or []:
            for w in l.get("words") or []:
                p = w.get("position"); t = (w.get("text") or "").strip()
                if not p or not t or len(t) > 2:
                    continue
                f = w.get("wordFlag") or "Big"
                mw, mh = med.get(f, (gw, gh))
                bw, bh = p[2] - p[0], p[3] - p[1]
                if not (0.25 * mw <= bw <= 2.0 * mw and 0.25 * mh <= bh <= 2.0 * mh):
                    continue
                if max(inter_ratio(p, cb) for cb in cur_boxes) > 0.35:
                    continue
                ccx, ccy = center(p)
                if any(cb[0] - 2 <= ccx <= cb[2] + 2 and cb[1] - 2 <= ccy <= cb[3] + 2
                       for cb in cur_boxes):
                    continue
                if max(iou(p, cb) for cb in cur_boxes) > 0.25:
                    continue
                if any((w.get("text") or "").strip() == t
                       and abs((w["position"][0] + w["position"][2]) / 2 - ccx) < 0.6 * mw
                       and abs((w["position"][1] + w["position"][3]) / 2 - ccy) < 0.6 * mh
                       for w in cur_words):
                    continue
                x0 = max(0, int(p[0] * sx + 0.1 * bw * sx)); x1 = min(im.width, int(p[2] * sx - 0.1 * bw * sx))
                y0 = max(0, int(p[1] * sy + 0.1 * bh * sy)); y1 = min(im.height, int(p[3] * sy - 0.1 * bh * sy))
                if x1 <= x0 or y1 <= y0:
                    continue
                ink_ratio = float(ink[y0:y1, x0:x1].mean())
                if ink_ratio < 0.02:
                    continue
                raw.append({"model": m, "text": t, "pos": [round(v, 1) for v in p],
                            "flag": f, "score": w.get("score"), "ink": round(ink_ratio, 3)})

    # 跨模型合并
    clusters = []
    for c in sorted(raw, key=lambda x: -x["ink"]):
        placed = False
        for cl in clusters:
            if iou(c["pos"], cl["pos"]) > 0.35 or (
                    abs(center(c["pos"])[0] - center(cl["pos"])[0]) < 0.35 * gw
                    and abs(center(c["pos"])[1] - center(cl["pos"])[1]) < 0.35 * gh):
                cl["items"].append(c)
                placed = True
                break
        if not placed:
            clusters.append({"pos": c["pos"], "items": [c]})
    merged = []
    for cl in clusters:
        models = sorted({it["model"] for it in cl["items"]})
        texts = Counter(it["text"] for it in cl["items"])
        best_text, votes = texts.most_common(1)[0]
        merged.append({"pos": cl["pos"], "models": models, "n_models": len(models),
                       "text": best_text, "votes": votes,
                       "texts": dict(texts),
                       "ink": max(it["ink"] for it in cl["items"]),
                       "score": max((it["score"] or 0) for it in cl["items"]),
                       "flag": cl["items"][0]["flag"]})
    merged.sort(key=lambda x: (-x["n_models"], -x["ink"]))

    ov = im.convert("RGB"); d = ImageDraw.Draw(ov, "RGBA")
    for p in cur_boxes:
        d.rectangle([p[0] * sx, p[1] * sy, p[2] * sx, p[3] * sy], outline=(0, 80, 255, 110), width=1)
    for i, c in enumerate(merged):
        p = c["pos"]; col = (0, 200, 0, 255) if c["n_models"] >= 3 else (
            (230, 160, 0, 255) if c["n_models"] == 2 else (220, 0, 0, 255))
        d.rectangle([p[0] * sx, p[1] * sy, p[2] * sx, p[3] * sy], outline=col, width=2)
        d.text((p[0] * sx + 2, p[1] * sy + 1), str(i), fill=col)
    ov.save(f"work/fuse_page_{page}.png")
    out[page] = {"candidates": merged, "n": len(merged), "median": [gw, gh]}
with open("work/fuse_candidates.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print("done", {p: v["n"] for p, v in out.items()})
