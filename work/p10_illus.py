# -*- coding: utf-8 -*-
"""只读：列出第 10 页插图区域内的字框并截图。"""
import json
import sys

from PIL import Image, ImageDraw

sys.path.insert(0, ".")
from msq_auto.api import load_token, read_page  # noqa: E402

token = load_token("msq_auto/.msq_token.json")
p = read_page(token, 3892, 10, 1491)["result"]["page"]
words = [w for l in p.get("lines") or [] for w in (l.get("words") or []) if w.get("position")]
rows = []
for w in words:
    q = w["position"]; cx = (q[0] + q[2]) / 2; cy = (q[1] + q[3]) / 2
    if 380 <= cx <= 980 and 380 <= cy <= 2600:
        rows.append({"text": w.get("text"), "score": w.get("score"),
                     "pos": q, "flag": w.get("wordFlag")})
rows.sort(key=lambda r: r["pos"][1])
with open("work/p10_illus.json", "w", encoding="utf-8") as f:
    json.dump(rows, f, ensure_ascii=False, indent=1)

im = Image.open("msq_auto/产出/images/page_10.jpg").convert("RGB")
sx = im.width / float(p["width"]); sy = im.height / float(p["height"])
ov = im.copy(); d = ImageDraw.Draw(ov, "RGBA")
for i, r in enumerate(rows):
    q = r["pos"]
    d.rectangle([q[0] * sx, q[1] * sy, q[2] * sx, q[3] * sy], outline=(255, 0, 0, 255), width=3)
    d.text((q[0] * sx + 2, q[1] * sy + 2), str(i), fill=(255, 0, 0, 255))
ov.save("work/p10_illus.png")
print(len(rows))
