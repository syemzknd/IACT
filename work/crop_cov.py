# -*- coding: utf-8 -*-
"""把残留未覆盖块裁图拼版。"""
import json
import sys
from statistics import median

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, ".")
from msq_auto.api import load_token, read_page  # noqa: E402

page = int(sys.argv[1])
rows = json.load(open("work/coverage.json", encoding="utf-8"))[str(page)]["top"]
p = read_page(load_token("msq_auto/.msq_token.json"), 3892, page, 1491)["result"]["page"]
words = [w for l in p["lines"] for w in (l.get("words") or []) if w.get("position")]
im = Image.open(f"msq_auto/产出/images/page_{page}.jpg").convert("RGB")
sx = im.width / float(p["width"]); sy = im.height / float(p["height"])
cw = median([(w["position"][2] - w["position"][0]) for w in words]) or 80
ch = median([(w["position"][3] - w["position"][1]) for w in words]) or 80
cols, cell = 4, 300
out = Image.new("RGB", (cols * cell, ((len(rows) + cols - 1) // cols) * (cell + 24)), "white")
d = ImageDraw.Draw(out)
try:
    font = ImageFont.truetype("arial.ttf", 18)
except Exception:
    font = None
for i, c in enumerate(rows):
    b = c["bbox"]
    box = [max(0, int((b[0] - 0.5 * cw) * sx)), max(0, int((b[1] - 0.5 * ch) * sy)),
           min(im.width, int((b[2] + 0.5 * cw) * sx)), min(im.height, int((b[3] + 0.5 * ch) * sy))]
    crop = im.crop(box)
    scale = min((cell - 8) / crop.width, cell / crop.height)
    crop = crop.resize((max(1, int(crop.width * scale)), max(1, int(crop.height * scale))))
    x = (i % cols) * cell; y = (i // cols) * (cell + 24)
    out.paste(crop, (x + 4, y + 22))
    d.text((x + 4, y + 2), f"#{i} area={c['area']} {c['w']}x{c['h']}", fill="black", font=font)
out.save(f"work/coverage_crops_page_{page}.png")
print("saved", out.size)
