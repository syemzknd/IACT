# -*- coding: utf-8 -*-
"""把某页的融合候选逐个裁图拼版。"""
import json
import sys

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, ".")
from msq_auto.api import load_token, read_page  # noqa: E402

page = int(sys.argv[1])
data = json.load(open("work/fuse_candidates.json", encoding="utf-8"))[str(page)]
cands = data["candidates"]
med = data.get("median") or [80, 80]
im = Image.open(f"msq_auto/产出/images/page_{page}.jpg").convert("RGB")
p = read_page(load_token("msq_auto/.msq_token.json"), 3892, page, 1491)["result"]["page"]
sx = im.width / float(p["width"]); sy = im.height / float(p["height"])
cols, cell = 4, 260
rows = (len(cands) + cols - 1) // cols
out = Image.new("RGB", (cols * cell, max(1, rows) * (cell + 24)), "white")
d = ImageDraw.Draw(out)
try:
    font = ImageFont.truetype("arial.ttf", 18)
except Exception:
    font = None
for i, c in enumerate(cands):
    bx = c["pos"]; padx = 0.6 * med[0]; pady = 0.6 * med[1]
    box = [max(0, int((bx[0] - padx) * sx)), max(0, int((bx[1] - pady) * sy)),
           min(im.width, int((bx[2] + padx) * sx)), min(im.height, int((bx[3] + pady) * sy))]
    crop = im.crop(box)
    scale = min((cell - 10) / crop.width, cell / crop.height)
    crop = crop.resize((max(1, int(crop.width * scale)), max(1, int(crop.height * scale))))
    x = (i % cols) * cell; y = (i // cols) * (cell + 24)
    out.paste(crop, (x + 5, y + 22))
    d.text((x + 4, y + 2), f"#{i} m={','.join(map(str, c['models']))} ink={c['ink']}",
           fill="black", font=font)
out.save(f"work/fuse_crops_page_{page}.png")
print("saved", out.size)
