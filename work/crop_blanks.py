# -*- coding: utf-8 -*-
"""裁剪可疑空白框区域，拼成核对图。"""
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path("msq_auto/产出/images")
CROPS = [
    ("p5 ten-yue", 5, (1200, 1140, 1370, 1440)),
    ("p5 lu-shu", 5, (200, 1150, 365, 1450)),
    ("p6 cheng-shi", 6, (1060, 1210, 1200, 1480)),
    ("p6 chen-gun", 6, (590, 400, 790, 760)),
    ("p7 zi-nv", 7, (310, 2060, 490, 2410)),
    ("p7 note", 7, (240, 1160, 350, 2340)),
    ("p15 tang-zhu", 15, (1180, 1960, 1330, 2340)),
    ("p15 li-tu", 15, (700, 470, 850, 850)),
]
out = Image.new("RGB", (900, 1500), "white")
d = ImageDraw.Draw(out)
y = 0
for label, page, box in CROPS:
    img = Image.open(ROOT / f"page_{page}.jpg").convert("RGB")
    c = img.crop(box)
    scale = min(420 / c.width, 320 / c.height)
    c = c.resize((max(1, int(c.width * scale)), max(1, int(c.height * scale))))
    d.text((4, y + 2), label, fill="black")
    out.paste(c, (150, y))
    y += max(c.height, 40) + 8
    if y > 1450:
        break
out.save("work/blanks_check.png")
print("saved")
