# -*- coding: utf-8 -*-
"""裁剪单个区域并放大。用法：python work/crop_single.py 页 x0 y0 x1 y1 输出名"""
import sys

from PIL import Image

sys.path.insert(0, ".")
from msq_auto.api import load_token, read_page  # noqa: E402

page = int(sys.argv[1]); box = tuple(int(v) for v in sys.argv[2:6]); name = sys.argv[6]
im = Image.open(f"msq_auto/产出/images/page_{page}.jpg").convert("RGB")
p = read_page(load_token("msq_auto/.msq_token.json"), 3892, page, 1491)["result"]["page"]
sx, sy = im.width / float(p["width"]), im.height / float(p["height"])
box = (int(box[0] * sx), int(box[1] * sy), int(box[2] * sx), int(box[3] * sy))
img = im.crop(box)
scale = min(3.0, 900 / img.width)
img = img.resize((int(img.width * scale), int(img.height * scale)))
img.save(f"work/{name}.png")
print("saved", img.size)
