# -*- coding: utf-8 -*-
"""只读：某区域内逐字切分 + 覆盖率 + 逐字识别，用于补漏框的精确坐标。"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from . import boxfix, rebuild
from .lib.config import load_config
from guji_ocr_app.engine import OpenAIVisionClient

page_no = int(sys.argv[1])
x0, y0, x1, y1 = [int(v) for v in sys.argv[2:6]]
cfg = load_config()
img = boxfix.load_page_image(cfg["book_id"], page_no,
                             Path(cfg["output_dir"]) / "images" / f"page_{page_no}.jpg")
gray = rebuild.load_gray(img)
paper = rebuild.paper_bbox(gray)
mask = rebuild.text_mask(gray)
inside = np.zeros_like(mask)
inside[paper[1]:paper[3], paper[0]:paper[2]] = mask[paper[1]:paper[3], paper[0]:paper[2]]
comps = rebuild._components(inside)
med_w, med_h = rebuild.estimate_char_size(comps)
print("med", med_w, med_h)

platform = json.load(open(Path(cfg["output_dir"]) / f"platform_page_{page_no}.json",
                          encoding="utf-8"))
sx = img.width / float(platform["width"])
sy = img.height / float(platform["height"])
boxes = []
for l in platform["lines"]:
    for w in l["words"]:
        p = [v * (sx if i % 2 == 0 else sy) for i, v in enumerate(w["position"])]
        boxes.append(rebuild.CharBox(*[int(round(v)) for v in p]))

glyphs = rebuild.segment_region(inside, (x0, y0, x1, y1), med_w, med_h)
client = OpenAIVisionClient("http://127.0.0.1:8800/v1", "local", "bimai", timeout=180)
rgb = np.asarray(img.convert("RGB"))
for b in glyphs:
    cov = rebuild._covered_frac(b, boxes, inside)
    cr = rgb[max(0, b.y0 - 4):b.y1 + 4, max(0, b.x0 - 4):b.x1 + 4]
    cr = cv2.resize(cr, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
    t = client.chat("图中只有一个汉字（古籍刻本字形）。只输出这一个字，繁体，不要解释、不要标点。看不清就输出 □。", cr)
    print(b.as_tuple(), "w", b.w, "h", b.h, "cov", round(cov, 2), repr(t))
