# -*- coding: utf-8 -*-
"""只读：为“整列缺框”的区域切分逐字框并识别，输出可直接写进 page_fixes 的 add_line。"""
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
med_w, med_h = rebuild.estimate_char_size(rebuild._components(inside))
print("med", med_w, med_h)
page_px = json.load(open(Path(cfg["output_dir"]) / f"platform_page_{page_no}.json",
                         encoding="utf-8"))

raw = rebuild.segment_region(inside, (x0, y0, x1, y1), med_w, med_h)
boxes = []
for b in raw:
    n = max(1, int(round(b.h / (0.95 * med_h))))
    if b.h > 1.40 * med_h and n > 1:
        step = b.h / n
        boxes.extend(rebuild.CharBox(b.x0, int(b.y0 + i * step), b.x1,
                                     int(b.y0 + (i + 1) * step)) for i in range(n))
    else:
        boxes.append(b)

client = OpenAIVisionClient("http://127.0.0.1:8800/v1", "local", "bimai", timeout=180)
rgb = np.asarray(img.convert("RGB"))
sx = img.width / float(page_px["width"])
sy = img.height / float(page_px["height"])
texts, page_boxes = [], []
for b in boxes:
    cr = rgb[max(0, b.y0 - 4):b.y1 + 4, max(0, b.x0 - 4):b.x1 + 4]
    cr = cv2.resize(cr, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    t = client.chat("图中只有一个汉字（古籍刻本字形）。只输出这一个字，繁体，不要解释、不要标点。看不清就输出 □。", cr)
    t = (t.strip() or "□")[0]
    texts.append(t)
    page_boxes.append([round(b.x0 / sx, 1), round(b.y0 / sy, 1),
                       round(b.x1 / sx, 1), round(b.y1 / sy, 1)])
    print(b.as_tuple(), repr(t))
print("TEXTS", "".join(texts))
print(json.dumps({"boxes": page_boxes, "texts": texts}, ensure_ascii=False))
