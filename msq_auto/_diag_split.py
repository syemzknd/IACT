# -*- coding: utf-8 -*-
"""只读诊断：打印某页某列在 segment_region 中的切分依据。"""
import sys
import numpy as np

from . import boxfix, rebuild, textdet
from .lib.config import load_config
from pathlib import Path

page = int(sys.argv[1]) if len(sys.argv) > 1 else 4
cx = int(sys.argv[2]) if len(sys.argv) > 2 else 290
cy = int(sys.argv[3]) if len(sys.argv) > 3 else 1200

cfg = load_config()
img = boxfix.load_page_image(cfg["book_id"], page,
                            Path(cfg["output_dir"]) / "images" / f"page_{page}.jpg")
gray = rebuild.load_gray(img)
paper = rebuild.paper_bbox(gray)
frame = rebuild.frame_bbox(gray, paper)
mask = rebuild.text_mask(gray)
inside = np.zeros_like(mask)
inside[paper[1]:paper[3], paper[0]:paper[2]] = mask[paper[1]:paper[3], paper[0]:paper[2]]
comps = rebuild._components(inside)
med_w, med_h = rebuild.estimate_char_size(comps)
print(f"med_w={med_w} med_h={med_h} paper={paper} frame={frame}")

rgb = np.asarray(img.convert("RGB"))
regions = textdet.detect_regions(rgb, limit_side_len=1600)
print("n_regions", len(regions))
for r in regions:
    x0, y0, x1, y1 = r["bbox"]
    if x0 - 10 <= cx <= x1 + 10 and y0 - 10 <= cy <= y1 + 10:
        print("REGION", r)
        bb = list(r["bbox"])
        rw, rh = x1 - x0, y1 - y0
        if rh > 1.45 * rw:
            pad_y = int(0.30 * med_h)
            bb[1] -= pad_y
            bb[3] += pad_y
        boxes = rebuild.segment_region(inside, bb, med_w, med_h)
        print("boxes", len(boxes))
        for b in boxes:
            print("   ", b.as_tuple(), "w", b.w, "h", b.h)
        # 手动复算列内 bands
        x0c, y0c = max(0, int(bb[0])), max(0, int(bb[1]))
        x1c, y1c = min(inside.shape[1], int(bb[2])), min(inside.shape[0], int(bb[3]))
        sub = (inside[y0c:y1c, x0c:x1c] > 0)
        rh2 = y1c - y0c
        sub[:, sub.sum(axis=0) > 0.90 * rh2] = False
        prof = sub.astype(np.uint8).sum(axis=1)
        bands = rebuild._bands(prof, rh2, max(2, 0.10 * med_h),
                               max(4, 0.12 * med_h), 150, valley=0.05)
        print("raw bands", [(c, d, d - c) for c, d in bands])
        print("merged", [(c, d, d - c) for c, d in rebuild._merge_bands(bands, med_h)])
