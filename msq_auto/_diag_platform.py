# -*- coding: utf-8 -*-
"""只读诊断：把平台已保存的框转成 groups，跑几何自检（漏框/一框多字/重叠）。"""
import json
import sys
from pathlib import Path

from . import boxfix, rebuild
from .lib.config import load_config


def groups_from_platform(page: dict, sx: float, sy: float) -> list[rebuild.Group]:
    groups = []
    for l in page.get("lines") or []:
        boxes, texts = [], []
        for w in l["words"]:
            x0, y0, x1, y1 = [int(round(v * (sx if i % 2 == 0 else sy)))
                              for i, v in enumerate(w["position"])]
            boxes.append(rebuild.CharBox(x0, y0, x1, y1))
            texts.append(w.get("text") or "")
        if boxes:
            groups.append(rebuild.Group(boxes=boxes, orient="v",
                                        text="".join(texts)))
    return groups


def main():
    page_no = int(sys.argv[1])
    cfg = load_config()
    out = Path(cfg["output_dir"])
    page = json.load(open(out / f"platform_page_{page_no}.json", encoding="utf-8"))
    img = boxfix.load_page_image(cfg["book_id"], page_no,
                                 out / "images" / f"page_{page_no}.jpg")
    groups = groups_from_platform(page, img.width / float(page["width"]),
                                  img.height / float(page["height"]))
    result, groups, report = rebuild.run_from_groups(img, page, groups)
    print(json.dumps({k: report[k] for k in
                      ("ok", "geom_ok", "text_ok", "n_groups", "n_words", "median")},
                     ensure_ascii=False))
    for k in ("missing", "multi", "overlaps", "empties", "len_mismatch", "unknown"):
        v = report.get(k) or []
        print(f"-- {k} ({len(v)}) --")
        for it in v[:30]:
            print("   ", it)
    rebuild.render_overlay(img, groups, out / "overlays" / f"page_{page_no}_platform_check.png")


if __name__ == "__main__":
    main()
