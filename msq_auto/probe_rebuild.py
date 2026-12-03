# -*- coding: utf-8 -*-
"""probe_rebuild.py —— 不保存地试跑整页重建，输出自检报告与 overlay。

用法：
    python -m msq_auto.probe_rebuild --page 6
    python -m msq_auto.probe_rebuild --page 6 --no-ocr
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import api, boxfix, rebuild
from .lib.config import load_config
from guji_ocr_app.engine import OpenAIVisionClient


def main(argv=None):
    ap = argparse.ArgumentParser(prog="msq_auto.probe_rebuild")
    ap.add_argument("--page", type=int, required=True)
    ap.add_argument("--no-ocr", action="store_true")
    ap.add_argument("--qwen", action="store_true", help="横排再用 Qwen3B 做第二意见")
    ap.add_argument("--no-det", action="store_true", help="不用 RapidOCR 检测层")
    ap.add_argument("--det-side", type=int, default=1600)
    ap.add_argument("--ink-thr", type=int, default=135)
    ap.add_argument("--bimai", default="http://127.0.0.1:8800/v1")
    ap.add_argument("--ollama", default="http://127.0.0.1:11434/v1")
    args = ap.parse_args(argv)

    cfg = load_config()
    token = api.load_token(Path(cfg["auto_dir"]) / ".msq_token.json")
    data = api.read_page(token, cfg["book_id"], args.page, 1491)
    page = data["result"]["page"]
    img = boxfix.load_page_image(cfg["book_id"], args.page,
                                 Path(cfg["output_dir"]) / "images" / f"page_{args.page}.jpg")

    client_v = client_h = None
    if not args.no_ocr:
        client_v = OpenAIVisionClient(args.bimai, "local", "bimai", timeout=180)
        if args.qwen:
            client_h = OpenAIVisionClient(args.ollama, "ollama",
                                          "qwen2.5vl:3b", timeout=240)

    page_result, groups, report, meta = rebuild.run_page(
        img, page, client_v, client_h, ink_thr=args.ink_thr,
        use_det=not args.no_det, det_limit_side_len=args.det_side)

    out = Path(cfg["output_dir"])
    overlay = out / "overlays" / f"page_{args.page}_rebuild.png"
    rebuild.render_overlay(img, groups, overlay)

    print("== meta ==")
    print(json.dumps(meta, ensure_ascii=False))
    print("== report ==")
    print(json.dumps({k: v for k, v in report.items()
                      if k in ("ok", "n_groups", "n_words", "median")},
                     ensure_ascii=False))
    for k in ("missing", "multi", "overlaps", "empties", "len_mismatch"):
        if report.get(k):
            print(f"-- {k} ({len(report[k])}) --")
            for it in report[k][:20]:
                print("   ", it)
    print("== groups ==")
    for i, g in enumerate(groups):
        print(f"{i:3d} {g.orient} ({g.x0},{g.y0})-({g.x1},{g.y1}) "
              f"[{len(g.boxes)}] {g.text!r} alt={g.alt!r} note={g.note}")
    print("overlay:", overlay)

    rp = out / "reports" / f"rebuild_page_{args.page}.json"
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps({"meta": meta, "report": report,
                              "groups": [{"i": i, "orient": g.orient,
                                          "bbox": [g.x0, g.y0, g.x1, g.y1],
                                          "text": g.text, "alt": g.alt,
                                          "flag": g.flag, "note": g.note,
                                          "boxes": [b.as_tuple() for b in g.boxes]}
                                         for i, g in enumerate(groups)]},
                             ensure_ascii=False, indent=1), encoding="utf-8")
    return 0 if report["ok"] else 4


if __name__ == "__main__":
    raise SystemExit(main())
