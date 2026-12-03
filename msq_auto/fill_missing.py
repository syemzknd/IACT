# -*- coding: utf-8 -*-
"""fill_missing.py —— 自动补漏字框（未覆盖墨迹块 → 识别 → 插入最近的列）。

用法：
    python -m msq_auto.fill_missing --page 6            # 试跑，出 overlay
    python -m msq_auto.fill_missing --page 6 --save     # 自检通过后保存
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import api, boxfix, pagefix
from .lib.config import load_config
from guji_ocr_app.engine import OpenAIVisionClient


def main(argv=None):
    ap = argparse.ArgumentParser(prog="msq_auto.fill_missing")
    ap.add_argument("--page", type=int, required=True)
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--cover", type=float, default=0.50)
    ap.add_argument("--reviews", default="",
                    help="复核覆盖表 JSON：{'x0,y0': '字'}（page 坐标取整）")
    ap.add_argument("--bimai", default="http://127.0.0.1:8800/v1")
    args = ap.parse_args(argv)

    cfg = load_config()
    tok = api.load_token(Path(cfg["auto_dir"]) / ".msq_token.json")
    data = api.read_page(tok, cfg["book_id"], args.page, 1491)
    result = data["result"]
    img = boxfix.load_page_image(cfg["book_id"], args.page,
                                 Path(cfg["output_dir"]) / "images" / f"page_{args.page}.jpg")
    client = OpenAIVisionClient(args.bimai, "local", "bimai", timeout=120)
    texts = {}
    if args.reviews:
        texts = json.loads(Path(args.reviews).read_text(encoding="utf-8"))

    _, _, before = pagefix.check(img, result["page"])
    print("before:", {k: len(before.get(k) or []) for k in ("missing", "multi", "overlaps")})
    added = pagefix.fill_missing(result["page"], img, client,
                                 cover_thr=args.cover, texts=texts)
    spec = (cfg.get("page_fixes") or {}).get(str(args.page)) or {}
    if spec:
        print("config ops:", pagefix.apply_ops(result, spec,
                                               img.width / float(result["page"]["width"]),
                                               img.height / float(result["page"]["height"])))
    print("added", len(added["added"]))
    for a in added["added"]:
        print("   ", a)
    print("skipped", len(added["skipped"]))
    for a in added["skipped"]:
        print("   ", a)

    _, _, after = pagefix.check(img, result["page"])
    print("after:", json.dumps({k: after[k] for k in
                                ("geom_ok", "text_ok", "n_groups", "n_words")},
                               ensure_ascii=False))
    for k in ("missing", "multi", "overlaps", "empties", "len_mismatch"):
        v = after.get(k) or []
        print(f"-- {k} ({len(v)}) --")
        for it in v[:15]:
            print("   ", it)
    ov = Path(cfg["output_dir"]) / "overlays" / f"page_{args.page}_fill.png"
    pagefix.render(img, result["page"], ov)
    print("overlay:", ov)
    rev = Path(cfg["output_dir"]) / "reviews" / f"page_{args.page}_fill.json"
    rev.parent.mkdir(parents=True, exist_ok=True)
    rev.write_text(json.dumps({
        "added": added["added"], "skipped": added["skipped"],
        "keys": {"%.0f,%.0f" % (a["bbox"][0], a["bbox"][1]): a["text"]
                 for a in added["added"]}}, ensure_ascii=False, indent=1),
        encoding="utf-8")
    print("review:", rev)

    if args.save and not after["multi"] and not [o for o in (after.get("overlaps") or [])
                                                if o[2] >= 0.30]:
        uid = api.get_account(tok).get("id")
        resp = api.save_page(tok, cfg["book_id"], args.page, result, uid)
        if resp.get("code") not in (None, 200):
            raise RuntimeError(f"保存失败 {resp}")
        again = api.read_page(tok, cfg["book_id"], args.page, 1491)
        n_back = sum(len(l.get("words") or []) for l in again["result"]["page"]["lines"])
        n_sent = sum(len(l.get("words") or []) for l in result["page"]["lines"])
        if n_back != n_sent:
            raise RuntimeError(f"回读字数不一致 {n_sent}→{n_back}")
        st = None
        for p in again.get("page_state_list") or []:
            if p.get("pageCount") == args.page:
                st = p.get("pageProofreadState")
        if st != "OCR_PROOFREADED":
            raise RuntimeError(f"保存后状态 {st}")
        print(f"✔ 已保存 {n_sent} 字，状态 {st}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
