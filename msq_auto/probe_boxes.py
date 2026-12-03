# -*- coding: utf-8 -*-
"""probe_boxes.py —— 对一页做字框体检（只读，不保存）。

用法：python -m msq_auto.probe_boxes --page 2
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import api, boxfix
from .lib.config import load_config
from .lib.log import info, set_log_file


def main(argv=None):
    ap = argparse.ArgumentParser(prog="msq_auto.probe_boxes")
    ap.add_argument("--page", type=int, default=2)
    ap.add_argument("--proofread-id", type=int, default=1491)
    args = ap.parse_args(argv)
    cfg = load_config()
    set_log_file(Path(cfg["log_dir"]) / "probe_boxes.log")
    token = api.load_token(Path(cfg["auto_dir"]) / ".msq_token.json")

    data = api.read_page(token, cfg["book_id"], args.page, args.proofread_id)
    img = boxfix.load_page_image(cfg["book_id"], args.page,
                                 Path(cfg["output_dir"]) / "images" / f"page_{args.page}.jpg")
    rep = boxfix.analyze(data["result"], img)
    info(f"第 {args.page} 页字框体检：{rep['nWords']} 字，问题 {rep['nIssues']} 个 {rep['kinds']} scale={rep['scale']}")
    for it in rep["issues"][:30]:
        info(f"  L{it['li']} {it['text']!r} {it['kind']} {it.get('edges','')}")
    out = Path(cfg["output_dir"]) / "boxcheck" / f"page_{args.page}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    info(f"报告：{out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
