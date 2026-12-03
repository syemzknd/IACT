# -*- coding: utf-8 -*-
"""probe_judge_bimai.py —— 平台 OCR + BiMai 双模型判断（只报告不改）。

用法：python -m msq_auto.probe_judge_bimai --page 2
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from . import api, boxfix, judge
from .lib.config import load_config
from .lib.log import info, set_log_file


def main(argv=None):
    ap = argparse.ArgumentParser(prog="msq_auto.probe_judge_bimai")
    ap.add_argument("--page", type=int, default=2)
    ap.add_argument("--proofread-id", type=int, default=1491)
    ap.add_argument("--base", default="http://127.0.0.1:8800/v1")
    ap.add_argument("--hint", action="store_true")
    args = ap.parse_args(argv)
    cfg = load_config()
    set_log_file(Path(cfg["log_dir"]) / "probe_judge_bimai.log")
    token = api.load_token(Path(cfg["auto_dir"]) / ".msq_token.json")

    data = api.read_page(token, cfg["book_id"], args.page, args.proofread_id)
    img_path = Path(cfg["output_dir"]) / "images" / f"page_{args.page}.jpg"
    boxfix.load_page_image(cfg["book_id"], args.page, img_path)
    img_rgb = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.uint8)

    from guji_ocr_app.engine import OpenAIVisionClient
    client = OpenAIVisionClient(args.base, "local", "bimai", timeout=180)
    rep = judge.judge_page_bimai(data["result"], img_rgb, client, hint=args.hint)
    agree = rep["nWords"] - rep["nFlags"] - rep["nAbstain"]
    info(f"第 {args.page} 页双模型：{rep['nWords']} 字，一致 {agree}，"
         f"分歧 {rep['nFlags']}，无BiMai票 {rep['nAbstain']}")
    for f in rep["flags"]:
        ev = f["evidence"]
        info(f"  L{f['li']}W{f['wi']} 平台={f['current']} BiMai={f['chosen']} "
             f"模板(平台={ev.get('template_current')} BiMai={ev.get('template_bimai')})")
    out = Path(cfg["output_dir"]) / "judge" / f"page_{args.page}_bimai.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    info(f"报告：{out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
