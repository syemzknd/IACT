# -*- coding: utf-8 -*-
"""probe_judge.py —— 双模型（平台 OCR + RapidOCR）判断，只报告不改。

用法：python -m msq_auto.probe_judge --page 2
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
    ap = argparse.ArgumentParser(prog="msq_auto.probe_judge")
    ap.add_argument("--page", type=int, default=2)
    ap.add_argument("--proofread-id", type=int, default=1491)
    args = ap.parse_args(argv)
    cfg = load_config()
    set_log_file(Path(cfg["log_dir"]) / "probe_judge.log")
    token = api.load_token(Path(cfg["auto_dir"]) / ".msq_token.json")

    data = api.read_page(token, cfg["book_id"], args.page, args.proofread_id)
    img_path = Path(cfg["output_dir"]) / "images" / f"page_{args.page}.jpg"
    boxfix.load_page_image(cfg["book_id"], args.page, img_path)  # 确保已缓存
    img_rgb = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.uint8)

    from rapidocr_onnxruntime import RapidOCR
    engine = RapidOCR()
    rep = judge.judge_page_models(data["result"], img_rgb, engine)
    info(f"第 {args.page} 页双模型判断：{rep['nWords']} 字，"
         f"一致 {rep['nWords'] - rep['nFlags'] - rep['nAbstain']}，"
         f"分歧标记 {rep['nFlags']}，无第二意见 {rep['nAbstain']}")
    for f in rep["flags"][:40]:
        ev = f["evidence"]
        info(f"  L{f['li']}W{f['wi']} 平台={f['current']} Rapid={f['chosen']} "
             f"模板(平台={ev.get('template_current')} rapid={ev.get('template_rapid')})")
    out = Path(cfg["output_dir"]) / "judge" / f"page_{args.page}_models.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    info(f"报告：{out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
