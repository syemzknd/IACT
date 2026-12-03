# -*- coding: utf-8 -*-
"""verify.py —— 全自动验收门。

一页的判断：
  1. 字框：undercovered 保守扩框（安全护栏内）
  2. 文本：平台 + BiMai（带提示）双模型
  3. 分歧分类：模板偏向平台/差距小 → 异体（保留）；模板明显偏 BiMai → 真分歧（复核）
  4. 验收门：真分歧=0 且 无票率≤阈值 → ACCEPT，否则 REVIEW

用法：
  python -m msq_auto.verify --page 2            # 只判定
  python -m msq_auto.verify --page 2 --apply    # 达标则应用扩框+保存
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from . import api, boxfix, judge, layout
from .lib.config import load_config
from .lib.log import info, set_log_file

FLAG_MARGIN = 0.10          # 模板明显偏 BiMai 的阈值
NO_VOTE_THRESHOLD = 0.15    # 无票率上限


def classify_flags(flags, margin: float = FLAG_MARGIN):
    variants, real = [], []
    for f in flags or []:
        ev = f.get("evidence") or {}
        tc = ev.get("template_current")
        tb = ev.get("template_bimai")
        if tc is None or tb is None or (tb - tc) <= margin:
            variants.append(f)
        else:
            real.append(f)
    return variants, real


def verify_page(result, img_gray: Image.Image, img_rgb: np.ndarray, client,
                no_vote_threshold: float = NO_VOTE_THRESHOLD,
                auto_blank: bool = True):
    box_fixes = boxfix.undercovered(result, img_gray)
    # 1) 列切分异常 → 按字框 x 重叠重新聚列
    reclumned = layout.rebuild_columns(result)
    lines = (result.get("page") or {}).get("lines") or []
    line_counts = [len(l.get("words") or []) for l in lines]
    layout_abnormal = [i for i, c in enumerate(line_counts) if c > 40]
    # 2) 双模型文本验证（用重切后的列）
    rep = judge.judge_page_bimai(result, img_rgb, client, hint=True)
    variants, real = classify_flags(rep.get("flags") or [])
    n = rep["nWords"]
    no_vote = rep["nAbstain"]
    no_vote_rate = no_vote / max(1, n)
    # 3) 版式：换行标识 + 空白框
    line_ends = layout.add_line_ends(result)
    gaps = layout.blank_gaps(result)
    blanks = layout.add_blank_boxes(result, gaps) if auto_blank else 0
    accept = (len(real) == 0) and (no_vote_rate <= no_vote_threshold) and not layout_abnormal
    return {
        "nWords": n,
        "nAgree": n - len(rep.get("flags") or []) - no_vote,
        "nVariants": len(variants),
        "nRealFlags": len(real),
        "nNoVote": no_vote,
        "noVoteRate": round(no_vote_rate, 3),
        "boxFixes": len(box_fixes),
        "recolumned": reclumned,
        "layoutAbnormal": layout_abnormal,
        "lineEnds": line_ends,
        "blankGaps": len(gaps),
        "blanks": blanks,
        "accept": accept,
        "realFlags": real,
        "variants": variants,
        "boxFixList": box_fixes,
        "bimai": rep,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(prog="msq_auto.verify")
    ap.add_argument("--page", type=int, default=2)
    ap.add_argument("--proofread-id", type=int, default=1491)
    ap.add_argument("--base", default="http://127.0.0.1:8800/v1")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--no-vote", type=float, default=NO_VOTE_THRESHOLD)
    args = ap.parse_args(argv)
    cfg = load_config()
    set_log_file(Path(cfg["log_dir"]) / "verify.log")
    token = api.load_token(Path(cfg["auto_dir"]) / ".msq_token.json")

    data = api.read_page(token, cfg["book_id"], args.page, args.proofread_id)
    img_path = Path(cfg["output_dir"]) / "images" / f"page_{args.page}.jpg"
    img_gray = boxfix.load_page_image(cfg["book_id"], args.page, img_path)
    img_rgb = np.asarray(img_gray.convert("RGB"), dtype=np.uint8)

    from guji_ocr_app.engine import OpenAIVisionClient
    client = OpenAIVisionClient(args.base, "local", "bimai", timeout=180)
    g = verify_page(data["result"], img_gray, img_rgb, client, args.no_vote)
    info(f"第 {args.page} 页验收：{g['nWords']} 字 | 一致 {g['nAgree']} | 异体 {g['nVariants']} | "
         f"真分歧 {g['nRealFlags']} | 无票 {g['nNoVote']}({g['noVoteRate']:.1%}) | "
         f"扩框 {g['boxFixes']} | 重切列 {g['recolumned']} | 换行 {g['lineEnds']} | "
         f"空白框 {g['blanks']}/{g['blankGaps']} → {'ACCEPT' if g['accept'] else 'REVIEW'}")

    out = Path(cfg["output_dir"]) / "verify" / f"page_{args.page}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({k: v for k, v in g.items() if k != "bimai"}, ensure_ascii=False, indent=1),
                   encoding="utf-8")

    if args.apply and g["accept"]:
        result = data["result"]
        for f in g["boxFixList"]:
            result["page"]["lines"][f["li"]]["words"][f["wi"]]["position"] = f["new_pos"]
        acct = api.get_account(token)
        resp = api.save_page(token, cfg["book_id"], args.page, result, acct.get("id"))
        info(f"已保存：{json.dumps(resp, ensure_ascii=False)[:200]}")
        again = api.read_page(token, cfg["book_id"], args.page, args.proofread_id)
        st = None
        for p in again.get("page_state_list") or []:
            if p.get("pageCount") == args.page:
                st = p.get("pageProofreadState")
        info(f"回读状态：{st}")
    info(f"报告：{out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
