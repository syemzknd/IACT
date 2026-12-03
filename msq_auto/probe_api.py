# -*- coding: utf-8 -*-
"""probe_api.py —— 验证当前真实接口：账号、读页、可选保存。

用法：
    python -m msq_auto.probe_api --page 2
    python -m msq_auto.probe_api --page 2 --save   # 原样回存，验证保存接口
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import api
from .lib.config import load_config
from .lib.log import info, error, set_log_file


def main(argv=None):
    ap = argparse.ArgumentParser(prog="msq_auto.probe_api")
    ap.add_argument("--page", type=int, default=2)
    ap.add_argument("--proofread-id", type=int, default=1491)
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args(argv)
    cfg = load_config()
    set_log_file(Path(cfg["log_dir"]) / "probe_api.log")
    tok_path = Path(cfg["auto_dir"]).parent / "msq_auto" / ".msq_token.json"
    if not tok_path.exists():
        tok_path = Path(cfg["auto_dir"]) / ".msq_token.json"
    token = api.load_token(tok_path)

    acct = api.get_account(token)
    uid = acct.get("id")
    info(f"账号：{acct.get('userName') or acct.get('name')} id={uid}")

    data = api.read_page(token, cfg["book_id"], args.page, args.proofread_id)
    result = data["result"]
    page = result.get("page") or {}
    lines = page.get("lines") or []
    info(f"第 {args.page} 页：page={page.get('width')}x{page.get('height')} "
         f"lines={len(lines)} words={sum(len(l.get('words') or []) for l in lines)}")
    info(f"result keys={list(result.keys())}")
    if lines:
        t0 = "".join(w.get("text", "") for w in lines[0].get("words", []))
        info(f"L0: {t0}")
    out = Path(cfg["output_dir"]) / "api" / f"page_{args.page}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"result": result, "dto": data["dto"],
                               "page_state_list": data["page_state_list"]},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    info(f"已写出 {out}")

    if args.save:
        resp = api.save_page(token, cfg["book_id"], args.page, result, uid)
        info(f"保存响应：{json.dumps(resp, ensure_ascii=False)[:500]}")
        if resp.get("code") == 200:
            again = api.read_page(token, cfg["book_id"], args.page, args.proofread_id)
            lines2 = (again["result"].get("page") or {}).get("lines") or []
            ok = sum(len(l.get("words") or []) for l in lines2) == sum(len(l.get("words") or []) for l in lines)
            info(f"回读校验：words 数一致={ok}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
