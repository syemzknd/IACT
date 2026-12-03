# -*- coding: utf-8 -*-
"""probe.py —— 诊断：登录态、第 N 页数据、画布对象、按钮与状态。

用法：
    python -m msq_auto.probe --page 2
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import page_ops
from .lib.browser import BrowserSession, screenshot
from .lib.config import load_config
from .lib.log import error, info, set_log_file
from .login import is_logged_in, dismiss_update_modal


def main(argv=None):
    ap = argparse.ArgumentParser(prog="msq_auto.probe")
    ap.add_argument("--page", type=int, default=2)
    args = ap.parse_args(argv)
    cfg = load_config()
    set_log_file(Path(cfg["log_dir"]) / f"probe_{args.page}.log")

    with BrowserSession(cfg, minimized=True, label="probe") as (ctx, page):
        page.goto(cfg["base_url"] + "/#/galleryList", wait_until="domcontentloaded", timeout=60000)
        page.wait_for_timeout(1500)
        if not is_logged_in(page, cfg):
            error("未登录：先运行 python -m msq_auto.login（人工补一次验证码）")
            return 2
        info("登录态有效")
        dismiss_update_modal(page)

        page_ops.open_page(page, cfg, args.page)
        screenshot(page, cfg, f"probe_p{args.page}")

        lines = page_ops.get_lines(page)
        fab = page_ops.get_fabric(page)
        st = page_ops.get_page_states(page)

        info(f"第 {args.page} 页：{lines['nLines'] if lines else 0} 列 / "
             f"{lines['nWords'] if lines else 0} 字")
        if lines:
            info("文字：" + page_ops.dump_lines_summary(lines))
        if fab:
            info(f"Fabric：{fab['width']}x{fab['height']}，对象 {len(fab['objects'])} 个，"
                 f"viewportTransform={fab['viewportTransform']}")
            types = {}
            for o in fab["objects"]:
                types[o.get("dataType")] = types.get(o.get("dataType"), 0) + 1
            info(f"对象类型：{types}")
        if st:
            info(f"页面状态：book={st.get('bookPageStatus')} "
                 f"pages={[(p['n'], p['state']) for p in st.get('pages', [])]}")

        out = Path(cfg["output_dir"]) / "probe" / f"page_{args.page}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"lines": lines, "fabric": fab, "states": st,
                                   "page_num": args.page}, ensure_ascii=False, indent=1),
                       encoding="utf-8")
        info(f"诊断数据已写出：{out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
