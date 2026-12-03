# -*- coding: utf-8 -*-
"""probe_fix.py —— 不保存地试跑配置里的局部修框（page_fixes）。

用法：
    python -m msq_auto.probe_fix --page 4
    python -m msq_auto.probe_fix --page 5 --show-uncovered
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import api, boxfix, pagefix
from .lib.config import load_config


def main(argv=None):
    ap = argparse.ArgumentParser(prog="msq_auto.probe_fix")
    ap.add_argument("--page", type=int, required=True)
    ap.add_argument("--show-uncovered", action="store_true",
                    help="列出没被框覆盖的字块（补漏框候选）")
    args = ap.parse_args(argv)

    cfg = load_config()
    tok = api.load_token(Path(cfg["auto_dir"]) / ".msq_token.json")
    result = api.read_page(tok, cfg["book_id"], args.page, 1491)["result"]
    img = boxfix.load_page_image(cfg["book_id"], args.page,
                                 Path(cfg["output_dir"]) / "images" / f"page_{args.page}.jpg")
    sx, sy = img.width / float(result["page"]["width"]), img.height / float(result["page"]["height"])

    spec = (cfg.get("page_fixes") or {}).get(str(args.page)) or {}
    done = pagefix.apply_ops(result, spec, sx, sy) if spec else {"merge": 0, "insert": 0, "drop": 0}
    print("ops:", done)

    _, _, report = pagefix.check(img, result["page"])
    print(json.dumps({k: report[k] for k in
                      ("ok", "geom_ok", "text_ok", "n_groups", "n_words", "median")},
                     ensure_ascii=False))
    for k in ("missing", "multi", "overlaps", "empties", "len_mismatch"):
        v = report.get(k) or []
        print(f"-- {k} ({len(v)}) --")
        for it in v[:20]:
            print("   ", it)

    if args.show_uncovered:
        groups = pagefix.groups_from_page(result["page"], sx, sy)
        print("== uncovered ==")
        for it in pagefix.uncovered_chars(img, result["page"], groups):
            print("   ", it)

    ov = Path(cfg["output_dir"]) / "overlays" / f"page_{args.page}_fix.png"
    pagefix.render(img, result["page"], ov)
    print("overlay:", ov)
    Path(cfg["output_dir"]).joinpath("reports").mkdir(parents=True, exist_ok=True)
    (Path(cfg["output_dir"]) / "reports" / f"fix_page_{args.page}.json").write_text(
        json.dumps({"report": report, "ops": done,
                    "page": result["page"]}, ensure_ascii=False, indent=1),
        encoding="utf-8")
    return 0 if report.get("ok") else 4


if __name__ == "__main__":
    raise SystemExit(main())
