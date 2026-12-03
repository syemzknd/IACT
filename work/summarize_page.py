# -*- coding: utf-8 -*-
"""只读：汇总某页 lines/words 结构。"""
import json
import sys

sys.path.insert(0, ".")
from msq_auto.api import load_token, read_page  # noqa: E402

page = int(sys.argv[1]) if len(sys.argv) > 1 else 6
token = load_token("msq_auto/.msq_token.json")
cur = read_page(token, 3892, page, 1491)
lines = (cur["result"].get("page") or {}).get("lines") or []
out = []
for i, l in enumerate(lines):
    ws = l.get("words") or []
    out.append({
        "i": i,
        "bbox": l.get("position"),
        "words": len(ws),
        "flags": sorted({w.get("wordFlag") for w in ws}),
        "first": [(w.get("text"), w.get("position")) for w in ws[:4]],
        "last": [(w.get("text"), w.get("position"), w.get("isLineEnd")) for w in ws[-3:]],
    })
with open("work/page_%d_lines.json" % page, "w", encoding="utf-8") as f:
    json.dump({"page": page, "n_lines": len(lines), "lines": out}, f,
              ensure_ascii=False, indent=1)
print("lines", len(lines))
