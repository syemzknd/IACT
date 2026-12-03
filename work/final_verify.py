# -*- coding: utf-8 -*-
"""只读：最终回读核对。"""
import json
import sys

sys.path.insert(0, ".")
from msq_auto.api import load_token, read_page  # noqa: E402

token = load_token("msq_auto/.msq_token.json")
out = {}
for page in range(1, 16):
    cur = read_page(token, 3892, page, 1491)
    lines = (cur["result"].get("page") or {}).get("lines") or []
    words = [w for l in lines for w in (l.get("words") or [])]
    state = None
    for p in cur.get("page_state_list") or []:
        if p.get("pageCount") == page:
            state = p.get("pageProofreadState")
    out[page] = {
        "words": len(words),
        "lines": len(lines),
        "line_ends": sum(1 for w in words if w.get("isLineEnd")),
        "blank": sum(1 for w in words if (w.get("text") or "") == " "),
        "circle": sum(1 for w in words if (w.get("text") or "") == "○"),
        "one": sum(1 for w in words if (w.get("text") or "") == "一"),
        "missing": sum(1 for w in words if (w.get("text") or "") == "□"),
        "state": state,
    }
with open("work/final_verify.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print("done")
