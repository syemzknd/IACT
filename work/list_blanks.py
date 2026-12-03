# -*- coding: utf-8 -*-
"""只读：列出空白框及其前后字。"""
import json
import sys

sys.path.insert(0, ".")
from msq_auto.api import load_token, read_page  # noqa: E402

pages = [int(x) for x in sys.argv[1:]] or [7]
token = load_token("msq_auto/.msq_token.json")
out = {}
for page in pages:
    lines = (read_page(token, 3892, page, 1491)["result"].get("page") or {}).get("lines") or []
    rows = []
    for li, l in enumerate(lines):
        ws = l.get("words") or []
        for wi, w in enumerate(ws):
            if (w.get("text") or "") == " ":
                prev = ws[wi - 1] if wi > 0 else None
                nxt = ws[wi + 1] if wi + 1 < len(ws) else None
                rows.append({"li": li, "wi": wi, "pos": w.get("position"),
                             "flag": w.get("wordFlag"),
                             "prev": (prev or {}).get("text"), "prev_pos": (prev or {}).get("position"),
                             "next": (nxt or {}).get("text"), "next_pos": (nxt or {}).get("position")})
    out[page] = rows
with open("work/blanks.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print("done")
