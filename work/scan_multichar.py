# -*- coding: utf-8 -*-
"""只读：全册扫描多字框/空字/异常框。"""
import json
import sys

sys.path.insert(0, ".")
from msq_auto.api import load_token, read_page  # noqa: E402

token = load_token("msq_auto/.msq_token.json")
out = {}
for page in range(1, 16):
    cur = read_page(token, 3892, page, 1491)
    lines = (cur["result"].get("page") or {}).get("lines") or []
    multi, empty, whites = [], [], 0
    for li, l in enumerate(lines):
        for wi, w in enumerate(l.get("words") or []):
            t = w.get("text") or ""
            if len(t) > 1:
                multi.append({"li": li, "wi": wi, "text": t, "flag": w.get("wordFlag"),
                              "pos": w.get("position")})
            if t == "":
                empty.append({"li": li, "wi": wi, "flag": w.get("wordFlag"),
                              "pos": w.get("position")})
            if t == " ":
                whites += 1
    out[page] = {"lines": len(lines), "multi": multi[:30], "n_multi": len(multi),
                 "empty": empty[:20], "n_empty": len(empty), "n_blank": whites}
with open("work/multichar_scan.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print("done")
