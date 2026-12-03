# -*- coding: utf-8 -*-
"""只读：检查 orderNumber/indexSort 与几何顺序。"""
import json
import sys

sys.path.insert(0, ".")
from msq_auto.api import load_token, read_page  # noqa: E402

page = int(sys.argv[1]) if len(sys.argv) > 1 else 6
token = load_token("msq_auto/.msq_token.json")
lines = (read_page(token, 3892, page, 1491)["result"].get("page") or {}).get("lines") or []
out = []
for i, l in enumerate(lines):
    ws = l.get("words") or []
    ords = [w.get("orderNumber") for w in ws]
    out.append({
        "i": i,
        "line_keys": sorted(l.keys()),
        "indexSort": l.get("indexSort"), "sortIndex": l.get("sortIndex"),
        "words": len(ws),
        "order_values": sorted({o for o in ords if o is not None}),
        "order_sample": ords[:30],
        "array_last": (ws[-1].get("text"), ws[-1].get("position")) if ws else None,
        "geo_bottom": max(((w.get("position") or [0, 0])[3], w.get("text"),
                           w.get("position")) for w in ws) if ws else None,
    })
with open("work/page_%d_order.json" % page, "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print("lines", len(lines))
