# -*- coding: utf-8 -*-
"""只读：核对当前页是否还保留补字/补符。"""
import json
import sys

sys.path.insert(0, ".")
from msq_auto.api import load_token, read_page  # noqa: E402

token = load_token("msq_auto/.msq_token.json")
out = {}
for page in (5, 6, 7, 10, 15):
    cur = read_page(token, 3892, page, 1491)
    lines = (cur["result"].get("page") or {}).get("lines") or []
    words = [w for l in lines for w in (l.get("words") or [])]
    out[page] = {
        "words": len(words),
        "line_ends": sum(1 for w in words if w.get("isLineEnd")),
        "blank": sum(1 for w in words if (w.get("text") or "") == " "),
        "circle": sum(1 for w in words if (w.get("text") or "") == "○"),
        "one": sum(1 for w in words if (w.get("text") or "") == "一"),
        "box": sum(1 for w in words if (w.get("text") or "") == "□"),
        "has": {t: sum(1 for w in words if (w.get("text") or "") == t)
                for t in ("此", "皇", "居")},
        "one_pos": [w["position"] for w in words if (w.get("text") or "") == "一"][:5],
        "circle_pos": [w["position"] for w in words if (w.get("text") or "") == "○"][:5],
    }
with open("work/current_check.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print("ok")
