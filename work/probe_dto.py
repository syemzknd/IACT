# -*- coding: utf-8 -*-
"""看 readPageResultDetail 的 dto 字段与页面状态。"""
import json
import sys

sys.path.insert(0, ".")
from msq_auto.api import load_token, read_page  # noqa: E402

token = load_token("msq_auto/.msq_token.json")
cur = read_page(token, 3892, 2, 1491)
dto = cur["dto"]
out = {
    "dto_keys": list(dto.keys()),
    "dto_scalars": {k: v for k, v in dto.items() if not isinstance(v, (dict, list))},
    "page_state_list_len": len(cur.get("page_state_list") or []),
    "page_state_sample": (cur.get("page_state_list") or [])[:3],
    "book_state": cur.get("book_state"),
}
with open("work/dto_probe.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print("written")
