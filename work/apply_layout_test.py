# -*- coding: utf-8 -*-
"""第 2 页：平台 V2 结果 + 每行末字换行，保存并回读。"""
import json
import sys

sys.path.insert(0, ".")
from msq_auto.api import load_token, read_page, save_page  # noqa: E402

PAGE = int(sys.argv[1]) if len(sys.argv) > 1 else 2
TOKEN = load_token("msq_auto/.msq_token.json")
raw = json.load(open("work/reocr_api_%d.json" % PAGE, encoding="utf-8"))["files"][0]
result = {k: raw[k] for k in ("correctAngle", "direction", "name", "order", "page",
                              "remainAmount", "size", "timeTake", "zoom") if k in raw}
lines = result["page"]["lines"]
n_end = 0
for line in lines:
    words = line.get("words") or []
    if words:
        words[-1]["isLineEnd"] = True
        n_end += 1
words = sum(len(l.get("words") or []) for l in lines)
print("before save: lines", len(lines), "words", words, "line_ends", n_end)
resp = save_page(TOKEN, 3892, PAGE, result, 1491)
print("save resp:", json.dumps(resp, ensure_ascii=False)[:300])
cur = read_page(TOKEN, 3892, PAGE, 1491)
saved = cur["result"]
sw = sum(len(l.get("words") or []) for l in (saved.get("page") or {}).get("lines") or [])
se = sum(1 for l in (saved.get("page") or {}).get("lines") or []
         for w in (l.get("words") or []) if w.get("isLineEnd"))
states = {p.get("pageCount"): p.get("pageProofreadState") for p in cur.get("page_state_list") or []}
print("readback: words", sw, "line_ends", se, "state", states.get(PAGE))
with open("work/apply_layout_test_%d.json" % PAGE, "w", encoding="utf-8") as f:
    json.dump({"result": result, "readback": saved, "resp": resp}, f, ensure_ascii=False, indent=1)
