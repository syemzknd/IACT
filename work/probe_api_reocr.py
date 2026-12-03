# -*- coding: utf-8 -*-
"""直接用 token 调 manualReOCROne，验证可离线批量。"""
import json
import sys
import time

import requests

sys.path.insert(0, ".")
from msq_auto.api import BASE, _headers, load_token  # noqa: E402

PAGE = int(sys.argv[1]) if len(sys.argv) > 1 else 2
TOKEN = load_token("msq_auto/.msq_token.json")
body = {
    "bookId": "3892", "pageNum": str(PAGE), "direction": 0, "original": 0,
    "imgEnhance": 0, "detModelId": 1, "clsModelId": 0, "isTiltCorrection": 0,
}
t0 = time.time()
r = requests.post(f"{BASE}/api/ocrResults/manualReOCROne", json=body,
                  headers=_headers(TOKEN), timeout=240)
print("status", r.status_code, "sec", round(time.time() - t0, 1), "len", len(r.text))
data = r.json()
print("code", data.get("code"), "msg", data.get("msg"))
with open("work/reocr_api_%d.json" % PAGE, "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False, indent=1)
files = (data.get("data") or {}).get("files") or []
for f_ in files:
    page = f_.get("page") or {}
    lines = page.get("lines") or []
    words = sum(len(l.get("words") or []) for l in lines)
    print("file", f_.get("name"), "dir", page.get("direction"), "lines", len(lines), "words", words,
          "size", page.get("width"), page.get("height"))
