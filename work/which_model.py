# -*- coding: utf-8 -*-
"""只读：当前页内容与哪个缓存模型一致。"""
import hashlib
import json
import sys

sys.path.insert(0, ".")
from msq_auto.api import load_token, read_page  # noqa: E402


def sig(result):
    lines = (result.get("page") or {}).get("lines") or []
    h = hashlib.md5()
    n = 0
    for l in lines:
        for w in l.get("words") or []:
            n += 1
            h.update(("%s|%s|%s" % (w.get("text"), w.get("position"), w.get("isLineEnd"))).encode())
    return n, h.hexdigest()


token = load_token("msq_auto/.msq_token.json")
out = {}
for page in (5, 6, 7, 10, 15):
    cur = read_page(token, 3892, page, 1491)["result"]
    cn, ch = sig(cur)
    matches = []
    for m in (0, 1, 2, 4, 5):
        try:
            r = json.load(open(f"work/model_matrix/p{page}_det{m}.json", encoding="utf-8"))
            n, h = sig(r)
            if h == ch:
                matches.append(m)
            out.setdefault(page, {})[f"det{m}"] = [n, h[:8]]
        except Exception as e:
            out.setdefault(page, {})[f"det{m}"] = str(e)
    out[page]["current"] = [cn, ch[:8]]
    out[page]["matches"] = matches
with open("work/which_model.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print("ok")
