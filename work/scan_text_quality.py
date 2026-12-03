# -*- coding: utf-8 -*-
"""只读：全册文本质量扫描（低分/□/可疑字符）。"""
import json
import re
import sys
from statistics import median

sys.path.insert(0, ".")
from msq_auto.api import load_token, read_page  # noqa: E402

CJK = re.compile(r"[㐀-鿿豈-﫿]")
token = load_token("msq_auto/.msq_token.json")
out = {}
for page in range(1, 16):
    cur = read_page(token, 3892, page, 1491)
    lines = (cur["result"].get("page") or {}).get("lines") or []
    scores, low, box, odd = [], [], [], []
    n = 0
    for l in lines:
        for w in l.get("words") or []:
            t = w.get("text") or ""
            s = w.get("score")
            if t == " ":
                continue
            n += 1
            if isinstance(s, (int, float)):
                scores.append(s)
            if isinstance(s, (int, float)) and s < 60:
                low.append({"text": t, "score": s, "choices": w.get("choices"),
                            "pos": w.get("position")})
            if "□" in t:
                box.append({"text": t, "score": s, "pos": w.get("position")})
            if t and not CJK.search(t) and t not in "○●■◆":
                odd.append({"text": t, "score": s, "pos": w.get("position")})
    out[page] = {"words": n, "median_score": round(median(scores), 1) if scores else None,
                 "n_low": len(low), "low": low[:20],
                 "n_box": len(box), "box": box[:20],
                 "n_odd": len(odd), "odd": odd[:20]}
with open("work/text_quality.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print("done")
