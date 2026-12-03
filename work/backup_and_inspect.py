# -*- coding: utf-8 -*-
"""备份现有 15 页结果；对比重识别返回与已保存结果的差异。"""
import hashlib
import json
import os
import sys

sys.path.insert(0, ".")
from msq_auto.api import load_token, read_page  # noqa: E402

OUT = "work/backup_2026-11-28"
os.makedirs(OUT, exist_ok=True)
token = load_token("msq_auto/.msq_token.json")


def sig(result):
    lines = (result.get("page") or {}).get("lines") or []
    h = hashlib.md5()
    n = 0
    ends = 0
    flags = {}
    for l in lines:
        for w in l.get("words") or []:
            n += 1
            ends += 1 if w.get("isLineEnd") else 0
            flags[w.get("wordFlag")] = flags.get(w.get("wordFlag"), 0) + 1
            p = w.get("position") or []
            h.update(("%s|%s|%s" % (w.get("text"), p, w.get("isLineEnd"))).encode("utf-8"))
    return {"words": n, "line_ends": ends, "flags": flags, "md5": h.hexdigest(),
            "lines": len(lines)}


report = {}
for page in range(1, 16):
    try:
        cur = read_page(token, 3892, page, 1491)
        result = cur["result"]
        with open(os.path.join(OUT, "page_%02d.json" % page), "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=1)
        report[page] = {"state": (cur.get("dto") or {}).get("pageState"),
                        **sig(result)}
    except Exception as e:
        report[page] = {"error": str(e)}

# 对比第 2 页重识别返回
try:
    reocr = json.load(open("work/reocr_api_2.json", encoding="utf-8"))["files"][0]
    report["reocr_page2"] = sig(reocr)
    report["saved_page2"] = sig(json.load(open(os.path.join(OUT, "page_02.json"), encoding="utf-8")))
except Exception as e:
    report["reocr_cmp_error"] = str(e)

with open("work/backup_report.json", "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=1)
print("done")
