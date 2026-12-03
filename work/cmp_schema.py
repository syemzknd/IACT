# -*- coding: utf-8 -*-
"""对比「已保存页结果」与「重识别返回结果」的结构。"""
import json
import sys

sys.path.insert(0, ".")
from msq_auto.api import load_token, read_page  # noqa: E402


def shape(obj, depth=0, maxd=3):
    if depth > maxd:
        return type(obj).__name__
    if isinstance(obj, dict):
        return {k: shape(v, depth + 1, maxd) for k, v in obj.items()}
    if isinstance(obj, list):
        return [shape(obj[0], depth + 1, maxd)] if obj else []
    return type(obj).__name__


page = int(sys.argv[1]) if len(sys.argv) > 1 else 2
token = load_token("msq_auto/.msq_token.json")
cur = read_page(token, 3892, page, 1491)
reocr = json.load(open("work/reocr_api_%d.json" % page, encoding="utf-8"))
out = {
    "saved_top_keys": list((cur["result"] or {}).keys()),
    "saved_shape": shape(cur["result"]),
    "reocr_file_keys": list(reocr["files"][0].keys()),
    "reocr_shape": shape(reocr["files"][0]),
    "saved_words": sum(len(l.get("words") or []) for l in (cur["result"].get("page", {}).get("lines") or [])),
    "reocr_words": sum(len(l.get("words") or []) for l in (reocr["files"][0].get("page", {}).get("lines") or [])),
}
with open("work/schema_cmp.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print("written")
