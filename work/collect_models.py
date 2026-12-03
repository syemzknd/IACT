# -*- coding: utf-8 -*-
"""只读：收集多检测模型结果（不保存平台页）。"""
import json
import os
import sys

sys.path.insert(0, ".")
from msq_auto import api, platform_redo as pr  # noqa: E402

PAGES = [5, 6, 7, 10, 15]
MODELS = [0, 1, 2, 4, 5]
os.makedirs("work/model_matrix", exist_ok=True)
token = api.load_token("msq_auto/.msq_token.json")
summary = {}
for page in PAGES:
    summary[page] = {}
    for m in MODELS:
        path = f"work/model_matrix/p{page}_det{m}.json"
        try:
            result = pr.reocr(token, 3892, page, det_model=m)
            with open(path, "w", encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False)
            lines = (result.get("page") or {}).get("lines") or []
            words = sum(len(l.get("words") or []) for l in lines)
            summary[page][m] = {"words": words, "lines": len(lines)}
            print(page, m, words, len(lines))
        except Exception as e:
            summary[page][m] = {"error": str(e)}
            print(page, m, "ERR", e)
with open("work/model_matrix/summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=1)
