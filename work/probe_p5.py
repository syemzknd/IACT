# -*- coding: utf-8 -*-
"""只读：看第 5 页候选位置附近的现有字。"""
import json
import sys

sys.path.insert(0, ".")
from msq_auto.api import load_token, read_page  # noqa: E402

token = load_token("msq_auto/.msq_token.json")
words = [w for l in (read_page(token, 3892, 5, 1491)["result"]["page"]["lines"])
         for w in (l.get("words") or [])]
out = {"ones": [{"text": w.get("text"), "pos": w.get("position")} for w in words
                if (w.get("text") or "") == "一"]}
for center in ([181, 1915], [1284, 1299], [283, 1294], [1192, 2432]):
    cx, cy = center
    near = sorted(words, key=lambda w: abs((w["position"][0] + w["position"][2]) / 2 - cx)
                  + abs((w["position"][1] + w["position"][3]) / 2 - cy))[:3]
    out["near_%s_%s" % (cx, cy)] = [
        {"text": w.get("text"), "pos": w.get("position"),
         "d": round(abs((w["position"][0] + w["position"][2]) / 2 - cx)
                    + abs((w["position"][1] + w["position"][3]) / 2 - cy), 1)} for w in near]
with open("work/p5_probe.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print("ok")
