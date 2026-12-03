# -*- coding: utf-8 -*-
"""只读：看候选中心附近的现有字。"""
import json
import sys

sys.path.insert(0, ".")
from msq_auto.api import load_token, read_page  # noqa: E402

token = load_token("msq_auto/.msq_token.json")
checks = {6: [(331, 649), (671, 710), (601, 767)],
          10: [(36, 1984), (164, 1924)]}
out = {}
for page, centers in checks.items():
    words = [w for l in (read_page(token, 3892, page, 1491)["result"]["page"]["lines"])
             for w in (l.get("words") or [])]
    out[page] = {}
    for cx, cy in centers:
        near = sorted(words, key=lambda w: abs((w["position"][0] + w["position"][2]) / 2 - cx)
                      + abs((w["position"][1] + w["position"][3]) / 2 - cy))[:5]
        out[page][f"{cx},{cy}"] = [
            {"text": w.get("text"), "pos": w.get("position"),
             "d": round(abs((w["position"][0] + w["position"][2]) / 2 - cx)
                        + abs((w["position"][1] + w["position"][3]) / 2 - cy), 1)}
            for w in near]
with open("work/probe_near.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print("ok")
