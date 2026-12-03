# -*- coding: utf-8 -*-
"""只读：确认补字/补符落库。"""
import json
import sys

sys.path.insert(0, ".")
from msq_auto.api import load_token, read_page  # noqa: E402

token = load_token("msq_auto/.msq_token.json")
checks = [(4, [447, 1155, 573, 1249], "此"),
          (7, [344, 2184, 454, 2285], "皇"),
          (10, [62, 1783, 113, 1845], "居")]
out = []
for page, box, want in checks:
    words = [w for l in (read_page(token, 3892, page, 1491)["result"]["page"]["lines"])
             for w in (l.get("words") or [])]
    cx = (box[0] + box[2]) / 2; cy = (box[1] + box[3]) / 2
    best = min(words, key=lambda w: abs((w["position"][0] + w["position"][2]) / 2 - cx)
               + abs((w["position"][1] + w["position"][3]) / 2 - cy))
    out.append({"page": page, "want": want, "got": best.get("text"),
                "pos": best.get("position")})
with open("work/override_landed.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print("done")
