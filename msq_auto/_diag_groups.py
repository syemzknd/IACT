# -*- coding: utf-8 -*-
"""只读：按 x 顺序打印重建报告里的分组。"""
import json
import sys
from pathlib import Path

p = int(sys.argv[1]) if len(sys.argv) > 1 else 5
d = json.load(open(Path("msq_auto/产出/reports") / f"rebuild_page_{p}.json",
                   encoding="utf-8"))
gs = d["groups"]
gs.sort(key=lambda g: (g["bbox"][0], g["bbox"][1]))
for g in gs:
    b = g["bbox"]
    print("x%4d-%4d y%5d-%5d n=%2d %s %r %s" % (
        b[0], b[2], b[1], b[3], len(g["boxes"]), g["orient"], g["text"], g["note"]))
