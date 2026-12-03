# -*- coding: utf-8 -*-
"""lexicon.py —— 领域词典与异体/混淆表。

数据在 msq_auto/data/：
  variants.json       glyph_variants / ocr_confusions
  lexicon_med.json    中药/方剂词
  lexicon_names.json  人名/地名/官名
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

DATA = Path(__file__).parent / "data"


@lru_cache(maxsize=1)
def variants_data() -> dict:
    return json.loads((DATA / "variants.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _lexicons() -> dict:
    out = {}
    for p in DATA.glob("lexicon_*.json"):
        d = json.loads(p.read_text(encoding="utf-8"))
        terms = []
        for k, v in d.items():
            if isinstance(v, list):
                terms.extend(v)
        out[d.get("domain") or p.stem] = sorted(set(terms), key=len, reverse=True)
    return out


def terms(domain: str | None = None) -> list[str]:
    data = _lexicons()
    if domain:
        return data.get(domain, [])
    return sorted({t for v in data.values() for t in v}, key=len, reverse=True)


@lru_cache(maxsize=1)
def _norm_map() -> dict:
    m = {}
    for k in ("glyph_variants", "ocr_confusions"):
        for a, b in variants_data().get(k) or []:
            m[a] = b
    return m


def _norm(s: str) -> str:
    m = _norm_map()
    return "".join(m.get(c, c) for c in s)


def _edit(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def suggest(text: str, domain: str | None = None, max_dist: int = 1,
            max_len: int = 6) -> list[dict]:
    """在文本中找与词典词编辑距离 ≤ max_dist 的片段。"""
    out = []
    lex = terms(domain)
    n = len(text)
    for i in range(n):
        for L in range(2, min(max_len, n - i) + 1):
            seg = text[i:i + L]
            for t in lex:
                if len(t) != L:
                    continue
                d = _edit(_norm(seg), _norm(t))
                if 0 < d <= max_dist:
                    out.append({"start": i, "end": i + L, "old": seg,
                                "term": t, "dist": d})
    return out


def segment(text: str, domain: str | None = None, max_dist: int = 2,
            skip_cost: float = 1.0) -> list[dict]:
    """DP 把整段文本切成词典词，允许编辑距离纠错；返回最优切分。"""
    lex = terms(domain)
    n = len(text)
    INF = 1e9
    dp = [INF] * (n + 1)
    back = [None] * (n + 1)
    dp[0] = 0.0
    for i in range(n):
        if dp[i] >= INF:
            continue
        # 跳过单字
        if dp[i] + skip_cost < dp[i + 1]:
            dp[i + 1] = dp[i] + skip_cost
            back[i + 1] = (i, None, None, 0)
        for t in lex:
            L = len(t)
            if i + L > n:
                continue
            seg = text[i:i + L]
            d = _edit(_norm(seg), _norm(t))
            if d > max_dist:
                continue
            cost = dp[i] + 0.1 + d - 0.03 * L
            if cost < dp[i + L]:
                dp[i + L] = cost
                back[i + L] = (i, seg, t, d)
    out = []
    j = n
    while j > 0:
        b = back[j]
        if not b:
            break
        i, seg, term, d = b
        if term:
            out.append({"start": i, "end": j, "old": seg, "term": term, "dist": d})
        j = i
    return list(reversed(out))


def review_page(result: dict, domain: str) -> list[dict]:
    """对每行主文字做词典分词，输出候选改字（只提名，不落库）。"""
    out = []
    for li, line in enumerate((result.get("page") or {}).get("lines") or []):
        ws = [w for w in (line.get("words") or [])
              if (w.get("text") or "").strip() not in ("", " ", "○", "一", "□")
              and w.get("position")]
        if not ws:
            continue
        text = "".join((w.get("text") or "") for w in ws)
        for s in segment(text, domain):
            if s["old"] == s["term"]:
                continue
            out.append({"line": li, "old": s["old"], "term": s["term"],
                        "dist": s["dist"],
                        "pos": [ws[min(len(ws) - 1, s["start"])]["position"],
                                ws[min(len(ws) - 1, s["end"] - 1)]["position"]],
                        "context": text[max(0, s["start"] - 4):s["end"] + 4]})
    return out


def is_glyph_variant(a: str, b: str) -> bool:
    gv = {tuple(x) for x in variants_data().get("glyph_variants") or []}
    return (a, b) in gv or (b, a) in gv


def is_ocr_confusion(a: str, b: str) -> bool:
    oc = {tuple(x) for x in variants_data().get("ocr_confusions") or []}
    return (a, b) in oc or (b, a) in oc
