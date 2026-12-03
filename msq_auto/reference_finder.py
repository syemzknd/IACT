# -*- coding: utf-8 -*-
"""reference_finder.py —— 自动找参考原文（维基文库）。

流程：页内抽短语 → 维基文库搜索 → 抓候选页 → 清洗 → 与页主文字列对齐打分
→ 覆盖率最高者写入 references/page_NN.txt（人工参考已存在则不覆盖）。
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import requests

from . import api, reference_sources, text_reference

UA = {"User-Agent": "guji-ocr-review/1.0 (local research)"}
CJK = re.compile(r"[㐀-鿿豈-﫿]")
API = "https://zh.wikisource.org/w/api.php"


def _phrases(text: str, n: int = 5, width: int = 12) -> list[str]:
    s = "".join(CJK.findall(text))
    if len(s) < width:
        return [s] if s else []
    out = []
    for frac in (0, 0.15, 0.35, 0.55, 0.75):
        i = min(max(0, int(len(s) * frac)), max(0, len(s) - width))
        w = s[i:i + width]
        if w not in out:
            out.append(w)
    return out[:n]


def _clean_wikitext(w: str) -> str:
    w = re.sub(r"<ref[^>]*>.*?</ref>", "", w, flags=re.S)
    w = re.sub(r"<[^>]+>", "", w)
    w = re.sub(r"\{\{[^{}]*\}\}", "", w)
    w = re.sub(r"\[\[[^\]|]*\|([^\]]*)\]\]", r"\1", w)
    w = re.sub(r"\[\[([^\]]*)\]\]", r"\1", w)
    w = re.sub(r"'{2,}", "", w)
    w = re.sub(r"==+[^=]*==+", "", w)
    return w


def _search(phrase: str, limit: int = 6) -> list[str]:
    r = requests.get(API, params={"action": "query", "list": "search",
                                  "srsearch": phrase, "format": "json",
                                  "srlimit": limit}, headers=UA, timeout=30)
    r.raise_for_status()
    return [x["title"] for x in (r.json().get("query", {}).get("search") or [])]


def _fetch(title: str) -> str:
    r = requests.get(API, params={"action": "parse", "page": title,
                                  "prop": "wikitext", "format": "json",
                                  "formatversion": 2}, headers=UA, timeout=40)
    r.raise_for_status()
    w = (r.json().get("parse") or {}).get("wikitext") or ""
    return _clean_wikitext(w)


def _coverage(page_text: str, ref: str) -> float:
    import difflib
    a = "".join(CJK.findall(page_text))
    b = "".join(CJK.findall(ref))
    if not a or not b:
        return 0.0
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    return sum(blk.size for blk in sm.get_matching_blocks()) / len(a)


def find(cfg, token, pages=None):
    ref_dir = Path(cfg.get("reference_dir") or "msq_auto/references")
    ref_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    for page in (pages or range(1, 16)):
        cur = api.read_page(token, cfg["book_id"], page,
                            cfg.get("proofread_id") or 1491)["result"]
        chars = text_reference._main_chars(cur, page)
        text = "".join(c["c"] for c in chars)
        if len(text) < 20:
            continue
        candidates = {}; hits = Counter()
        # 本地参考（人工/历史参考）也作为来源
        for p in ref_dir.glob(f"page_{page:02d}*.txt"):
            try:
                candidates[f"local:{p.name}"] = p.read_text(encoding="utf-8")
                hits[f"local:{p.name}"] = 99
            except Exception:
                pass
        for ph in _phrases(text):
            try:
                titles = _search(ph)
            except Exception:
                continue
            for t in titles:
                hits[t] += 1
                if t in candidates:
                    continue
                try:
                    candidates[t] = _fetch(t)
                except Exception:
                    pass
            # 本地古籍语料（Kanripo / 殆知阁等）
            for src in reference_sources.source_config(cfg):
                for hit in reference_sources.search_corpus(
                        src.get("path") or "", ph, source_name=src.get("name")):
                    key = f"corpus:{src.get('name')}:{hit['file']}"
                    hits[key] += 1
                    candidates.setdefault(key, hit["snippet"])
        scored = sorted(((t, _coverage(text, r), r, hits.get(t, 0))
                         for t, r in candidates.items()),
                        key=lambda x: x[1], reverse=True)
        if not scored:
            out[page] = {"found": False}
            continue
        title, cov, ref, hit_n = scored[0]
        if title.startswith("local:"):
            source = "local"
        elif title.startswith("corpus:"):
            source = title.split(":")[1]
        else:
            source = "wikisource"
        trusted = source in ("local", "kanripo", "daizhige")
        min_cov = float(cfg.get("finder_min_coverage", 0.5))
        weak = (not trusted and hit_n < 2 and cov < 0.75)
        target = ref_dir / f"page_{page:02d}.txt"
        top = [{"title": t, "coverage": round(c, 3), "hits": h}
               for t, c, _, h in scored[:3]]
        if cov < min_cov or weak:
            out[page] = {"found": False,
                         "reason": "coverage_too_low" if cov < min_cov else "weak_match",
                         "source": source, "top": top}
        elif target.exists():
            out[page] = {"found": True, "title": title, "source": source,
                         "coverage": round(cov, 3), "saved": False,
                         "note": "人工参考已存在", "top": top}
        else:
            target.write_text(ref, encoding="utf-8")
            out[page] = {"found": True, "title": title, "source": source,
                         "coverage": round(cov, 3), "saved": True, "top": top}
    report = ref_dir / "finder_report.json"
    report.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out
