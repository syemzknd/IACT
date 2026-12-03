# -*- coding: utf-8 -*-
"""char_lookup.py —— 自动查字（汉典）。

提取：异体字、基本释义。用于异体判断/存疑复核证据。
字统网/国学大师为 JS/反爬，暂不接；汉典公开页面可抓。
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import requests
from bs4 import BeautifulSoup

CACHE = Path("work/char_cache")
CACHE.mkdir(parents=True, exist_ok=True)
UA = {"User-Agent": "Mozilla/5.0 guji-ocr-review"}
CJK = re.compile(r"[㐀-鿿豈-﫿]")


def _fetch(char: str) -> str | None:
    p = CACHE / f"{ord(char):X}.html"
    if p.exists():
        return p.read_text(encoding="utf-8")
    try:
        r = requests.get(f"https://www.zdic.net/hans/{char}", headers=UA, timeout=30)
        if r.status_code != 200:
            return None
        p.write_text(r.text, encoding="utf-8")
        return r.text
    except Exception:
        return None


def lookup(char: str) -> dict:
    html = _fetch(char)
    if not html:
        return {"char": char, "error": "fetch_failed"}
    s = BeautifulSoup(html, "html.parser")
    variants = []
    h = s.find(lambda tag: tag.name == "h3" and "异体字" in tag.get_text())
    if h:
        box = h.find_next_sibling("div")
        if box:
            for a in box.select("a[title]"):
                t = (a.get("title") or "").strip()
                if len(t) == 1 and CJK.match(t) and t not in variants:
                    variants.append(t)
    definition = ""
    body = s.select_one(".dict-section__body")
    if body:
        text = body.get_text("\n", strip=True)
        i = text.find("基本解释")
        if i >= 0:
            definition = text[i:i + 600]
    return {"char": char, "variants": variants, "definition": definition}


def lookup_many(chars: str) -> dict:
    out = {}
    for c in chars:
        if CJK.match(c):
            out[c] = lookup(c)
    return out


if __name__ == "__main__":
    import sys
    print(json.dumps(lookup_many(sys.argv[1]), ensure_ascii=False, indent=1))
