# -*- coding: utf-8 -*-
"""reference_sources.py —— 多来源古籍参考检索。

已支持：
  - wikisource：在线搜索/抓取（现有）
  - corpus：本地古籍语料目录（Kanripo / 殆知阁等），用 ripgrep 检索
许可证随来源返回，便于审计：
  - Kanripo: CC BY-SA 4.0
  - 殆知阁: 古籍原文公有领域（整理文本版权需自行核对）
"""
from __future__ import annotations

import itertools
import json
import shutil
import subprocess
from pathlib import Path

from . import variants

VARIANTS = json.loads((Path(__file__).parent / "data" / "variants.json")
                      .read_text(encoding="utf-8"))


def _rg_available() -> bool:
    return shutil.which("rg") is not None


def _alts(ch: str) -> list[str]:
    out = {ch}
    for v in variants.z_variants(ch):
        out.add(v)
    for v in variants.traditional_variants(ch):
        out.add(v)
    for a, b in VARIANTS.get("glyph_variants") or []:
        if ch == a:
            out.add(b)
        if ch == b:
            out.add(a)
    return list(out)


def _queries(phrase: str, max_q: int = 24) -> list[str]:
    """长句断行/异体会搜不到：退化为短子串 + 异体组合。"""
    out = []
    if phrase not in out:
        out.append(phrase)
    n = len(phrase)
    for L in (10, 8, 6, 5, 4):
        if n < L:
            continue
        for start in (0, max(0, n // 2 - L // 2), n - L):
            q = phrase[start:start + L]
            if q not in out:
                out.append(q)
    # 对 4-6 字子串做异体展开（控制组合数）
    base = list(out)
    for q in base:
        if len(q) > 6:
            continue
        choices = [_alts(c) for c in q]
        count = 1
        for c in choices:
            count *= len(c)
        if count > 32:
            continue
        for combo in itertools.islice(itertools.product(*choices), 32):
            s = "".join(combo)
            if s not in out:
                out.append(s)
            if len(out) >= max_q:
                return out
    return out[:max_q]


def _search_many(root: Path, queries: list[str], limit: int) -> list[str]:
    if _rg_available():
        cmd = ["rg", "-l", "-F", "--max-count", "1"]
        for q in queries:
            cmd.extend(["-e", q])
        cmd.append(str(root))
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                               errors="ignore", timeout=180)
            return [x for x in r.stdout.splitlines() if x.strip()][:limit]
        except Exception:
            return []
    out = []
    for f in root.rglob("*"):
        if f.suffix.lower() not in (".txt", ".md"):
            continue
        try:
            t = f.read_text(encoding="utf-8", errors="ignore")
            if any(q in t for q in queries):
                out.append(str(f))
                if len(out) >= limit:
                    break
        except Exception:
            pass
    return out


def search_corpus(root: str, phrase: str, limit: int = 5,
                  source_name: str | None = None) -> list[dict]:
    """在本地语料目录里搜短语，返回文件+上下文片段。优先走 FTS 索引。"""
    p = Path(root)
    if not phrase:
        return []
    queries = _queries(phrase)
    if source_name:
        try:
            from . import corpus_index
            hit = corpus_index.search(queries, [source_name], limit)
            if hit:
                return hit
        except Exception:
            pass
    if not p.exists():
        return []
    hits = []
    files = _search_many(p, queries, limit)
    for f in files:
        try:
            t = Path(f).read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        pos = -1; used = None
        for q in _queries(phrase):
            j = t.find(q)
            if j >= 0:
                pos, used = j, q
                break
        if pos < 0:
            continue
        hits.append({"file": f, "query": used,
                     "snippet": t[max(0, pos - 1500):pos + 2500]})
    return hits


def source_config(cfg: dict) -> list[dict]:
    return cfg.get("corpus_sources") or []
