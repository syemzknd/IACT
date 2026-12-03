# -*- coding: utf-8 -*-
"""reference.py —— 参考原文插件（可选，自动对齐）。

设计：参考原文不是前提，而是“命中才用”的第三票。
  · 库目录：msq_auto/references/*.txt
  · 按 CJK 序列做全局对齐（difflib），返回每个 word 对应的参考字
  · 覆盖率不足 → 视为没命中，judge 退回通用证据
"""
from __future__ import annotations

import difflib
import re
from pathlib import Path

REF_DIR = Path(__file__).resolve().parent / "references"
_CJK = re.compile(r"[^㐀-鿿豈-﫿]")


def normalize(text: str) -> str:
    return _CJK.sub("", text or "")


def load_refs(ref_dir: Path | None = None) -> dict[str, str]:
    d = ref_dir or REF_DIR
    out = {}
    if d.is_dir():
        for p in d.glob("*.txt"):
            try:
                out[p.stem] = normalize(p.read_text(encoding="utf-8"))
            except Exception:
                pass
    return out


def page_text(result: dict) -> tuple[str, list[tuple[int, int]]]:
    chars, pos = [], []
    for li, ln in enumerate((result.get("page") or {}).get("lines") or []):
        for wi, w in enumerate(ln.get("words") or []):
            t = (w.get("text") or "").strip()
            if t:
                chars.append(t[0])
                pos.append((li, wi))
    return "".join(chars), pos


def align_to_ref(result: dict, ref_text: str, min_coverage: float = 0.35):
    """返回 (mapping {(li,wi): ref_char}, coverage)。coverage = 命中/页字数。"""
    text, pos = page_text(result)
    if not text or not ref_text:
        return {}, 0.0
    sm = difflib.SequenceMatcher(None, text, ref_text, autojunk=False)
    mapping = {}
    for tag, a0, a1, b0, b1 in sm.get_opcodes():
        # equal 直接映射；等长 replace 也映射（用于发现“平台≠参考”的候选）
        if tag == "equal" or (tag == "replace" and (a1 - a0) == (b1 - b0)):
            for k in range(a1 - a0):
                mapping[pos[a0 + k]] = ref_text[b0 + k]
    coverage = len(mapping) / max(1, len(text))
    if coverage < min_coverage:
        return {}, coverage
    return mapping, coverage


def best_reference(result: dict, refs: dict[str, str], min_coverage: float = 0.35):
    """在多本参考里选覆盖最高的一本。返回 (name, mapping, coverage) 或 (None, {}, cov)。"""
    best = (None, {}, 0.0)
    for name, ref in refs.items():
        mapping, cov = align_to_ref(result, ref, min_coverage)
        if cov > best[2]:
            best = (name, mapping, cov)
    return best
