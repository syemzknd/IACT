"""Language-constrained adjudication of disputed OCR characters.

No cloud vision model is involved: candidate characters come from several
local OCR passes plus the confusable-character set, and a text model (or a
local character LM) only judges which candidate fits the classical-Chinese
context. This cannot inspect the glyph, so it is deliberately conservative.
"""

from __future__ import annotations

import hashlib
import json
from typing import Dict, List, Optional

from .consensus import ColumnConsensus, apply_choice
from .engine import TextLLMClient
from .evaluate import levenshtein
from .sources import SourceSuggestion
from .verify import build_candidates

SYSTEM = """你是精於校勘的中國古籍文獻學家。你只根據古文文義與用詞判斷，不增刪原文，不翻譯，只輸出 JSON。"""

PROMPT = """下面是一頁古籍的某一列文字（由多個本地 OCR 結果合成，可能仍有誤字）。
多個識別結果在某些位置不一致。請根據上下文、古文用詞與專名，為每個爭議位置從候選中選一個最可能的。
注意：現有字只是某個識別結果，可能是誤字，不要因為它是現有結果就偏向它。
不要因為文義不通就自行補字；候選都不合理時選 0。

{glossary}列文字：「{text}」

爭議位置：
{items}

只輸出 JSON：{{"choices": [{{"id": 1, "pick": "字或0", "confidence": 0.0}}]}}"""


def _load_json(raw: str) -> Optional[dict]:
    raw = (raw or "").strip().replace("```json", "").replace("```", "").strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        start, end = raw.find("{"), raw.rfind("}")
        if start >= 0 and end > start:
            try:
                return json.loads(raw[start:end + 1])
            except json.JSONDecodeError:
                return None
    return None


def _glossary_block(glossary: Dict) -> str:
    if not glossary or not glossary.get("terms"):
        return ""
    lines = ["專名與典故："]
    for term, meaning in glossary["terms"].items():
        lines.append(f"- {term}：{meaning}")
    return "\n".join(lines) + "\n\n"


def _context(text: str, index: int, width: int = 6) -> str:
    return text[max(0, index - width): index + width + 1]


def _glossary_candidates(text: str, index: int, glossary: Dict,
                         confusions) -> List[str]:
    """Characters from glossary terms whose window is a *shape* confusion.

    Requiring every mismatching character to be a known confusion of the
    term's character keeps unrelated windows from polluting candidates.
    """
    out: List[str] = []
    for term in (glossary or {}).get("terms", {}):
        length = len(term)
        if length < 2:
            continue
        lo = max(0, index - length + 1)
        hi = min(index, len(text) - length)
        for start in range(lo, hi + 1):
            window = text[start:start + length]
            if levenshtein(window, term) > 2:
                continue
            if any(a != b and b not in confusions.candidates(a)
                   for a, b in zip(window, term)):
                continue
            ch = term[index - start]
            if ch not in out:
                out.append(ch)
    return out


def _ask(client: TextLLMClient, text: str, items: List[dict],
         glossary: Dict, reverse: bool = False) -> Dict[int, tuple]:
    lines = []
    for item in items:
        cands = list(reversed(item["candidates"])) if reverse else item["candidates"]
        listing = "/".join(cands)
        lines.append(f'{item["id"]}. 第 {item["index"] + 1} 字，現有「{item["current"]}」，'
                     f'候選：{listing}。上下文：「{item["context"]}」')
    prompt = PROMPT.format(glossary=_glossary_block(glossary),
                           text=text, items="\n".join(lines))
    data = _load_json(client.chat(SYSTEM, prompt)) or {}
    out: Dict[int, tuple] = {}
    for choice in data.get("choices", []) or []:
        if not isinstance(choice, dict):
            continue
        try:
            cid = int(choice.get("id"))
        except (TypeError, ValueError):
            continue
        pick = str(choice.get("pick", "") or "").strip()[:1]
        if pick == "0":
            pick = ""
        try:
            conf = float(choice.get("confidence", 0.5))
        except (TypeError, ValueError):
            conf = 0.5
        if conf > 1:
            conf /= 100.0
        out[cid] = (pick, max(0.0, min(1.0, conf)))
    return out


def adjudicate_consensus(client: TextLLMClient,
                         consensuses: List[ColumnConsensus],
                         confusions, glossary: Dict,
                         suggestions: Optional[List[SourceSuggestion]] = None,
                         max_per_page: int = 40,
                         confirm_passes: int = 2) -> List[dict]:
    """Choose among candidate characters using only the text context."""
    by_pos = {(s.line, s.offset): s for s in (suggestions or [])}
    results: List[dict] = []
    budget = max(0, max_per_page)
    for j, cons in enumerate(consensuses):
        items = []
        for d in cons.disputes:
            if budget <= 0:
                break
            if not d.chosen or d.resolution == "source":
                continue
            voted = [ch for ch, _ in sorted(d.candidates.items(),
                                            key=lambda kv: -kv[1]) if ch]
            extra = []
            for ch in voted + [d.chosen]:
                extra.extend(confusions.candidates(ch))
            extra.extend(_glossary_candidates(cons.text, d.index, glossary,
                                              confusions))
            s = by_pos.get((j, d.index))
            if s and s.ref:
                extra.append(s.ref)
            cands = build_candidates(d.chosen, voted, extra, 4)
            alts = sorted((c for c in cands if c != d.chosen),
                          key=lambda c: hashlib.md5(
                              f"{j}:{d.index}:{c}".encode()).hexdigest())
            cands = alts + [d.chosen]
            if len(cands) < 2:
                continue
            items.append({"id": len(items) + 1, "index": d.index,
                          "current": d.chosen, "candidates": cands,
                          "context": _context(cons.text, d.index),
                          "dispute": d})
            budget -= 1
        if not items:
            continue

        first = _ask(client, cons.text, items, glossary)
        second = (_ask(client, cons.text, items, glossary, reverse=True)
                  if confirm_passes > 1 else first)

        for item in items:
            cid = item["id"]
            pick1, conf1 = first.get(cid, ("", 0.0))
            pick2, conf2 = second.get(cid, ("", 0.0))
            pick = pick1 if pick1 and pick1 == pick2 else ""
            conf = min(conf1, conf2) if pick else 0.0
            d = item["dispute"]
            threshold = 0.65 if d.resolution == "proactive" else 0.5
            applied = False
            if pick and pick in item["candidates"] and pick != d.chosen and conf >= threshold:
                cons.text = apply_choice(cons, d, pick,
                                         evidence=f"LLM pick={pick} conf={conf:.2f}")
                d.resolution = "llm"
                applied = True
            results.append({
                "line": j, "index": d.index, "current": item["current"],
                "chosen": pick if applied else d.chosen,
                "picks": [pick1, pick2], "confidence": round(conf, 3),
                "candidates": item["candidates"], "applied": applied,
            })
    results.sort(key=lambda r: (r["line"], r["index"]))
    return results


def adjudicate_positions(client: TextLLMClient, lines: List[str],
                         positions: List[dict], confusions, glossary: Dict,
                         confirm_passes: int = 1,
                         threshold: float = 0.5) -> List[dict]:
    """Adjudicate explicit positions, e.g. translation-flagged suspects."""
    results: List[dict] = []
    by_line: Dict[int, List[dict]] = {}
    for p in positions:
        by_line.setdefault(p["line"], []).append(p)

    for line, group in by_line.items():
        if not (0 <= line < len(lines)):
            continue
        items = []
        for p in group:
            idx = p["index"]
            if not (0 <= idx < len(lines[line])):
                continue
            current = lines[line][idx]
            extra = list(p.get("extra", []))
            extra.extend(_glossary_candidates(lines[line], idx, glossary,
                                              confusions))
            cands = build_candidates(current, p.get("voted", []), extra, 4)
            alts = sorted((c for c in cands if c != current),
                          key=lambda c: hashlib.md5(
                              f"{line}:{idx}:{c}".encode()).hexdigest())
            cands = alts + [current]
            if len(cands) < 2:
                continue
            items.append({"id": len(items) + 1, "index": idx,
                          "current": current, "candidates": cands,
                          "context": _context(lines[line], idx)})
        if not items:
            continue
        first = _ask(client, lines[line], items, glossary)
        second = (_ask(client, lines[line], items, glossary, reverse=True)
                  if confirm_passes > 1 else first)
        for item in items:
            pick1, conf1 = first.get(item["id"], ("", 0.0))
            pick2, conf2 = second.get(item["id"], ("", 0.0))
            pick = pick1 if pick1 and pick1 == pick2 else ""
            conf = min(conf1, conf2) if pick else 0.0
            applied = bool(pick and pick in item["candidates"]
                           and pick != item["current"] and conf >= threshold)
            if applied:
                idx = item["index"]
                lines[line] = (lines[line][:idx] + pick
                               + lines[line][idx + 1:])
            results.append({"line": line, "index": item["index"],
                            "current": item["current"],
                            "chosen": pick if applied else item["current"],
                            "picks": [pick1, pick2],
                            "confidence": round(conf, 3),
                            "candidates": item["candidates"],
                            "applied": applied})
    results.sort(key=lambda r: (r["line"], r["index"]))
    return results
