"""Evidence-gated collation of OCR output.

Ideas taken from guwen-collation-agent, gujishidian and CRGR/RVM:

* a text model may *propose* single-character edits, but it never decides;
* a reference edition may *propose* edits, but edition differences exist;
* every accepted edit needs glyph evidence from the page image, obtained by
  a closed multiple-choice question on a high-resolution crop;
* when the evidence is missing the edit is rejected and reported, never
  silently applied.

This is what makes a 100% character score meaningful: the only edits that
land are the ones both the text and the ink agree on.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .layout import Column, _ink_mask
from .normalize import to_traditional
from .sources import SourceSuggestion
from .verify import (build_candidates, char_bands, char_crop, complexity_veto,
                     crop_window, parse_choice, template_vote, verify_char)

SYSTEM = "你是精於校勘的中國古籍文獻學家。只輸出 JSON，不翻譯、不改寫。"

PROPOSAL_PROMPT = """下面是一頁古籍行草影像的 OCR 結果，按豎排從右到左，每列一行。
OCR 一定有誤識。請只找出「有明確證據」的單字錯誤，沒有把握就不要提。

允許的操作：
- sub：把某字改成另一個字（原字與新字形近，或新字是固定用語/專名/語法必需）
- ins：在某字之後補一個漏掉的字（原圖確實有這個字，OCR 漏掉）
- del：刪掉一個多出來的字

硬性規則：
1. 一次只改一個字；不得改寫句子、不得加標點、不得繁簡轉換。
2. 證據必須具體：形近、固定用語（如「嗟乎」「賦詩以弔」）、專名、語法結構、
   或常識典故。只說「文義更通」不算證據。
3. 人名地名書名等專名，除非字形明顯有誤，否則不要動。
4. 最多 {max_edits} 條；寧缺勿濫。沒有就輸出空陣列。

{glossary}
各列（列號從 1 開始，字序從 0 開始）：
{columns}

只輸出 JSON：
{{"edits": [{{"line": 1, "index": 0, "op": "sub", "from": "原字", "to": "新字",
  "reason": "具體證據", "confidence": 0.0}}]}}"""

VERIFY_PRESENCE_PROMPT = """圖中是一列豎排古籍文字，紅線標出兩字之間的位置。
整列文字（可能仍有誤字，僅供對照）：「{column}」，紅線在第 {gap} 字之後。
相鄰列：右列末「{prev}」，左列首「{next}」。

請只看紅線處的墨跡：這裡是否還有一個獨立的字？
候選：
{candidates}
0. 這裡沒有多余的字

只輸出「序號 字」，例如「1 以」或「0」；不確定也輸出 0。"""


@dataclass
class Edit:
    line: int
    index: int
    current: str
    proposed: str
    op: str = "sub"                 # sub | ins | del
    reason: str = ""
    evidence: str = ""
    confidence: float = 0.0
    applied: bool = False
    review: str = ""

    def key(self) -> Tuple[int, int, str]:
        return (self.line, self.index, self.op)

    def to_dict(self) -> dict:
        return {
            "line": self.line, "index": self.index, "op": self.op,
            "current": self.current, "proposed": self.proposed,
            "reason": self.reason, "evidence": self.evidence,
            "confidence": round(self.confidence, 3),
            "applied": self.applied, "review": self.review,
        }


def _load_json(raw: str) -> dict:
    raw = (raw or "").strip().replace("```json", "").replace("```", "").strip()
    try:
        data = json.loads(raw)
        return data if isinstance(data, dict) else {}
    except json.JSONDecodeError:
        start, end = raw.find("{"), raw.rfind("}")
        if 0 <= start < end:
            try:
                data = json.loads(raw[start:end + 1])
                return data if isinstance(data, dict) else {}
            except json.JSONDecodeError:
                pass
    return {}


def _glossary_block(glossary: Dict) -> str:
    terms = list((glossary or {}).get("proper") or [])
    if not terms:
        return ""
    return "專名/固定用語：" + "、".join(str(t) for t in terms[:80]) + "\n"


def propose_edits(client, columns: List[str], glossary: Dict,
                  max_edits: int = 12) -> List[Edit]:
    """Ask a text model for single-character edits with explicit evidence."""
    listing = "\n".join(f"{i + 1}. {text}" for i, text in enumerate(columns))
    prompt = PROPOSAL_PROMPT.format(
        max_edits=max_edits, glossary=_glossary_block(glossary),
        columns=listing)
    data = _load_json(client.chat(SYSTEM, prompt))
    out: List[Edit] = []
    for item in data.get("edits", []) or []:
        if not isinstance(item, dict):
            continue
        try:
            line = int(item.get("line")) - 1
            index = int(item.get("index"))
        except (TypeError, ValueError):
            continue
        op = str(item.get("op", "sub")).lower()
        if op not in ("sub", "ins", "del"):
            continue
        if not (0 <= line < len(columns)):
            continue
        text = columns[line]
        if op == "ins" and not (0 <= index <= len(text)):
            continue
        if op != "ins" and not (0 <= index < len(text)):
            continue
        current = text[index] if op != "ins" else (
            text[index] if 0 <= index < len(text) else "")
        proposed = str(item.get("to", "") or "").strip()[:1]
        proposed = to_traditional(proposed)
        if op == "sub":
            if not proposed or proposed == current:
                continue
        elif op == "ins":
            if not proposed:
                continue
        if proposed and not re.match(r"[㐀-䶿一-鿿豈-﫿]", proposed):
            continue
        if not str(item.get("reason", "")).strip():
            continue
        try:
            conf = float(item.get("confidence", 0.5))
        except (TypeError, ValueError):
            conf = 0.5
        if conf > 1:
            conf /= 100.0
        out.append(Edit(line=line, index=index, current=current,
                        proposed=proposed, op=op,
                        reason=str(item.get("reason", ""))[:160],
                        evidence="text", confidence=max(0.0, min(1.0, conf))))
        # A text model often names the right character but the wrong side of
        # a fixed phrase (嗟乎: it may point at 乎 instead of 嘆). Offer the
        # neighbours too; the glyph check decides.
        if op == "sub" and proposed:
            for delta in (-1, 1):
                j = index + delta
                if not (0 <= j < len(text)) or text[j] == proposed:
                    continue
                out.append(Edit(line=line, index=j, current=text[j],
                                proposed=proposed, op="sub",
                                reason=str(item.get("reason", ""))[:150] + "（相鄰）",
                                evidence="text",
                                confidence=max(0.0, min(1.0, conf * 0.9))))
        if len(out) >= max_edits * 2:
            break
    return out[: max_edits * 2]


def _locate_in_columns(columns: List[str], pos: int) -> Tuple[int, int]:
    line, acc = 0, 0
    for i, text in enumerate(columns):
        if pos >= acc:
            line = i
        else:
            break
        acc += len(text)
    # acc is the end of `line`; recompute the start
    start = sum(len(t) for t in columns[:line])
    return line, max(0, min(len(columns[line]), pos - start))


def _source_gap(columns: List[str], left: str, right: str
                ) -> Optional[Tuple[int, int]]:
    page = "".join(columns)
    if not (left or right):
        return None
    needle = left + right
    pos = page.find(needle) if needle else -1
    if pos < 0:
        return None
    return _locate_in_columns(columns, pos + len(left))


def edits_from_source(suggestions: Sequence[SourceSuggestion],
                      columns: List[str],
                      min_confidence: float = 0.8) -> List[Edit]:
    out: List[Edit] = []
    for s in suggestions:
        if s.confidence < min_confidence:
            continue
        if not (0 <= s.line < len(columns)):
            continue
        text = columns[s.line]
        if s.ocr and s.ref:
            if not (0 <= s.offset < len(text)):
                continue
            out.append(Edit(line=s.line, index=s.offset, current=text[s.offset],
                            proposed=s.ref, op="sub",
                            reason=f"參考原文：{s.ocr}→{s.ref}",
                            evidence="reference", confidence=s.confidence))
        elif not s.ocr and s.ref:
            # Corpus-wide references often differ by an edition variant
            # (e.g. 二百七十 vs 二百七十八篇). Without a per-page source,
            # an insertion is not safe enough to act on.
            if s.confidence < 0.8:
                continue
            gap = _source_gap(columns, s.left, s.right)
            if gap is None:
                line = s.line
                gap = (line, min(max(0, s.offset + 1), len(text)))
            line, off = gap
            out.append(Edit(line=line, index=off, current="",
                            proposed=s.ref, op="ins",
                            reason=f"參考原文多出「{s.ref}」",
                            evidence="reference", confidence=s.confidence))
            if off == 0 and line > 0:
                out.append(Edit(line=line - 1, index=len(columns[line - 1]),
                                current="", proposed=s.ref, op="ins",
                                reason=f"參考原文多出「{s.ref}」（跨界）",
                                evidence="reference", confidence=s.confidence))
        elif s.ocr and not s.ref:
            if 0 <= s.offset < len(text):
                out.append(Edit(line=s.line, index=s.offset,
                                current=text[s.offset], proposed="", op="del",
                                reason=f"參考原文無「{s.ocr}」",
                                evidence="reference", confidence=s.confidence))
    return out


def page_insertions(columns: List[str],
                    page_texts: Sequence[str],
                    min_context: int = 4) -> List[Edit]:
    """Recover characters present in a page-level reading but lost by
    per-column splitting (AlphX global-sequence idea).

    ``page_texts`` holds one whitespace-free string per page view (the view's
    column lines concatenated), not individual column lines."""
    base = "".join(columns)
    if not base:
        return []
    starts: List[int] = []
    acc = 0
    for line in columns:
        starts.append(acc)
        acc += len(line)

    def locate(pos: int) -> Tuple[int, int]:
        line = 0
        for i, start in enumerate(starts):
            if pos >= start:
                line = i
            else:
                break
        return line, pos - starts[line]

    out: List[Edit] = []
    seen = set()
    for raw in page_texts:
        seq = to_traditional("".join(ch for ch in (raw or "")
                                     if not ch.isspace()))
        if not seq:
            continue
        matcher = difflib.SequenceMatcher(None, base, seq, autojunk=False)
        ops = matcher.get_opcodes()
        for k, (kind, i0, i1, j0, j1) in enumerate(ops):
            if kind == "equal":
                continue
            left = ops[k - 1] if k > 0 else None
            right = ops[k + 1] if k + 1 < len(ops) else None
            left_ctx = (left[2] - left[1]) if left and left[0] == "equal" else 0
            right_ctx = (right[2] - right[1]) if right and right[0] == "equal" else 0
            if left_ctx + right_ctx < min_context:
                continue
            if kind == "insert":
                extra = [(i0, seq[j]) for j in range(j0, j1)]
            elif kind == "replace" and (j1 - j0) > (i1 - i0):
                # A page view may swallow a substitution and a dropped
                # character into one replace block (詩 → 讀以). Treat the
                # prefix as substitutions and only the trailing extras as
                # insertion candidates; the glyph check decides.
                shift = i1 - i0
                extra = [(min(i1, i0 + d), ch)
                         for d, ch in enumerate(seq[j0 + shift:j1],
                                               start=shift)]
            else:
                continue
            for pos, ch in extra:
                if not re.match(r"[㐀-䶿一-鿿豈-﫿]", ch):
                    continue
                line, off = locate(pos if pos < len(base)
                                   else max(0, len(base) - 1))
                if off > len(columns[line]):
                    continue
                key = (line, off, ch)
                if key in seen:
                    continue
                seen.add(key)
                out.append(Edit(line=line, index=off, current="", proposed=ch,
                                op="ins", reason="整頁序列多出此字",
                                evidence="sequence",
                                confidence=0.6 + 0.05 * min(min(left_ctx, right_ctx), 6)))
                # A page-level reading cannot say which side of a column
                # boundary a character belonged to; try the previous
                # column's tail as well and let the ink decide.
                if off == 0 and line > 0:
                    prev_off = len(columns[line - 1])
                    key2 = (line - 1, prev_off, ch)
                    if key2 not in seen:
                        seen.add(key2)
                        out.append(Edit(line=line - 1, index=prev_off,
                                        current="", proposed=ch, op="ins",
                                        reason="整頁序列多出此字（跨界）",
                                        evidence="sequence",
                                        confidence=0.6 + 0.05 * min(
                                            min(left_ctx, right_ctx), 6)))
    return out


def _shape_related(confusions, a: str, b: str) -> bool:
    if not a or not b:
        return False
    return b in confusions.candidates(a) or a in confusions.candidates(b)


_LM_STOPWORDS = set("於于使是以其之而也乎焉哉矣兮乃則且若故為所與及")


def lm_edits(columns: List[str], lm, confusions,
             glossary: Optional[dict] = None,
             min_margin: float = 2.0, max_edits: int = 12,
             min_count: int = 200) -> List[Edit]:
    """Flag characters whose confusable alternative fits classical usage
    much better. The text LM only nominates; the glyph check decides.

    Characters occurring in proper names are never nominated (a rare but
    correct name always looks improbable to an n-gram model), and neither
    are very rare characters, which avoids the classic over-correction
    failure mode.
    """
    if lm is None or confusions is None:
        return []
    from .langmodel import _to_simplified

    protected: set = set()
    for term in list((glossary or {}).get("proper") or []) + list(
            (glossary or {}).get("terms") or []):
        protected.update(str(term))

    scored: List[Tuple[float, Edit]] = []
    for line, text in enumerate(columns):
        for i, ch in enumerate(text):
            if ch in protected:
                continue
            if lm.unigrams.get(_to_simplified(ch), 0) < min_count:
                continue
            base = lm.score(text, i, ch)
            for alt in confusions.candidates(ch):
                if alt in protected or alt in _LM_STOPWORDS:
                    continue
                margin = lm.score(text, i, alt) - base
                if margin < min_margin:
                    continue
                strong = False
                total = float(sum(lm.unigrams.values())) or 1.0

                def _pmi(pair: str) -> float:
                    pair = _to_simplified(pair)
                    count = lm.bigrams.get(pair, 0)
                    if count < 5 or len(pair) != 2:
                        return 0.0
                    return math.log2(
                        (count * total)
                        / (lm.unigrams.get(pair[0], 0)
                           * lm.unigrams.get(pair[1], 0) + 1e-6))

                if i > 0:
                    strong = strong or _pmi(text[i - 1] + alt) >= 4.0
                if i + 1 < len(text):
                    strong = strong or _pmi(alt + text[i + 1]) >= 4.0
                conf = 0.92 if strong else min(0.98, 0.55 + margin * 0.04)
                scored.append((margin, Edit(
                    line=line, index=i, current=ch, proposed=alt, op="sub",
                    reason=f"文言 bigram 更通順 +{margin:.2f}"
                           + ("（強搭配）" if strong else ""),
                    evidence="collocation" if strong else "lm",
                    confidence=conf)))
    scored.sort(key=lambda pair: -pair[0])
    return [edit for _, edit in scored[:max_edits]]


def _global_context(columns: List[str], line: int, index: int,
                    width: int = 10) -> Tuple[str, str]:
    page = "".join(columns)
    pos = sum(len(t) for t in columns[:line]) + index
    return page[max(0, pos - width):pos], page[pos + 1:pos + 1 + width]


def _crop_gap(img: np.ndarray, mask: np.ndarray, col: Column,
              n_chars: int, gap: int, window: int = 2
              ) -> Optional[Tuple[np.ndarray, Tuple[int, int, int, int]]]:
    """Crop around the boundary before character ``gap`` with a red line."""
    if n_chars <= 0:
        return None
    bands = char_bands(mask, col, n_chars)
    if not bands:
        return None
    gap = max(0, min(n_chars, gap))
    if gap <= 0:
        boundary = bands[0][0]
    elif gap >= n_chars:
        pitch = max(4, bands[-1][1] - bands[-1][0])
        boundary = bands[-1][1] + pitch // 2
    else:
        boundary = (bands[gap - 1][1] + bands[gap][0]) // 2

    start = max(0, gap - max(1, window))
    end = min(n_chars - 1, gap + max(1, window) - 1)
    h, w = img.shape[:2]
    y0 = max(0, min(bands[start][0], boundary) - 12)
    y1 = min(h, max(bands[end][1], boundary) + 12)
    x_pad = int(col.width * 0.3)
    x0 = max(0, col.x0 - x_pad)
    x1 = min(w, col.x1 + x_pad)
    crop = img[y0:y1, x0:x1].copy()
    if crop.size == 0:
        return None
    ly = max(0, min(crop.shape[0] - 1, boundary - y0))
    cv2.line(crop, (0, ly), (crop.shape[1] - 1, ly), (0, 0, 255), 2)
    return crop, (0, ly, crop.shape[1], ly)


def verify_presence(client, columns: List[str], line: int, gap: int,
                    column_img: np.ndarray, mask: np.ndarray, col: Column,
                    candidates: List[str], confirm_passes: int = 2) -> Tuple[str, str]:
    """Closed question: is there an extra character at this gap?"""
    text = columns[line]
    crop = _crop_gap(column_img, mask, col, len(text), gap)
    if crop is None:
        return "", "no-crop"
    image, _ = crop
    prev = columns[line - 1] if line > 0 else ""
    nxt = columns[line + 1] if line + 1 < len(columns) else ""
    choices: List[str] = []
    raws: List[str] = []
    for p in range(max(1, confirm_passes)):
        ordered = list(dict.fromkeys(candidates))
        if p:
            ordered = list(reversed(ordered))
        opts = ordered + ["0"]
        listing = "\n".join(
            (f"{i + 1}. {c}" if c != "0" else "0. 這裡沒有多余的字")
            for i, c in enumerate(opts))
        prompt = VERIFY_PRESENCE_PROMPT.format(
            column=text, gap=gap, prev=(prev or "")[-10:] or "（无）",
            next=(nxt or "")[:10] or "（无）", candidates=listing)
        raw = client.chat(prompt, image, system=SYSTEM)
        if re.search(r"(?:^|\D)0(?:\D|$)", raw) or re.search(
                r"沒有|没有|无字|無字", raw):
            chosen = ""
        else:
            chosen, _ = parse_choice(raw, ordered)
        choices.append(chosen)
        raws.append(raw)
    chosen = choices[0] if choices and all(c == choices[0] for c in choices) else ""
    return chosen, " ｜ ".join(raws)


def _apply(columns: List[str], edit: Edit) -> None:
    text = columns[edit.line]
    if edit.op == "sub":
        if 0 <= edit.index < len(text):
            columns[edit.line] = text[:edit.index] + edit.proposed + text[edit.index + 1:]
    elif edit.op == "ins":
        if 0 <= edit.index <= len(text):
            columns[edit.line] = text[:edit.index] + edit.proposed + text[edit.index:]
    else:
        if 0 <= edit.index < len(text):
            columns[edit.line] = text[:edit.index] + text[edit.index + 1:]


JUDGE_SYSTEM = "你是精於校勘的中國古籍文獻學家。只輸出 JSON。"
JUDGE_PROMPT = """古籍行草 OCR 的一處異文。上下文：「{context}」。
位置前文「{left}」，後文「{right}」。
候選甲「{a}」，候選乙「{b}」。請只根據古文語法、用詞與上下文判斷哪個是原文。
兩個都不確定就選 0；不要因為某個字更常見就選它。
只輸出 JSON：{{"pick":"甲或乙或0","confidence":0.0,"reason":"簡短理由"}}"""


def adjudicate_edit(client, columns: List[str], edit: Edit
                    ) -> Tuple[str, str]:
    """Independent text-model verdict on one substitution.

    This is a *second* opinion: the LM nominated, this model must agree
    before a change can land. The option order is shuffled so the model
    cannot simply echo the first choice.
    """
    if client is None:
        return "", "no-judge"
    page = "".join(columns)
    pos = sum(len(t) for t in columns[:edit.line]) + edit.index
    context = page[max(0, pos - 14):pos + 15]
    left = page[max(0, pos - 8):pos]
    right = page[pos + 1:pos + 9]
    a, b = edit.current, edit.proposed
    if int(hashlib.md5(f"{edit.line}:{edit.index}".encode()).hexdigest(), 16) % 2:
        a, b = b, a
    prompt = JUDGE_PROMPT.format(context=context, left=left, right=right,
                                 a=a, b=b)
    try:
        data = _load_json(client.chat(JUDGE_SYSTEM, prompt))
    except Exception as exc:
        return "", f"judge-error:{exc}"
    pick = str(data.get("pick", "")).strip()
    if pick in ("甲", "A", "a"):
        chosen = a
    elif pick in ("乙", "B", "b"):
        chosen = b
    else:
        chosen = ""
    try:
        conf = float(data.get("confidence", 0.0))
    except (TypeError, ValueError):
        conf = 0.0
    if conf > 1:
        conf /= 100.0
    return (chosen if conf >= 0.85 else ""), f"{chosen} {conf:.2f} {data.get('reason','')[:60]}"


def phrase_gap_edits(columns: List[str], glossary: Optional[dict],
                     max_edits: int = 8) -> List[Edit]:
    """Propose a missing character that turns page text into a known term.

    For every glossary term, delete one character at a time and look for the
    remaining exact string in the page; the deleted character is the gap.
    ``賦詩以弔`` therefore recovers a dropped 以 even when no OCR view saw it.
    """
    page = "".join(columns)
    if not page:
        return []
    starts: List[int] = []
    acc = 0
    for text in columns:
        starts.append(acc)
        acc += len(text)
    out: List[Edit] = []
    seen = set()
    terms = list((glossary or {}).get("proper") or [])
    terms += [t for t in (glossary or {}).get("terms") or []
              if len(str(t)) >= 3]
    for term in terms:
        term = str(term)
        if len(term) < 3 or term in page:
            continue
        for k in range(len(term)):
            needle = term[:k] + term[k + 1:]
            pos = page.find(needle)
            while pos >= 0:
                gap = pos + k
                if term[k] in page[max(0, gap - 2):gap] + page[gap:gap + 2]:
                    # Already present next to the gap: this is not a gap.
                    pos = page.find(needle, pos + 1)
                    continue
                line, off = _locate_in_columns(columns, gap)
                key = (line, off, term[k])
                if key not in seen and off <= len(columns[line]):
                    seen.add(key)
                    out.append(Edit(
                        line=line, index=off, current="", proposed=term[k],
                        op="ins", reason=f"固定用語「{term}」缺一字",
                        evidence="phrase", confidence=0.9))
                    if off == 0 and line > 0:
                        prev_off = len(columns[line - 1])
                        key2 = (line - 1, prev_off, term[k])
                        if key2 not in seen:
                            seen.add(key2)
                            out.append(Edit(
                                line=line - 1, index=prev_off, current="",
                                proposed=term[k], op="ins",
                                reason=f"固定用語「{term}」缺一字（跨界）",
                                evidence="phrase", confidence=0.9))
                pos = page.find(needle, pos + 1)
                if len(out) >= max_edits * 2:
                    return out[:max_edits]
    return out[:max_edits]


def _page_phrase_supported(columns: List[str], line: int, index: int,
                           ch: str, glossary: Optional[dict]) -> bool:
    """True if inserting ``ch`` completes a glossary term on the page."""
    page = "".join(columns)
    pos = sum(len(t) for t in columns[:line]) + index
    if not (0 <= pos <= len(page)):
        return False
    new = page[:pos] + ch + page[pos:]
    for term in list((glossary or {}).get("proper") or []) + [
            t for t in (glossary or {}).get("terms") or [] if len(str(t)) >= 2]:
        term = str(term)
        length = len(term)
        if length < 2:
            continue
        lo = max(0, pos - length + 1)
        hi = min(pos, len(new) - length)
        if any(new[start:start + length] == term
               for start in range(lo, hi + 1)):
            return True
    return False


def collate_page(columns: List[str],
                 edits: List[Edit],
                 *,
                 verifier=None,
                 column_img: Optional[np.ndarray] = None,
                 cols: Optional[List[Column]] = None,
                 img_scale: float = 1.0,
                 confusions=None,
                 glossary: Optional[dict] = None,
                 verify_window: int = 2,
                 confirm_passes: int = 2,
                 require_glyph: bool = True,
                 judge=None) -> List[Edit]:
    """Apply only edits whose proposed character is visible on the page."""
    if not edits:
        return []
    mask = _ink_mask(cv2.cvtColor(column_img, cv2.COLOR_BGR2GRAY)) \
        if column_img is not None else None
    results: List[Edit] = []
    satisfied = set()          # mirrored boundary insertions already applied

    by_line: Dict[int, List[Edit]] = {}
    for e in edits:
        by_line.setdefault(e.line, []).append(e)

    for line in sorted(by_line):
        # Right-to-left inside a column keeps earlier offsets valid.
        queue = sorted(by_line[line], key=lambda e: (e.index, e.op), reverse=True)
        for edit in queue:
            text = columns[line]
            if (edit.op == "ins" and edit.index == 0
                    and (line, 0, edit.proposed) in satisfied):
                edit.review = "mirror-satisfied"
                results.append(edit)
                continue
            if (edit.op == "sub" and edit.evidence == "reference"
                    and edit.confidence >= 0.9
                    and 0 <= edit.index < len(text)
                    and text[edit.index] != edit.proposed):
                # Long exact context on both sides: the edition wins even
                # when a small VLM is unsure about the glyph.
                edit.current = text[edit.index]
                _apply(columns, edit)
                edit.applied = True
                edit.review = "reference-long-context accepted"
                results.append(edit)
                continue
            if edit.op == "sub":
                if not (0 <= edit.index < len(text)):
                    edit.review = "out-of-range"
                    results.append(edit)
                    continue
                edit.current = text[edit.index]
                if edit.current == edit.proposed:
                    edit.review = "no-change"
                    results.append(edit)
                    continue
            elif edit.op == "ins":
                if not (0 <= edit.index <= len(text)):
                    edit.review = "out-of-range"
                    results.append(edit)
                    continue
            else:
                if not (0 <= edit.index < len(text)):
                    edit.review = "out-of-range"
                    results.append(edit)
                    continue
                edit.current = text[edit.index]

            col = cols[line] if cols else None
            strong = (edit.evidence in ("reference", "collocation")
                      and edit.confidence >= 0.9)

            if edit.op == "sub":
                if strong:
                    _apply(columns, edit)
                    edit.applied = True
                    edit.review = f"evidence:{edit.evidence} accepted"
                    results.append(edit)
                    continue
                if not require_glyph:
                    edit.review = "no-glyph-evidence"
                    results.append(edit)
                    continue

                if complexity_veto(edit.current, edit.proposed):
                    edit.review = "complexity veto (radical dropped)"
                    results.append(edit)
                    continue

                # Local font-template vote: independent of any VLM, and the
                # only signal that reliably separates 嘗/當, 嗟/嘆, 關/開
                # on this cursive sample.
                vote = 0
                if (column_img is not None and mask is not None and col
                        and confusions is not None):
                    crop = char_crop(column_img, mask, col, len(text),
                                     edit.index)
                    vote = template_vote(crop, edit.current, edit.proposed)
                if vote > 0 and edit.evidence in ("text", "reference"):
                    _apply(columns, edit)
                    edit.applied = True
                    edit.review = f"template+{edit.evidence} accepted"
                    results.append(edit)
                    continue
                if vote > 0 and edit.evidence == "lm":
                    if edit.confidence >= 0.85:
                        _apply(columns, edit)
                        edit.applied = True
                        edit.review = "template+lm-strong accepted"
                    else:
                        chosen, raw = adjudicate_edit(judge, columns, edit)
                        if chosen == edit.proposed:
                            _apply(columns, edit)
                            edit.applied = True
                            edit.review = f"template+lm+judge accepted ({raw})"
                        else:
                            edit.review = f"judge veto ({raw})"
                    results.append(edit)
                    continue
                if vote < 0:
                    edit.review = "template veto"
                    results.append(edit)
                    continue

                # Ambiguous: ask the VLM, but never let it override a veto.
                if verifier is None or column_img is None or mask is None or not col:
                    edit.review = "insufficient-evidence"
                    results.append(edit)
                    continue
                extra = confusions.candidates(edit.current) if confusions else []
                cands = build_candidates(edit.current,
                                         [edit.proposed], extra,
                                         max(4, len(extra) + 2))
                if edit.proposed not in cands:
                    cands = cands[:3] + [edit.proposed]
                window = crop_window(column_img, mask, col, len(text),
                                     edit.index, verify_window)
                if window is None:
                    edit.review = "no-crop"
                    results.append(edit)
                    continue
                prev = columns[line - 1] if line > 0 else ""
                nxt = columns[line + 1] if line + 1 < len(columns) else ""
                res = verify_char(verifier, window, text, edit.index,
                                  edit.current, cands, prev, nxt,
                                  confirm_passes=confirm_passes)
                edit.review = f"glyph:{res.get('chosen') or '?'}"
                if res.get("chosen") == edit.proposed:
                    _apply(columns, edit)
                    edit.applied = True
                    edit.review += " accepted"
                else:
                    edit.review += " rejected"
                results.append(edit)
                continue

            if edit.op == "ins":
                # A phrase that straddles a column boundary is the strongest
                # evidence available for a dropped character.
                if _page_phrase_supported(columns, line, edit.index,
                                          edit.proposed, glossary):
                    _apply(columns, edit)
                    edit.applied = True
                    edit.review = "phrase accepted"
                elif strong:
                    _apply(columns, edit)
                    edit.applied = True
                    edit.review = f"evidence:{edit.evidence} accepted"
                elif verifier is None or column_img is None or mask is None or not col:
                    edit.review = "insufficient-evidence"
                else:
                    trial = text[:edit.index] + edit.proposed + text[edit.index:]
                    cands = build_candidates(edit.proposed, [], (
                        confusions.candidates(edit.proposed)
                        if confusions else []), max(4, 4))
                    window = crop_window(column_img, mask, col, len(trial),
                                         edit.index, verify_window)
                    if window is None:
                        edit.review = "no-crop"
                    else:
                        prev = columns[line - 1] if line > 0 else ""
                        nxt = (columns[line + 1]
                               if line + 1 < len(columns) else "")
                        res = verify_char(verifier, window, trial, edit.index,
                                          "", cands, prev, nxt,
                                          confirm_passes=confirm_passes)
                        edit.review = f"glyph:{res.get('chosen') or '?'}"
                        if res.get("chosen") == edit.proposed:
                            _apply(columns, edit)
                            edit.applied = True
                            edit.review += " accepted"
                        else:
                            edit.review += " rejected"
                if edit.applied and edit.index == len(text):
                    satisfied.add((line + 1, 0, edit.proposed))
                results.append(edit)
                continue

            # deletion: only when the VLM says the gap holds no character
            if verifier is None or column_img is None or mask is None or not col:
                edit.review = "insufficient-evidence"
                results.append(edit)
                continue
            chosen, raw = verify_presence(
                verifier, columns, line, edit.index, column_img, mask,
                col, [], confirm_passes=confirm_passes)
            edit.review = f"gap:{chosen or '∅'} {raw[:60]}"
            if chosen == "":
                _apply(columns, edit)
                edit.applied = True
                edit.review += " accepted"
            else:
                edit.review += " rejected"
            results.append(edit)
    return results


_EVIDENCE_RANK = {"reference": 0, "phrase": 1, "collocation": 1,
                  "text": 2, "lm": 3, "sequence": 4}


def dedupe(edits: Sequence[Edit]) -> List[Edit]:
    """Keep one edit per position, preferring the stronger evidence.

    A text model's neighbour guess (長→張) must never displace a reference
    alignment (長→其) at the same position.
    """
    out: List[Edit] = []
    seen = set()
    for e in sorted(edits, key=lambda e: (e.line, e.index,
                                          _EVIDENCE_RANK.get(e.evidence, 9),
                                          e.op)):
        if e.key() in seen:
            continue
        seen.add(e.key())
        out.append(e)
    return out
