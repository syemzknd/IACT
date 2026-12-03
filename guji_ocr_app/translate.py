"""Classical Chinese → modern Chinese translation, used as an OCR validator.

Three separate steps, deliberately not fused:

1. punctuation / collation — add punctuation only, flag suspect characters;
2. translation — translate the *settled* reading, with context and glossary;
3. faithfulness audit — check the translation against the source for
   additions, omissions and speculation.

The translator never rewrites the OCR text. Everything is anchored back to
the OCR output so a human can locate the passages.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import yaml

from .engine import OCRError, TextLLMClient
from .normalize import to_traditional

DEFAULT_GLOSSARY = Path(__file__).with_name("glossary.yaml")


PUNCT_SYSTEM = """你是精於校勘的中國古籍文獻學家。用戶給出的是古籍行草手稿的 OCR 結果：
豎排從右到左分行、列內從上到下，沒有標點，可能夾雜個別 OCR 形近誤認的字。

本步只做兩件事，不做翻譯：
1. 加句讀：只加標點，不增刪改動原文任何字，保持繁體。
   原文若確有誤字也照錄，不要代改、不要補字。
2. 標出疑似 OCR 誤認的字（suspects）。只列形近字或連筆多寫/少寫造成的可能誤認；
   繁簡差異、異體字、通假字，以及正確的人名、地名、官職、書名不要列。
   wrong 必須逐字抄自原文，用最小片段；context 抄 wrong 前後共 4–10 字；
   suggestion 與 wrong 等長、逐字給出替換，不確定時填空字串；confidence 為 0–1。

只輸出 JSON 對象：
{"punctuated": "加標點後的原文（不增刪字）",
  "suspects": [{"wrong": "", "context": "", "suggestion": "", "reason": "", "confidence": 0.0}]}"""

TRANSLATE_SYSTEM = """你是古籍文白翻譯專家。輸入是已經校訂句讀的原文：標點已定，
字形不再改動，你只負責翻譯。

要求：
1. 忠實：逐句譯成現代漢語，不增不減，不臆測補義；原文有專名、典故按注釋理解。
2. 通順：符合現代漢語表達，但不得為了通順而添加原文沒有的信息。
3. sentences：按原文句讀切分，逐句給出 source（嚴格逐字抄自輸入，可含標點）、
   translation、fluency（0–100）。語意完整、銜接自然得高分；生硬直譯、靠猜測補足
   文義要扣分；若某句只能靠猜測才譯通，fluency 不得高於 40。
4. translation：全段譯文（可與逐句譯文合併）。
只輸出 JSON 對象，不要輸出任何其他文字：
{"translation": "", "sentences": [{"source": "", "translation": "", "fluency": 0}]}"""

FAITH_SYSTEM = """你是譯文審校員。對照原文與譯文，逐句檢查忠實性，只找四類問題：
「增」（譯文有原文沒有的信息）、「刪」（漏譯）、「臆測」（把不確定當確定或自行補足）、
「誤譯」（與原文意思不符）。不要評價文采，不要改寫譯文。
只輸出 JSON：{"issues": [{"sentence": 1, "type": "增|刪|臆測|誤譯", "detail": ""}],
"score": 0}
sentence 是句序（從 1 開始）；score 為忠實度 0–100，無問題給 95–100。"""

USER_PUNCT = """{context}原文（無標點，可能缺字或誤字）：
{text}

請輸出句讀結果與疑誤字。"""

USER_TRANSLATE = """{glossary}{context}已校訂句讀的原文：
{text}

請逐句翻譯。"""

USER_FAITH = """原文（已句讀）：
{source}

譯文：
{translation}

逐句譯文：
{sentences}

請做忠實性檢查。"""


@dataclass
class Suspect:
    wrong: str
    suggestion: str = ""
    reason: str = ""
    confidence: float = 0.0
    start: Optional[int] = None      # absolute char offset in the joined OCR text
    end: Optional[int] = None
    line: Optional[int] = None       # 0-based column index (0 = rightmost)
    line_offset: Optional[int] = None

    @property
    def anchored(self) -> bool:
        return self.start is not None

    def flagged_positions(self) -> List[int]:
        if not self.anchored:
            return []
        if self.suggestion and len(self.suggestion) == len(self.wrong):
            return [self.start + i for i, ch in enumerate(self.wrong)
                    if ch != self.suggestion[i]]
        return list(range(self.start, self.end))

    def to_dict(self) -> dict:
        return {
            "wrong": self.wrong,
            "suggestion": self.suggestion,
            "reason": self.reason,
            "confidence": self.confidence,
            "start": self.start,
            "end": self.end,
            "line": self.line,
            "line_offset": self.line_offset,
        }


@dataclass
class Sentence:
    text: str
    translation: str = ""
    fluency: float = 0.0
    start: Optional[int] = None
    end: Optional[int] = None
    suspects: List[Suspect] = field(default_factory=list)


@dataclass
class Segment:
    start: int
    text: str
    punctuated: str = ""
    translation: str = ""
    fluency: float = 0.0
    sentences: List[Sentence] = field(default_factory=list)
    suspects: List[Suspect] = field(default_factory=list)
    faithfulness_score: Optional[float] = None
    faithfulness_issues: List[dict] = field(default_factory=list)


@dataclass
class TranslationReport:
    model: str
    total_chars: int
    fluency: float
    estimated_accuracy: float
    flagged_chars: int
    source_text: str = ""
    punctuated_text: str = ""
    segments: List[Segment] = field(default_factory=list)
    suspects: List[Suspect] = field(default_factory=list)
    faithfulness_score: Optional[float] = None
    faithfulness_issues: List[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "model": self.model,
            "source_text": self.source_text,
            "punctuated_text": self.punctuated_text,
            "total_chars": self.total_chars,
            "fluency": round(self.fluency, 2),
            "flagged_chars": self.flagged_chars,
            "estimated_accuracy": round(self.estimated_accuracy, 4),
            "faithfulness_score": (round(self.faithfulness_score, 1)
                                   if self.faithfulness_score is not None else None),
            "faithfulness_issues": self.faithfulness_issues,
            "suspects": [s.to_dict() for s in self.suspects],
            "segments": [
                {
                    "start": seg.start,
                    "text": seg.text,
                    "punctuated": seg.punctuated,
                    "translation": seg.translation,
                    "fluency": seg.fluency,
                    "faithfulness_score": seg.faithfulness_score,
                    "faithfulness_issues": seg.faithfulness_issues,
                    "suspects": [s.to_dict() for s in seg.suspects],
                    "sentences": [
                        {
                            "text": sen.text,
                            "start": sen.start,
                            "translation": sen.translation,
                            "fluency": sen.fluency,
                            "suspects": [s.to_dict() for s in sen.suspects],
                        }
                        for sen in seg.sentences
                    ],
                }
                for seg in self.segments
            ],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)

    def to_text(self) -> str:
        parts = []
        for i, seg in enumerate(self.segments, 1):
            parts.append(f"【第 {i} 段】")
            parts.append("原文（句读）：" + seg.punctuated)
            parts.append("译文：" + seg.translation)
            parts.append(f"通顺度：{seg.fluency:.0f}/100")
            low = [sen for sen in seg.sentences if sen.fluency < 60]
            if low:
                parts.append("低通顺度句（复核重点）：")
                for sen in low:
                    parts.append(f"  [{sen.fluency:.0f}] {sen.text}｜{sen.translation}")
            if seg.faithfulness_issues:
                parts.append(f"忠实性问题（忠实度 {seg.faithfulness_score or 0:.0f}）：")
                for issue in seg.faithfulness_issues:
                    parts.append(f"  [{issue.get('type', '')}] 第 {issue.get('sentence', '?')} 句："
                                 f"{issue.get('detail', '')}")
            parts.append("")
        parts.append(f"通顺度合计：{self.fluency:.1f}/100"
                     f" ｜ 疑误标记：{self.flagged_chars} 字"
                     f" ｜ 估计字准确率：{self.estimated_accuracy * 100:.2f}%")
        if self.faithfulness_score is not None:
            parts.append(f"忠实度：{self.faithfulness_score:.1f}/100"
                         f" ｜ 忠实性问题：{len(self.faithfulness_issues)} 处")
        if self.suspects:
            parts.append("")
            parts.append("疑误位置（仅供人工复核，不改动原文）：")
            for s in self.suspects:
                where = (f"第 {s.line + 1} 列第 {s.line_offset + 1} 字"
                         if s.anchored else "原文中未定位")
                fix = f" → 疑为「{s.suggestion}」" if s.suggestion else ""
                parts.append(f"  {where}「{s.wrong}」{fix}：{s.reason}")
        return "\n".join(parts)


def load_glossary(path: str | Path | None = None) -> Dict:
    p = Path(path) if path else DEFAULT_GLOSSARY
    if not p.exists():
        return {}
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError:
        return {}
    if not isinstance(data, dict):
        return {}
    terms = data.get("terms") or {}
    if not isinstance(terms, dict):
        terms = {}
    proper = data.get("proper") or []
    if isinstance(proper, dict):
        proper = list(proper)
    elif not isinstance(proper, list):
        proper = []
    return {"terms": {str(k): str(v) for k, v in terms.items()},
            "proper": {str(t): True for t in proper if t},
            "notes": str(data.get("notes", "") or "")}


def _glossary_block(glossary: Dict) -> str:
    if not glossary:
        return ""
    lines = ["專名與典故（供理解，不必逐字寫進譯文）："]
    for term, meaning in glossary.get("terms", {}).items():
        lines.append(f"- {term}：{meaning}")
    notes = glossary.get("notes", "").strip()
    if notes:
        lines.append(f"背景：{notes}")
    return "\n".join(lines) + "\n\n"


def build_chunks(lines: List[str], max_chars: int) -> List[Segment]:
    """Split column lines into consecutive chunks without dropping characters."""
    chunks: List[Segment] = []
    buf: List[str] = []
    buf_len = 0
    start = 0
    consumed = 0
    for line in lines:
        line_len = len(line)
        if buf and buf_len + line_len > max_chars:
            chunks.append(Segment(start=start, text="".join(buf)))
            start = consumed
            buf, buf_len = [], 0
        buf.append(line)
        buf_len += line_len
        consumed += line_len
    if buf:
        chunks.append(Segment(start=start, text="".join(buf)))
    return chunks


def _find(text: str, needle: str) -> int:
    if not needle:
        return -1
    idx = text.find(needle)
    if idx >= 0:
        return idx
    trad = to_traditional(needle)
    if trad != needle:
        idx = text.find(trad)
        if idx >= 0:
            return idx
    return -1


def _occurrences(text: str, needle: str, start: int, end: int) -> List[int]:
    out = []
    pos = text.find(needle, start, end)
    while pos >= 0:
        out.append(pos)
        pos = text.find(needle, pos + 1, end)
    return out


def _anchor(suspect: Suspect, chunk: Segment, text: str,
            window: tuple[int, int] | None = None,
            context: str = "") -> None:
    """Locate the suspect inside its sentence, disambiguating repeats by context."""
    needle = _strip_suspect(suspect.wrong)
    if not needle:
        return
    local_start = 0
    local_end = len(chunk.text)
    if window:
        local_start = max(0, window[0] - chunk.start)
        local_end = min(len(chunk.text), window[1] - chunk.start)
    ctx = _strip_suspect(context)

    cands = _occurrences(chunk.text, needle, local_start, local_end)
    if not cands and window:
        cands = _occurrences(chunk.text, needle, 0, len(chunk.text))
    if not cands:
        return
    idx = cands[0]
    if len(cands) > 1 and ctx:
        for i in cands:
            snippet = _strip_suspect(
                chunk.text[max(0, i - len(ctx)):i + len(needle) + len(ctx)])
            if ctx in snippet or snippet in ctx:
                idx = i
                break
    suspect.wrong = needle
    suspect.start = chunk.start + idx
    suspect.end = min(suspect.start + len(needle), len(text))


def _strip_suspect(s: str) -> str:
    return re.sub(r"[\s　，。、；：？！「」『』（）《》〈〉·,.!?;:()\[\]\"'“”‘’]", "", s)


def _bare_equal(a: str, b: str) -> bool:
    return _strip_suspect(a) == _strip_suspect(b)


def _parse_json(raw: str) -> dict:
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        start, end = raw.find("{"), raw.rfind("}")
        if start >= 0 and end > start:
            return json.loads(raw[start:end + 1])
        raise


def _clamp_score(value) -> float:
    try:
        score = float(value)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(100.0, score))


def _parse_confidence(value) -> float:
    try:
        conf = float(value)
    except (TypeError, ValueError):
        return 0.0
    if conf > 1.0:
        conf /= 100.0
    return max(0.0, min(1.0, conf))


def _dedupe(suspects: List[Suspect]) -> List[Suspect]:
    seen = set()
    out = []
    for s in suspects:
        key = (s.start, s.end, s.wrong, s.suggestion)
        if key in seen:
            continue
        seen.add(key)
        out.append(s)
    return out


def _make_suspect(item) -> Optional[Suspect]:
    if not isinstance(item, dict):
        return None
    wrong = _strip_suspect(str(item.get("wrong", "") or ""))
    if not wrong:
        return None
    return Suspect(
        wrong=wrong,
        suggestion=_strip_suspect(str(item.get("suggestion", "") or "")),
        reason=str(item.get("reason", "") or ""),
        confidence=_parse_confidence(item.get("confidence", 0)),
    )


class Translator:
    def __init__(self, base_url: str, api_key: str, model: str,
                 temperature: float = 0.0, max_tokens: int = 4096,
                 timeout: int = 240, chunk_chars: int = 200,
                 json_mode: bool = True, faithfulness: bool = True,
                 glossary_path: str | Path | None = None,
                 context_chars: int = 80):
        self.client = TextLLMClient(
            base_url=base_url, api_key=api_key, model=model,
            temperature=temperature, max_tokens=max_tokens, timeout=timeout,
            json_mode=json_mode,
        )
        self.chunk_chars = max(20, chunk_chars)
        self.model = model
        self.faithfulness = faithfulness
        self.context_chars = max(0, context_chars)
        self.glossary = load_glossary(glossary_path)

    # ------------------------------------------------------------- LLM steps
    def _punct_context(self, prev: str, nxt: str) -> str:
        n = self.context_chars
        parts = []
        if prev and n:
            parts.append(f"前文（僅供銜接，不要輸出）：「{prev[-n:]}」")
        if nxt and n:
            parts.append(f"後文（僅供銜接，不要輸出）：「{nxt[:n]}」")
        return "\n".join(parts) + "\n\n" if parts else ""

    def _punctuate(self, text: str, prev: str, nxt: str) -> dict:
        context = self._punct_context(prev, nxt)
        glossary = _glossary_block(self.glossary)
        user = USER_PUNCT.format(context=context, text=text)
        if glossary:
            user = glossary + user
        last: Exception | None = None
        for _ in range(2):
            try:
                data = _parse_json(self.client.chat(PUNCT_SYSTEM, user))
                punctuated = str(data.get("punctuated", "") or "")
                if punctuated and _bare_equal(punctuated, text):
                    return {"punctuated": punctuated,
                            "suspects": data.get("suspects", []) or []}
                last = ValueError("句讀結果改動了原文")
            except Exception as exc:
                last = exc
        # Fall back to the untouched text: never let punctuation invent chars.
        return {"punctuated": text, "suspects": [], "error": str(last)}

    def _translate(self, punctuated: str, prev: str, nxt: str) -> dict:
        context = self._punct_context(prev, nxt)
        user = USER_TRANSLATE.format(glossary=_glossary_block(self.glossary),
                                     context=context, text=punctuated)
        last: Exception | None = None
        for _ in range(2):
            try:
                return _parse_json(self.client.chat(TRANSLATE_SYSTEM, user))
            except Exception as exc:
                last = exc
        raise OCRError(f"翻译失败: {last}")

    def _audit(self, punctuated: str, translation: str,
               sentences: List[Sentence]) -> tuple[Optional[float], List[dict]]:
        if not self.faithfulness:
            return None, []
        listing = "\n".join(f"{i + 1}. {s.text}｜{s.translation}"
                            for i, s in enumerate(sentences))
        user = USER_FAITH.format(source=punctuated, translation=translation,
                                 sentences=listing or "（无逐句译）")
        try:
            data = _parse_json(self.client.chat(FAITH_SYSTEM, user))
        except Exception:
            return None, []
        issues = [i for i in (data.get("issues") or []) if isinstance(i, dict)]
        score = data.get("score")
        try:
            score_f = max(0.0, min(100.0, float(score)))
        except (TypeError, ValueError):
            score_f = None
        return score_f, issues

    # --------------------------------------------------------------- pipeline
    def translate_lines(self, lines: List[str],
                        context_prev: str = "",
                        context_next: str = "") -> TranslationReport:
        lines = [line for line in lines if line]
        full = "".join(lines)
        if not full:
            return TranslationReport(model=self.model, total_chars=0,
                                     fluency=0.0, estimated_accuracy=0.0,
                                     flagged_chars=0)

        segments = build_chunks(lines, self.chunk_chars)
        weighted = 0.0
        faith_weighted = 0.0
        faith_chars = 0
        all_issues: List[dict] = []

        for idx, seg in enumerate(segments):
            prev = context_prev if idx == 0 else segments[idx - 1].text
            nxt = context_next if idx == len(segments) - 1 else segments[idx + 1].text

            punct = self._punctuate(seg.text, prev, nxt)
            seg.punctuated = punct["punctuated"]

            for item in punct.get("suspects", []) or []:
                suspect = _make_suspect(item)
                if not suspect:
                    continue
                _anchor(suspect, seg, full, None,
                        str(item.get("context", "") or ""))
                seg.suspects.append(suspect)

            translated = self._translate(seg.punctuated, prev, nxt)
            seg.translation = str(translated.get("translation", "") or "")

            for no, item in enumerate(translated.get("sentences", []) or [], 1):
                if not isinstance(item, dict):
                    continue
                source = str(item.get("source", "") or "")
                bare = _strip_suspect(source)
                sen = Sentence(
                    text=bare,
                    translation=str(item.get("translation", "") or ""),
                    fluency=_clamp_score(item.get("fluency", 0)),
                )
                if bare:
                    idx_in_seg = _find(seg.text, bare)
                    if idx_in_seg >= 0:
                        sen.start = seg.start + idx_in_seg
                        sen.end = min(sen.start + len(bare), len(full))
                seg.sentences.append(sen)

            if seg.sentences:
                covered = sum(len(s.text) for s in seg.sentences) or 1
                seg.fluency = sum(s.fluency * len(s.text)
                                  for s in seg.sentences) / covered
            else:
                seg.fluency = _clamp_score(translated.get("fluency", 0))

            score, issues = self._audit(seg.punctuated, seg.translation,
                                        seg.sentences)
            seg.faithfulness_score = score
            seg.faithfulness_issues = issues
            if score is not None:
                faith_weighted += score * len(seg.text)
                faith_chars += len(seg.text)
            for issue in issues:
                item = dict(issue)
                item["segment"] = idx + 1
                all_issues.append(item)

            weighted += seg.fluency * len(seg.text)

        suspects = _dedupe([s for seg in segments for s in seg.suspects])
        for seg in segments:
            seg.suspects = _dedupe(seg.suspects)
        flagged = set()
        for s in suspects:
            flagged.update(s.flagged_positions())
        for s in suspects:
            if s.anchored:
                s.line, s.line_offset = _locate(s.start, lines)
        total = len(full)
        fluency = weighted / total if total else 0.0
        return TranslationReport(
            model=self.model, total_chars=total, fluency=fluency,
            flagged_chars=len(flagged),
            estimated_accuracy=max(0.0, 1.0 - len(flagged) / total) if total else 0.0,
            source_text=full,
            punctuated_text="".join(seg.punctuated for seg in segments),
            segments=segments, suspects=suspects,
            faithfulness_score=(faith_weighted / faith_chars
                                if faith_chars else None),
            faithfulness_issues=all_issues,
        )


def _locate(offset: int, lines: List[str]) -> tuple[int, int]:
    consumed = 0
    for i, line in enumerate(lines):
        if offset < consumed + len(line):
            return i, offset - consumed
        consumed += len(line)
    last = len(lines) - 1
    return (last, len(lines[last]) - 1) if last >= 0 else (0, 0)
