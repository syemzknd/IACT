"""Align OCR output against a known edition of the same text.

When the source text (e.g. the poem collection that quotes this manuscript)
is available, alignment is the strongest constraint available: a mismatch
inside a long exactly-matching window is almost certainly an OCR error.
Suggestions are advisory unless ``source.auto_apply`` is enabled.
"""

from __future__ import annotations

import difflib
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple


@dataclass
class SourceSuggestion:
    line: int              # 0-based column index
    offset: int            # 0-based character offset inside that column
    ocr: str               # current OCR character ("" = missing in OCR)
    ref: str               # reference character ("" = extra in OCR)
    confidence: float
    left: str = ""         # exact OCR context before the edit
    right: str = ""        # exact OCR context after the edit

    def to_dict(self) -> dict:
        return {
            "line": self.line,
            "offset": self.offset,
            "ocr": self.ocr,
            "ref": self.ref,
            "confidence": round(self.confidence, 3),
            "left": self.left,
            "right": self.right,
        }


def load_reference(source_dir: str | Path | None, stem: str) -> Optional[str]:
    """Per-page reference if present, else the whole corpus.

    A whole corpus is matched by sliding window inside
    :func:`source_constraints`, so a page only needs to occur somewhere in
    the corpus (gujishidian's reference-alignment idea).
    """
    if not source_dir:
        return None
    path = Path(source_dir)
    for candidate in (path / f"{stem}.txt", path / f"{stem}.md"):
        if candidate.exists():
            return candidate.read_text(encoding="utf-8")
    if not path.is_dir():
        return None
    chunks: List[str] = []
    for candidate in sorted(path.glob("**/*")):
        if candidate.suffix.lower() not in (".txt", ".md"):
            continue
        try:
            text = candidate.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        if text.strip():
            chunks.append(text)
    return "\n".join(chunks) if chunks else None


def _bare(text: str) -> str:
    return "".join(ch for ch in text if not ch.isspace())


def source_constraints(columns: List[str],
                       reference: str) -> List[SourceSuggestion]:
    ocr = _bare("\n".join(columns))
    ref = _bare(reference)
    if not ocr or not ref:
        return []

    # A whole-book corpus: locate the passage this page quotes before
    # aligning, otherwise every unrelated book pollutes the diff.
    if len(ref) > max(3 * len(ocr), 120):
        width = max(2 * len(ocr), 120)
        step = max(len(ocr) // 2, 60)
        best_ratio, best_chunk = 0.0, ""
        starts = list(range(0, max(1, len(ref) - width + 1), step))
        if starts and starts[-1] + width < len(ref):
            starts.append(len(ref) - width)
        for start in starts:
            chunk = ref[start:start + width]
            ratio = difflib.SequenceMatcher(None, ocr, chunk,
                                            autojunk=False).ratio()
            if ratio > best_ratio:
                best_ratio, best_chunk = ratio, chunk
        if best_ratio < 0.45:
            return []
        ref = best_chunk

    starts: List[int] = []
    acc = 0
    for line in columns:
        starts.append(acc)
        acc += len(_bare(line))

    def locate(pos: int) -> Tuple[int, int]:
        line = 0
        for i, start in enumerate(starts):
            if pos >= start:
                line = i
            else:
                break
        return line, pos - starts[line]

    matcher = difflib.SequenceMatcher(None, ocr, ref, autojunk=False)
    ops = matcher.get_opcodes()
    out: List[SourceSuggestion] = []

    for k, (kind, i0, i1, j0, j1) in enumerate(ops):
        if kind == "equal":
            continue
        left = ops[k - 1] if k > 0 else None
        right = ops[k + 1] if k + 1 < len(ops) else None
        left_ctx = (left[2] - left[1]) if left and left[0] == "equal" else 0
        right_ctx = (right[2] - right[1]) if right and right[0] == "equal" else 0
        ctx = min(left_ctx, right_ctx)

        if kind == "replace" and (i1 - i0) == (j1 - j0) and (i1 - i0) > 0:
            for d in range(i1 - i0):
                ocr_ch, ref_ch = ocr[i0 + d], ref[j0 + d]
                if ocr_ch == ref_ch:
                    continue
                # Adjacent errors shrink min(left,right) to 1; total exact
                # context on both sides is the better confidence signal.
                support = min(left_ctx + right_ctx, 12)
                conf = 0.55 + support * 0.03
                if ref_ch not in ocr[max(0, i0 - 2):i1 + 2]:
                    conf += 0.03
                line, off = locate(i0 + d)
                out.append(SourceSuggestion(line, off, ocr_ch, ref_ch,
                                            min(0.98, conf),
                                            left=ocr[max(0, i0 - 8):i0],
                                            right=ocr[i1:i1 + 8]))
        elif kind == "delete" and ctx >= 3:
            # characters present in OCR but absent from the edition
            for d in range(i0, i1):
                line, off = locate(d)
                out.append(SourceSuggestion(line, off, ocr[d], "",
                                            0.35 + min(ctx, 6) * 0.03,
                                            left=ocr[max(0, i0 - 8):i0],
                                            right=ocr[i1:i1 + 8]))
        elif kind == "insert" and ctx >= 3:
            # characters missing from OCR
            for d in range(j0, j1):
                line, off = locate(i0 if i0 < len(ocr) else max(0, len(ocr) - 1))
                out.append(SourceSuggestion(line, off, "", ref[d],
                                            0.35 + min(ctx, 6) * 0.03,
                                            left=ocr[max(0, i0 - 8):i0],
                                            right=ocr[i0:i0 + 8]))
    return out
