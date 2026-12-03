"""Character bigram language model over a classical-Chinese corpus.

Used only as a weak tie-breaker when the visual verifier is unsure or when
candidates must be ordered. The corpus is expected to be newline-delimited
JSON with a ``content`` field (as in gujilab/chinese-classical-corpus).
"""

from __future__ import annotations

import gzip
import json
import math
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional

try:
    import opencc

    _T2S = opencc.OpenCC("t2s")
except Exception:  # optional dependency
    _T2S = None

CACHE_VERSION = 1
CJK_RANGES = ((0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFAFF))


def _is_cjk(ch: str) -> bool:
    cp = ord(ch)
    return any(a <= cp <= b for a, b in CJK_RANGES)


def _to_simplified(text: str) -> str:
    return _T2S.convert(text) if _T2S else text


def _iter_texts(corpus_path: str | Path,
                max_chars: int | None = None) -> Iterable[str]:
    emitted = 0
    with open(corpus_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = obj.get("content") or ""
            if not text:
                continue
            if max_chars is not None and emitted + len(text) > max_chars:
                text = text[: max(0, max_chars - emitted)]
            if text:
                yield text
                emitted += len(text)
            if max_chars is not None and emitted >= max_chars:
                return


def build_bigram(corpus_path: str | Path, cache_path: str | Path,
                 max_chars: int | None = None, min_count: int = 2,
                 progress=print) -> dict:
    unigrams: Counter = Counter()
    bigrams: Counter = Counter()
    total = 0
    for text in _iter_texts(corpus_path, max_chars):
        prev = ""
        for ch in text:
            if not _is_cjk(ch):
                prev = ""
                continue
            unigrams[ch] += 1
            if prev:
                bigrams[prev + ch] += 1
            prev = ch
        total += len(text)

    kept = {bg: c for bg, c in bigrams.items() if c >= min_count}
    payload = {
        "version": CACHE_VERSION,
        "chars": total,
        "unigrams": dict(unigrams),
        "bigrams": kept,
        "min_count": min_count,
    }
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(cache_path, "wt", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False)
    if progress:
        progress(f"已写入 {cache_path}：{total} 字，{len(unigrams)} 个单字，"
                 f"{len(kept)} 条二字组（出现次数≥{min_count}）")
    return payload


class CharLM:
    def __init__(self, unigrams: Dict[str, int], bigrams: Dict[str, int],
                 alpha: float = 0.5):
        self.unigrams = unigrams
        self.bigrams = bigrams
        self.alpha = alpha
        self.total = float(sum(unigrams.values())) or 1.0

    @classmethod
    def load(cls, path: str | Path) -> Optional["CharLM"]:
        path = Path(path)
        if not path.exists():
            return None
        try:
            with gzip.open(path, "rt", encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, json.JSONDecodeError):
            return None
        if data.get("version") != CACHE_VERSION:
            return None
        return cls(data["unigrams"], data["bigrams"])

    def _p(self, ch: str) -> float:
        return (self.unigrams.get(ch, 0) + self.alpha) / (
            self.total + self.alpha * 1e5)

    def _bigram_prob(self, prev: str, ch: str) -> float:
        prev_count = self.unigrams.get(prev, 0)
        return ((self.bigrams.get(prev + ch, 0) + self.alpha * self._p(ch))
                / (prev_count + self.alpha))

    def score(self, text: str, index: int, ch: str) -> float:
        """Log score of putting ``ch`` at ``index`` in ``text``."""
        text = _to_simplified(text)
        ch = _to_simplified(ch)
        if not ch:
            return float("-inf")
        prev = text[index - 1] if index > 0 else ""
        nxt = text[index + 1] if index + 1 < len(text) else ""
        log = math.log(self._p(ch))
        if prev:
            log += math.log(self._bigram_prob(prev, ch))
        if nxt:
            log += math.log(self._bigram_prob(ch, nxt))
        return log

    def rank(self, text: str, index: int, candidates: List[str]) -> List[str]:
        return sorted(candidates, key=lambda c: self.score(text, index, c),
                      reverse=True)
