"""Character error rate, per-column comparison, error localization."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Set, Tuple


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def alignment_ops(gt: str, pred: str) -> List[Tuple[str, int, int]]:
    """Levenshtein alignment as ops ('eq'|'sub'|'ins'|'del', gt_i, pred_j).

    'sub'/'ins' point at an erroneous pred character; 'del' means a gt
    character is missing from pred (pred_j is the gap position).
    """
    n, m = len(gt), len(pred)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + (gt[i - 1] != pred[j - 1]),
            )

    ops: List[Tuple[str, int, int]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and gt[i - 1] == pred[j - 1] and dp[i][j] == dp[i - 1][j - 1]:
            ops.append(("eq", i - 1, j - 1))
            i -= 1
            j -= 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            ops.append(("sub", i - 1, j - 1))
            i -= 1
            j -= 1
        elif j > 0 and dp[i][j] == dp[i][j - 1] + 1:
            ops.append(("ins", -1, j - 1))
            j -= 1
        else:
            ops.append(("del", i - 1, j))
            i -= 1
    ops.reverse()
    return ops


def align_errors(gt: str, pred: str) -> Tuple[int, Set[int], int]:
    """Return (edits, erroneous pred positions, missing gt chars)."""
    ops = alignment_ops(gt, pred)
    errors = {j for kind, _, j in ops if kind in ("sub", "ins")}
    missing = sum(1 for kind, _, _ in ops if kind == "del")
    return len(errors) + missing, errors, missing


def segment_accuracy(ops: List[Tuple[str, int, int]], start: int, end: int) -> Tuple[int, int]:
    """(gt_chars, errors) for the gt span aligned to pred[start:end]."""
    gt_chars = errors = 0
    for kind, _, j in ops:
        if not (start <= j < end):
            continue
        if kind == "eq":
            gt_chars += 1
        elif kind == "sub":
            gt_chars += 1
            errors += 1
        elif kind == "del":
            gt_chars += 1
            errors += 1
        else:  # ins
            errors += 1
    return gt_chars, errors


@dataclass
class Detection:
    flagged: int = 0
    hit: int = 0
    missed: int = 0
    false_alarms: int = 0

    @property
    def precision(self) -> float:
        return self.hit / self.flagged if self.flagged else 0.0

    @property
    def recall(self) -> float:
        denom = self.hit + self.missed
        return self.hit / denom if denom else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0


def detection(flagged: Set[int], errors: Set[int], missing: int = 0) -> Detection:
    hit = flagged & errors
    return Detection(
        flagged=len(flagged), hit=len(hit),
        missed=len(errors - flagged) + missing,
        false_alarms=len(flagged - errors),
    )


def _ranks(values: List[float]) -> List[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def spearman(x: List[float], y: List[float]) -> Optional[float]:
    if len(x) != len(y) or len(x) < 3:
        return None
    rx, ry = _ranks(x), _ranks(y)
    n = len(x)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = sum((a - mx) ** 2 for a in rx) ** 0.5
    dy = sum((b - my) ** 2 for b in ry) ** 0.5
    return num / (dx * dy) if dx and dy else None


def _normalize(text: str) -> str:
    return "".join(ch for ch in text if not ch.isspace())


@dataclass
class ErrorBreakdown:
    total: int = 0
    shape: List[Tuple[str, str]] = field(default_factory=list)
    other_sub: List[Tuple[str, str]] = field(default_factory=list)
    extra: List[str] = field(default_factory=list)      # 多字
    missing: List[str] = field(default_factory=list)    # 脱字

    def to_dict(self) -> dict:
        return {
            "total": self.total,
            "shape": len(self.shape),
            "other_sub": len(self.other_sub),
            "extra": len(self.extra),
            "missing": len(self.missing),
            "shape_pairs": [f"{a}→{b}" for a, b in self.shape[:20]],
            "other_pairs": [f"{a}→{b}" for a, b in self.other_sub[:20]],
            "extra_chars": "".join(self.extra[:40]),
            "missing_chars": "".join(self.missing[:40]),
        }

    def summary(self) -> str:
        parts = [f"形近替换 {len(self.shape)}"]
        parts.append(f"其他替换 {len(self.other_sub)}")
        parts.append(f"多字 {len(self.extra)}")
        parts.append(f"脱字 {len(self.missing)}")
        return "，".join(parts)


def classify_errors(gt: str, pred: str, confusions=None) -> ErrorBreakdown:
    """Split edit operations into shape-confusion / other / extra / missing."""
    gt_n, pred_n = _normalize(gt), _normalize(pred)
    result = ErrorBreakdown()
    for kind, i, j in alignment_ops(gt_n, pred_n):
        if kind == "sub":
            pair = (gt_n[i], pred_n[j])
            if confusions is not None and confusions.related(*pair):
                result.shape.append(pair)
            else:
                result.other_sub.append(pair)
        elif kind == "ins":
            result.extra.append(pred_n[j])
        elif kind == "del":
            result.missing.append(gt_n[i])
    result.total = (len(result.shape) + len(result.other_sub)
                    + len(result.extra) + len(result.missing))
    return result


@dataclass
class PageScore:
    total_gt: int = 0
    edits: int = 0
    columns: List[Tuple[str, str]] = field(default_factory=list)

    @property
    def accuracy(self) -> float:
        if self.total_gt == 0:
            return 0.0
        return max(0.0, 1.0 - self.edits / self.total_gt)

    @property
    def cer(self) -> float:
        return 1.0 - self.accuracy


def score(gt: str, pred: str, gt_lines: Optional[List[str]] = None,
          pred_lines: Optional[List[str]] = None) -> PageScore:
    gt_n = _normalize(gt)
    pred_n = _normalize(pred)
    result = PageScore(total_gt=len(gt_n), edits=levenshtein(gt_n, pred_n))
    if gt_lines and pred_lines and len(gt_lines) == len(pred_lines):
        result.columns = list(zip(gt_lines, pred_lines))
    return result
