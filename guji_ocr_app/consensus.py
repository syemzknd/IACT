"""Character-level consensus across multiple OCR views.

Views may come from different models, different crops (whole page, half page,
single column) or repeated passes. They are aligned to a medoid reference by
edit distance; every character position then holds a vote. Only positions
where views disagree are sent on to sparse visual verification.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from .evaluate import alignment_ops, levenshtein


@dataclass
class Dispute:
    index: int                       # position in the consensus column text
    candidates: Dict[str, int]       # char -> vote count ("" = deletion)
    chosen: str
    agreement: float
    resolution: str = "vote"         # vote | verify | source
    evidence: str = ""

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "candidates": {k or "∅": v for k, v in self.candidates.items()},
            "chosen": self.chosen,
            "agreement": round(self.agreement, 3),
            "resolution": self.resolution,
            "evidence": self.evidence,
        }


@dataclass
class ColumnConsensus:
    text: str
    agreement: float
    views: int
    disputes: List[Dispute] = field(default_factory=list)
    candidate_chars: List[str] = field(default_factory=list)

    @property
    def disputed_count(self) -> int:
        return len(self.disputes)

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "agreement": round(self.agreement, 3),
            "views": self.views,
            "disputed": self.disputed_count,
            "disputes": [d.to_dict() for d in self.disputes],
        }


def clean_line(text: str) -> str:
    text = text.replace(" ", "").replace("　", "").strip().strip("`").strip()
    for prefix in ("识别结果：", "识别结果:", "结果：", "结果:"):
        if text.startswith(prefix):
            text = text[len(prefix):].strip()
    return text


def similarity(a: str, b: str) -> int:
    return max(len(a), len(b)) - levenshtein(a, b)


def _medoid(votes: List[Tuple[str, str]]) -> Tuple[str, str]:
    best_name, best_text, best_score = votes[0][0], votes[0][1], -1
    for name, text in votes:
        score = sum(similarity(text, other) for _, other in votes)
        if score > best_score:
            best_name, best_text, best_score = name, text, score
    return best_name, best_text


KIND_PRIORITY = {"page": 3, "halves": 2, "column": 1}
KIND_WEIGHT = {"page": 2.0, "halves": 1.5, "column": 0.5}
MODEL_WEIGHT = (1.0, 0.8, 0.65, 0.55)
RELIABLE = {"page", "halves"}


def _model_weight(rank: int) -> float:
    if rank < 0:
        return 1.0
    return MODEL_WEIGHT[min(rank, len(MODEL_WEIGHT) - 1)]


def _normalize_votes(votes) -> List[Tuple[str, str, str, int]]:
    out = []
    for vote in votes:
        if len(vote) == 4:
            name, text, kind, rank = vote
        elif len(vote) == 3:
            name, text, kind = vote
            rank = 0
        else:
            name, text = vote
            kind, rank = "page", 0
        text = clean_line(text)
        if text:
            out.append((name, text, kind, int(rank)))
    return out


def consensus_column(votes, min_votes: int = 2) -> ColumnConsensus:
    """Merge per-view texts with the most reliable view as the base.

    Whole-page and half-page views carry context and are weighted above
    single-column crops (which lose context and misread far more often).
    Disagreements are kept for sparse visual verification instead of being
    silently majority-voted away.
    """
    votes = _normalize_votes(votes)
    if not votes:
        return ColumnConsensus(text="", agreement=0.0, views=0)
    if len(votes) == 1:
        _, text, _, _ = votes[0]
        return ColumnConsensus(text=text, agreement=1.0, views=1,
                               candidate_chars=list(text))

    best_priority = max(KIND_PRIORITY.get(v[2], 0) for v in votes)
    pool = [v for v in votes if KIND_PRIORITY.get(v[2], 0) == best_priority]
    best_rank = min(v[3] for v in pool)
    pool = [v for v in pool if v[3] == best_rank] or pool
    _, ref = _medoid([(v[0], v[1]) for v in pool])

    total_weight = sum(KIND_WEIGHT.get(v[2], 1.0) * _model_weight(v[3])
                       for v in votes)
    char_votes: List[Counter] = [Counter() for _ in ref]
    char_views: List[Dict[str, set]] = [defaultdict(set) for _ in ref]
    ins_votes: Dict[int, Counter] = defaultdict(Counter)
    ins_views: Dict[int, Dict[str, set]] = defaultdict(lambda: defaultdict(set))

    for _, text, kind, rank in votes:
        weight = KIND_WEIGHT.get(kind, 1.0) * _model_weight(rank)
        pending: List[str] = []
        pos = 0

        def flush(at: int) -> None:
            if pending:
                seq = "".join(pending)
                ins_votes[at][seq] += weight
                ins_views[at][seq].add(kind)

        for op, _, j in alignment_ops(ref, text):
            if op in ("eq", "sub", "del"):
                flush(pos)
                ch = text[j] if op != "del" else ""
                char_votes[pos][ch] += weight
                char_views[pos][ch].add(kind)
                pos += 1
            else:
                pending.append(text[j])
        flush(pos)

    parts: List[str] = []
    disputes: List[Dispute] = []
    agreements: List[float] = []
    final_index = 0

    for gap in range(len(ref) + 1):
        ins_counter = ins_votes.get(gap)
        if ins_counter:
            seq, weight = ins_counter.most_common(1)[0]
            views = ins_views[gap][seq]
            accepted = (weight > total_weight / 2
                        and len(views & RELIABLE) >= 1
                        and len(views) >= min_votes)
            if accepted:
                parts.append(seq)
                final_index += len(seq)
            elif len(ins_counter) > 1 or weight < total_weight:
                disputes.append(Dispute(
                    index=final_index, chosen=seq if accepted else "",
                    candidates={k: len(v) for k, v in ins_views[gap].items()},
                    agreement=weight / total_weight,
                    resolution="vote" if accepted else "dropped-insertion",
                ))
        if gap == len(ref):
            break

        counter = char_votes[gap]
        views = char_views[gap]
        if not counter:
            counter[ref[gap]] = total_weight
            views[ref[gap]].add("page")
        ref_ch = ref[gap]
        top, top_weight = counter.most_common(1)[0]
        agreement = top_weight / total_weight
        agreements.append(max(agreement, counter[ref_ch] / total_weight))

        reliable_top = len(views[top] & RELIABLE)
        strong = (top != ref_ch
                  and top_weight > counter[ref_ch]
                  and reliable_top >= 1
                  and len(views[top]) >= min_votes)
        if strong and top != "":
            chosen = top
        elif top == "" and reliable_top >= 2 and top_weight > counter[ref_ch]:
            chosen = ""
        else:
            chosen = ref_ch

        if chosen:
            parts.append(chosen)
        if len(counter) > 1:
            disputes.append(Dispute(
                index=final_index, chosen=chosen,
                candidates={k: len(v) for k, v in views.items()
                            if k or len(v) >= min_votes},
                agreement=agreement,
            ))
        if chosen:
            final_index += 1

    text = "".join(parts)
    mean_agree = sum(agreements) / len(agreements) if agreements else 1.0
    return ColumnConsensus(text=text, agreement=mean_agree, views=len(votes),
                           disputes=disputes, candidate_chars=list(text))


def apply_choice(consensus: ColumnConsensus, dispute: Dispute,
                 chosen: str, evidence: str = "") -> str:
    """Replace (or delete) one disputed character in the consensus text."""
    text = consensus.text
    idx = dispute.index
    current = dispute.chosen
    if idx < 0 or idx > len(text):
        return text
    if current and idx < len(text) and text[idx] == current:
        text = text[:idx] + chosen + text[idx + 1:]
    elif not current and chosen:
        text = text[:idx] + chosen + text[idx:]
    dispute.chosen = chosen
    dispute.resolution = "verify" if evidence else dispute.resolution
    dispute.evidence = evidence
    return text
