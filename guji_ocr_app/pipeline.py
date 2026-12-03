"""Recognition pipeline: enhance → layout → multi-view OCR → consensus → sparse verify."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .config import Config
from . import layout, normalize, preprocess
from .confusions import Confusions
from .consensus import (ColumnConsensus, Dispute, apply_choice,
                        consensus_column)
from .correct import proofread
from .engine import (OCRError, OpenAIVisionClient, TextLLMClient, clean_cjk,
                     clean_lines)
from .evaluate import alignment_ops, levenshtein
from .langmodel import CharLM
from .sources import SourceSuggestion, load_reference, source_constraints
from .adjudicate import (_glossary_candidates, adjudicate_consensus,
                         adjudicate_positions)
from .collate import (collate_page, dedupe, edits_from_source, lm_edits,
                      page_insertions, phrase_gap_edits, propose_edits)
from .translate import Translator, TranslationReport, load_glossary
from .verify import build_candidates, crop_window, verify_char


def _rapid_column_texts(img: np.ndarray,
                        cols: List[layout.Column]) -> Optional[List[str]]:
    """RapidOCR page boxes mapped to columns (rough text, used for boundaries)."""
    try:
        from rapidocr_onnxruntime import RapidOCR
    except Exception:
        return None
    try:
        engine = RapidOCR()
        res, _ = engine(img)
    except Exception:
        return None
    if not res:
        return None
    texts = [""] * len(cols)
    boxes = []
    for box, text, _score in res:
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        boxes.append((min(ys), min(xs), max(xs), text))
    boxes.sort()
    for _y0, x0, x1, text in boxes:
        best, best_overlap = -1, 0
        for j, col in enumerate(cols):
            overlap = max(0, min(x1, col.x1) - max(x0, col.x0))
            if overlap > best_overlap:
                best, best_overlap = j, overlap
        if best >= 0:
            texts[best] += text
    return texts if any(texts) else None


def _split_by_local_alignment(text: str,
                              local_columns: Optional[List[str]]
                              ) -> Optional[List[str]]:
    """Assign a flat VLM reading to columns using RapidOCR column boundaries."""
    if not local_columns or len(local_columns) < 2 or not any(local_columns):
        return None
    ref = "".join(local_columns)
    if not ref:
        return None
    starts, acc = [], 0
    for part in local_columns:
        starts.append(acc)
        acc += len(part)
    groups: List[List[str]] = [[] for _ in local_columns]
    col = 0
    for kind, i, j in alignment_ops(ref, text):
        if kind in ("eq", "sub"):
            for idx, start in enumerate(starts):
                if i >= start:
                    col = idx
            groups[col].append(text[j])
        elif kind == "ins":
            groups[col].append(text[j])
    if any(not g for g in groups):
        return None
    return ["".join(g) for g in groups]


def _rapid_column_lengths(img: np.ndarray,
                          cols: List[layout.Column]) -> Optional[List[int]]:
    """Cheap per-column character counts from RapidOCR for splitting a
    one-block VLM reading. Only lengths are used, not the characters."""
    try:
        from rapidocr_onnxruntime import RapidOCR
    except Exception:
        return None
    try:
        engine = RapidOCR()
        lengths: List[int] = []
        for col in cols:
            crop = layout.crop_column(img, col)
            res, _ = engine(crop)
            text = "".join(t for _, t, _ in res) if res else ""
            lengths.append(len(text))
    except Exception:
        return None
    nonzero = sorted(x for x in lengths if x > 0)
    if not nonzero:
        return None
    fill = nonzero[len(nonzero) // 2]
    return [x if x > 0 else fill for x in lengths]


def _split_proportional(text: str, lengths: Optional[List[int]],
                        n: int) -> List[str]:
    """Split a one-block page reading into n columns by expected lengths."""
    if not text or n <= 0:
        return []
    weights = lengths if lengths and len(lengths) == n and sum(lengths) > 0 \
        else [1] * n
    total = sum(weights)
    bounds = [0]
    acc = 0
    for w in weights:
        acc += w
        bounds.append(round(len(text) * acc / total))
    parts = [text[bounds[i]:bounds[i + 1]] for i in range(n)]
    return parts


@dataclass
class ViewText:
    name: str
    model: str
    lines: List[str]
    indices: List[int]
    kind: str = "page"

    def to_dict(self) -> dict:
        return {"name": self.name, "model": self.model, "kind": self.kind,
                "indices": self.indices, "lines": self.lines}


@dataclass
class PageResult:
    source: str
    width: int
    height: int
    text: str
    column_texts: List[str] = field(default_factory=list)
    column_boxes: List[dict] = field(default_factory=list)
    page_text: Optional[str] = None
    corrected_text: Optional[str] = None
    ocr_model: str = ""
    translation: Optional[str] = None
    translation_fluency: Optional[float] = None
    translation_estimated_accuracy: Optional[float] = None
    translation_suspects: List[dict] = field(default_factory=list)
    translation_model: str = ""
    views: List[dict] = field(default_factory=list)
    consensus: List[dict] = field(default_factory=list)
    verification: List[dict] = field(default_factory=list)
    collation: List[dict] = field(default_factory=list)
    source_suggestions: List[dict] = field(default_factory=list)
    view_errors: List[str] = field(default_factory=list)
    prev_tail: str = ""
    rechecked_text: Optional[str] = None
    recheck: List[dict] = field(default_factory=list)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)


class Recognizer:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.models = [m for m in (cfg.ocr_models or [cfg.ocr_model]) if m]
        self.clients: List[OpenAIVisionClient] = []
        self.second_client: Optional[OpenAIVisionClient] = None
        if cfg.ocr_engine in ("openai", "bimai", "ensemble"):
            if not cfg.ocr_base_url or not self.models:
                raise OCRError("视觉引擎需要配置 base_url 和 model（本地/自建服务）")
            max_tokens = (220 if cfg.ocr_engine in ("bimai", "ensemble")
                          else cfg.ocr_max_tokens)
            self.clients = [
                OpenAIVisionClient(
                    base_url=cfg.ocr_base_url, api_key=cfg.ocr_api_key,
                    model=model, temperature=cfg.ocr_temperature,
                    max_tokens=max_tokens, timeout=cfg.ocr_timeout,
                )
                for model in self.models
            ]
        if cfg.ocr_engine == "ensemble":
            if not cfg.ocr_second_base_url or not cfg.ocr_second_model:
                raise OCRError("ensemble 需要配置 second_base_url 和 second_model")
            key = cfg.ocr_api_key or ("ollama"
                                      if ("127.0.0.1" in cfg.ocr_second_base_url
                                          or "localhost" in cfg.ocr_second_base_url)
                                      else "")
            self.second_client = OpenAIVisionClient(
                base_url=cfg.ocr_second_base_url, api_key=key,
                model=cfg.ocr_second_model, temperature=0.0,
                max_tokens=cfg.ocr_max_tokens, timeout=cfg.ocr_timeout,
            )
        self.verifier = (OpenAIVisionClient(
            base_url=cfg.verify_base_url, api_key=cfg.verify_api_key,
            model=cfg.verify_model, temperature=0.0,
            max_tokens=max(512, cfg.verify_max_candidates * 40),
            timeout=cfg.verify_timeout,
        ) if cfg.verify_enabled and cfg.verify_engine == "openai" else None)
        self.adjudicator = (TextLLMClient(
            base_url=cfg.verify_base_url, api_key=cfg.verify_api_key,
            model=cfg.verify_model, temperature=0.0,
            max_tokens=1024, timeout=cfg.verify_timeout, json_mode=True,
        ) if cfg.verify_enabled and cfg.verify_engine == "deepseek" else None)
        self.corrector = (TextLLMClient(
            base_url=cfg.correct_base_url, api_key=cfg.correct_api_key,
            model=cfg.correct_model, temperature=cfg.correct_temperature,
            max_tokens=cfg.correct_max_tokens, timeout=cfg.correct_timeout,
        ) if cfg.correct_enabled else None)
        self.translator = (Translator(
            base_url=cfg.translate_base_url, api_key=cfg.translate_api_key,
            model=cfg.translate_model, temperature=cfg.translate_temperature,
            max_tokens=cfg.translate_max_tokens, timeout=cfg.translate_timeout,
            chunk_chars=cfg.translate_chunk_chars, json_mode=cfg.translate_json_mode,
            faithfulness=cfg.translate_faithfulness,
            glossary_path=cfg.translate_glossary or None,
            context_chars=cfg.translate_context_chars,
        ) if cfg.translate_enabled else None)
        self.confusions = Confusions()
        self.lm = CharLM.load(cfg.langmodel_cache) if cfg.langmodel_cache else None
        self.glossary = load_glossary(cfg.translate_glossary or None)
        self._cache: Dict[str, dict] = {}

    # ------------------------------------------------------------------ views
    def _page_views(self, enhanced: np.ndarray, n_cols: int,
                    prev_tail: str,
                    clients: Optional[List[OpenAIVisionClient]] = None
                    ) -> Tuple[List[ViewText], List[str]]:
        views: List[ViewText] = []
        errors: List[str] = []
        if clients is None:
            if "page" not in self.cfg.ocr_views:
                return views, errors
            clients = self.clients
        jobs = []
        for ci, client in enumerate(clients):
            for p in range(max(1, self.cfg.ocr_passes)):
                jobs.append((ci, client, p))
        with ThreadPoolExecutor(max_workers=self.cfg.ocr_max_workers) as ex:
            futs = {
                ex.submit(client.recognize_page, enhanced, n_cols, prev_tail):
                    (ci, p)
                for ci, client, p in jobs
            }
            for fut in as_completed(futs):
                ci, p = futs[fut]
                try:
                    lines = fut.result()
                except Exception as exc:
                    errors.append(f"page#{ci}.{p}: {exc}")
                    continue
                name = "page" if len(clients) == 1 else f"page:{clients[ci].model}"
                if len(lines) == n_cols:
                    views.append(ViewText(name, clients[ci].model, lines,
                                          list(range(n_cols)), "page"))
                elif lines:
                    # Model ignored the column contract and returned one
                    # block; keep it as a raw hypothesis to split later.
                    views.append(ViewText(name + "#raw", clients[ci].model, lines,
                                          [], "page-raw"))
                else:
                    errors.append(f"page#{ci}.{p}: 空输出")
        return views, errors

    def _second_views(self, enhanced: np.ndarray, cols: List[layout.Column],
                      n_cols: int, prev_tail: str,
                      page_ref: Optional[List[str]]) -> Tuple[List[ViewText], List[str]]:
        views: List[ViewText] = []
        errors: List[str] = []

        def neighbor(j: int) -> Tuple[str, str]:
            if not page_ref:
                return "", ""
            prev = page_ref[j - 1] if j > 0 else prev_tail
            nxt = page_ref[j + 1] if j + 1 < n_cols else ""
            return prev, nxt

        with ThreadPoolExecutor(max_workers=self.cfg.ocr_max_workers) as ex:
            futs: Dict = {}
            if "halves" in self.cfg.ocr_views and n_cols >= 4:
                mid = n_cols // 2
                for gi, (a, b) in enumerate(((0, mid), (mid, n_cols))):
                    client = self.clients[gi % len(self.clients)]
                    crop = layout.crop_columns(enhanced, cols[a:b])
                    futs[ex.submit(client.recognize_group, crop, b - a, a, b - 1)] = \
                        ("halves", client.model, (a, b, b - a))
            if "columns" in self.cfg.ocr_views:
                for j, col in enumerate(cols):
                    client = self.clients[j % len(self.clients)]
                    crop = layout.crop_column(enhanced, col)
                    prev, nxt = neighbor(j)
                    futs[ex.submit(
                        client.recognize_column, crop, None,
                        index=j, total=n_cols, prev=prev, next=nxt,
                        prev_page=prev_tail)] = ("column", client.model, (j, j, 1))
            for fut in as_completed(futs):
                kind, model, (a, b, size) = futs[fut]
                try:
                    result = fut.result()
                except Exception as exc:
                    errors.append(f"{kind}[{a}-{b}]: {exc}")
                    continue
                lines = [result] if kind == "column" else result
                if len(lines) != size:
                    errors.append(f"{kind}[{a}-{b}]: 返回 {len(lines)} 行，期望 {size}")
                    continue
                indices = list(range(a, b + 1))
                views.append(ViewText(kind, model, lines, indices, kind))
        return views, errors

    def _bimai_views(self, enhanced: np.ndarray,
                     cols: List[layout.Column]
                     ) -> Tuple[List[ViewText], List[str]]:
        """Column-by-column recognition with the BiMai cursive model."""
        views: List[ViewText] = []
        errors: List[str] = []
        if not self.clients:
            return views, ["BiMai 客户端未配置"]
        client = self.clients[0]
        for j, col in enumerate(cols):
            crop = layout.crop_column(enhanced, col)
            crop = preprocess.hd_resize(crop, self.cfg.bimai_long_side)
            try:
                text = client.recognize_bimai_column(
                    crop, self.cfg.bimai_prompt or None)
            except Exception as exc:
                errors.append(f"bimai[{j}]: {exc}")
                continue
            if text:
                views.append(ViewText("column", client.model, [text], [j],
                                      "column"))
        return views, errors

    def _materialize_page_views(self, page_views: List[ViewText],
                                enhanced: np.ndarray,
                                cols_scaled: List[layout.Column], n_cols: int,
                                second_views: Optional[List[ViewText]] = None
                                ) -> List[ViewText]:
        """Split one-block page readings into column lines."""
        second_views = second_views or []
        raw_pages = [v for v in page_views if v.kind == "page-raw"]
        page_views = [v for v in page_views if v.kind == "page"]
        if not raw_pages:
            return page_views
        lengths = None
        col_len = {v.indices[0]: len(v.lines[0])
                   for v in second_views
                   if v.kind == "column" and len(v.indices) == 1 and v.lines}
        if len(col_len) == n_cols:
            lengths = [col_len[i] for i in range(n_cols)]
        local_cols = None
        for rv in raw_pages:
            text = "".join(rv.lines)
            if local_cols is None:
                local_cols = _rapid_column_texts(enhanced, cols_scaled) or []
            parts = _split_by_local_alignment(text, local_cols)
            if parts is None:
                if lengths is None:
                    lengths = _rapid_column_lengths(enhanced, cols_scaled)
                parts = _split_proportional(text, lengths, n_cols)
            if parts and all(parts):
                page_views.append(ViewText(rv.name[:-4], rv.model, parts,
                                           list(range(n_cols)), "page"))
        return page_views

    def _views_to_columns(self, views: List[ViewText], n_cols: int) -> List[str]:
        cols = [""] * n_cols
        for view in views:
            for k, gi in enumerate(view.indices):
                if 0 <= gi < n_cols and k < len(view.lines):
                    cols[gi] = normalize.to_traditional(
                        clean_cjk(view.lines[k]))
        return cols

    def _ensemble_merge(self, primary: List[str], secondary: List[str]
                        ) -> Tuple[List[str], List[List[Dispute]],
                                   List[List[dict]]]:
        """Merge BiMai (primary) with Qwen (secondary) per column.

        Substitutions become adjudication disputes; secondary-only characters
        are candidates for insertion and are adjudicated separately."""
        merged: List[str] = []
        disputes: List[List[Dispute]] = []
        insertions: List[List[dict]] = []
        for a, b in zip(primary, secondary):
            a = clean_cjk(a)
            b = clean_cjk(b)
            if not a:
                merged.append(b)
                disputes.append([])
                insertions.append([])
                continue
            if not b:
                merged.append(a)
                disputes.append([])
                insertions.append([])
                continue
            out: List[str] = []
            ds: List[Dispute] = []
            ins: List[dict] = []
            for kind, i, j in alignment_ops(a, b):
                if kind == "eq":
                    out.append(a[i])
                elif kind == "sub":
                    # Keep the specialized model; substitutions are only
                    # changed later by proper-noun / variant evidence.
                    out.append(a[i])
                elif kind == "del":
                    out.append(a[i])
                else:                      # ins: secondary-only char
                    ins.append({"gap": len(out), "char": b[j]})
            merged.append("".join(out))
            disputes.append(ds)
            insertions.append(ins)
        return merged, disputes, insertions

    def _insertion_supported(self, text: str, gap: int, ch: str,
                             page_text: str = "",
                             page_pos: Optional[int] = None) -> bool:
        """True only if inserting ch makes an exact proper term.

        The window is taken from the *page* text, so a phrase may straddle
        a column boundary (e.g. 賦詩｜以弔)."""
        new = text[:gap] + ch + text[gap:]
        terms = (self.glossary or {}).get("proper", {})
        for term in terms:
            length = len(term)
            if length < 2:
                continue
            if page_text and page_pos is not None:
                page_new = (page_text[:page_pos] + ch
                            + page_text[page_pos:])
                lo = max(0, page_pos - length + 1)
                hi = min(page_pos, len(page_new) - length)
                if any(page_new[start:start + length] == term
                       for start in range(lo, hi + 1)):
                    return True
            lo = max(0, gap - length + 1)
            hi = min(gap, len(new) - length)
            for start in range(lo, hi + 1):
                if new[start:start + length] == term:
                    return True
        return False

    def _adjudicate_insertions(self, consensuses: List[ColumnConsensus],
                               insertion_lists: List[List[dict]]
                               ) -> List[dict]:
        """Ask the text model whether a secondary-only character should be
        inserted; avoids blindly trusting the other model's extra chars."""
        if self.adjudicator is None:
            return []
        system = "你是古籍校勘专家。只判断是否应插入一个字，只输出 JSON。"
        entries: List[dict] = []
        for j, items in enumerate(insertion_lists):
            if not items or j >= len(consensuses):
                continue
            shift = 0
            for item in sorted(items, key=lambda x: x["gap"]):
                text = consensuses[j].text
                gap = item["gap"] + shift
                ch = item["char"]
                if not (0 <= gap <= len(text)):
                    continue
                page_text = "".join(c.text for c in consensuses)
                page_pos = (sum(len(consensuses[k].text) for k in range(j))
                            + gap)
                before = page_text[max(0, page_pos - 10):page_pos]
                after = page_text[page_pos:page_pos + 10]
                cands = build_candidates(
                    "", [ch],
                    self.confusions.candidates(ch)
                    + _glossary_candidates(text, gap, self.glossary,
                                           self.confusions),
                    4)
                if not cands:
                    continue
                # Skip the LLM call unless some candidate can form a proper term.
                if not any(self._insertion_supported(text, gap, c,
                                                    page_text, page_pos)
                           for c in cands):
                    continue
                listing = "\n".join(f"{i + 1}. {c}"
                                    for i, c in enumerate(cands))
                user = (f'列文字（未插入）：「{text}」\n'
                        f'第 {gap} 字之后（前文「{before}」，后文「{after}」），'
                        f'另一个识别结果多出「{ch}」。\n'
                        f'候选：\n{listing}\n0. 不插入\n'
                        f'请根据上下文判断这里应插入哪个候选，或选 0。\n'
                        f'只输出 JSON：{{"insert": "字或0", "confidence": 0.0}}')
                data = None
                try:
                    data = json.loads(self.adjudicator.chat(system, user))
                except Exception:
                    # Offline fallback: an exact glossary phrase straddling
                    # the column boundary is already deterministic evidence.
                    supported = [c for c in cands
                                 if self._insertion_supported(
                                     text, gap, c, page_text, page_pos)]
                    if supported:
                        chosen = ch if ch in supported else supported[0]
                        consensuses[j].text = text[:gap] + chosen + text[gap:]
                        shift += 1
                        entries.append({
                            "line": j, "index": gap, "inserted": chosen,
                            "confidence": 0.8,
                            "resolution": "insertion-phrase"})
                    continue
                flag = data.get("insert", False)
                chosen = ""
                if isinstance(flag, bool):
                    chosen = ch if flag else ""
                else:
                    flag = str(flag).strip()
                    if flag and flag not in ("0", "false", "False", "不插入"):
                        chosen = flag[:1]
                        if chosen not in cands:
                            chosen = ""
                try:
                    conf = float(data.get("confidence", 0.5))
                except (TypeError, ValueError):
                    conf = 0.5
                if conf > 1:
                    conf /= 100.0
                if (chosen and conf >= 0.6
                        and self._insertion_supported(text, gap, chosen,
                                                      page_text, page_pos)):
                    consensuses[j].text = text[:gap] + chosen + text[gap:]
                    shift += 1
                    entries.append({"line": j, "index": gap,
                                    "inserted": chosen,
                                    "confidence": round(conf, 3),
                                    "resolution": "insertion"})
        return entries

    def _glossary_support(self, text: str, index: int, ch: str) -> float:
        """How much a candidate improves the best nearby glossary term."""
        score = 0.0
        terms = (self.glossary or {}).get("proper", {})
        for term in terms:
            length = len(term)
            if length < 2:
                continue
            lo = max(0, index - length + 1)
            hi = min(index, len(text) - length)
            for start in range(lo, hi + 1):
                k = index - start
                if not (0 <= k < length):
                    continue
                window = text[start:start + length]
                d0 = levenshtein(window, term)
                if d0 > 2:
                    continue
                mismatches = [p for p, (a, b) in enumerate(zip(window, term))
                              if a != b]
                shape_ok = all(
                    a == b or b in self.confusions.candidates(a)
                    for a, b in zip(window, term))
                related = (term[k] in self.confusions.candidates(window[k])
                           or window[k] in self.confusions.candidates(term[k]))
                if ch == term[k] and window[k] != term[k] and related:
                    if len(mismatches) == 1 and length >= 3:
                        score += 2.0
                    elif shape_ok:
                        score += 1.0
                new = window[:k] + ch + window[k + 1:]
                if (levenshtein(new, term) < d0
                        and ((len(mismatches) == 1 and length >= 3 and related)
                             or shape_ok)):
                    score += 1.0
        return score

    def _glossary_term_candidates(self, text: str, index: int) -> List[str]:
        """Characters from near-matching glossary terms at this position."""
        out: List[str] = []
        terms = (self.glossary or {}).get("proper", {})
        for term in terms:
            length = len(term)
            if length < 2:
                continue
            lo = max(0, index - length + 1)
            hi = min(index, len(text) - length)
            for start in range(lo, hi + 1):
                k = index - start
                window = text[start:start + length]
                d = levenshtein(window, term)
                if d == 0 or d > 2 or window[k] == term[k]:
                    continue
                mismatches = [p for p, (a, b) in enumerate(zip(window, term))
                              if a != b]
                shape_ok = all(
                    a == b or b in self.confusions.candidates(a)
                    for a, b in zip(window, term))
                related = (term[k] in self.confusions.candidates(window[k])
                           or window[k] in self.confusions.candidates(term[k]))
                if ((len(mismatches) == 1 and length >= 3 and related)
                        or shape_ok):
                    ch = term[k]
                    if ch not in out:
                        out.append(ch)
        return out

    def _resolve_ensemble_disputes(
            self, consensuses: List[ColumnConsensus]) -> List[dict]:
        """Conservative ensemble merge: keep BiMai unless proper-noun /
        variant evidence clearly supports another candidate. Runs over every
        position, so characters both models got wrong can still be fixed."""
        entries: List[dict] = []
        for j, cons in enumerate(consensuses):
            dispute_map = {
                d.index: d for d in cons.disputes
                if d.chosen and d.resolution != "source"
            }
            for i, current in enumerate(list(cons.text)):
                d = dispute_map.get(i)
                alts: List[str] = []
                if d is not None:
                    alts = [c for c in d.candidates if c and c != current]
                for ch in self._glossary_term_candidates(cons.text, i):
                    if ch != current and ch not in alts:
                        alts.append(ch)
                if not alts:
                    continue
                cur_norm = normalize.to_traditional(current)
                best = ""
                best_score = self._glossary_support(cons.text, i, current)
                best_reason = ""
                for ch in alts:
                    score = self._glossary_support(cons.text, i, ch)
                    reason = "glossary" if score > 0 else ""
                    if (cur_norm != current
                            and normalize.to_traditional(ch) == cur_norm):
                        score += 2.0
                        reason = "variant"
                    if score > best_score and score >= 1.0:
                        best, best_score, best_reason = ch, score, reason
                if not best:
                    continue
                if d is not None:
                    cons.text = apply_choice(cons, d, best,
                                             evidence=best_reason)
                    d.resolution = "evidence"
                else:
                    cons.text = cons.text[:i] + best + cons.text[i + 1:]
                entries.append({
                    "line": j, "index": i, "current": current,
                    "chosen": best, "candidates": alts,
                    "reason": best_reason,
                })
        return entries

    # -------------------------------------------------------------- consensus
    def _consensus(self, views: List[ViewText], n_cols: int
                   ) -> List[ColumnConsensus]:
        votes: List[List[Tuple[str, str]]] = [[] for _ in range(n_cols)]
        seen: List[set] = [set() for _ in range(n_cols)]
        for view in views:
            rank = (self.models.index(view.model)
                    if view.model in self.models else len(self.models))
            for k, gi in enumerate(view.indices):
                if not (0 <= gi < n_cols) or k >= len(view.lines):
                    continue
                text = normalize.to_traditional(view.lines[k])
                key = (view.kind, text)
                if text and key not in seen[gi]:
                    seen[gi].add(key)
                    votes[gi].append((view.name, text, view.kind, rank))
        return [consensus_column(v, self.cfg.consensus_min_votes)
                for v in votes]

    # ------------------------------------------------------------ verification
    def _verify(self, enhanced: np.ndarray, mask: np.ndarray,
                cols: List[layout.Column], consensuses: List[ColumnConsensus],
                suggestions: List[SourceSuggestion],
                crop_dir: Optional[Path], stem: str) -> List[dict]:
        if not consensuses:
            return []
        by_pos = {(s.line, s.offset): s for s in suggestions}
        for s in suggestions:
            if not (0 <= s.line < len(consensuses)) or not s.ref:
                continue
            cons = consensuses[s.line]
            if not (0 <= s.offset < len(cons.text)):
                continue
            if cons.text[s.offset] != s.ocr:
                continue
            dispute = next((d for d in cons.disputes if d.index == s.offset), None)
            if dispute is None:
                dispute = Dispute(index=s.offset, chosen=s.ocr,
                                  candidates={s.ocr: 1, s.ref: 1},
                                  agreement=0.5, resolution="source")
                cons.disputes.append(dispute)
            else:
                dispute.candidates[s.ref] = max(1, dispute.candidates.get(s.ref, 0))
            dispute.resolution = "source"

        if self.cfg.ocr_engine == "ensemble":
            return self._resolve_ensemble_disputes(consensuses)

        if self.adjudicator is not None:
            self._add_proactive_disputes(consensuses)
            try:
                return adjudicate_consensus(
                    self.adjudicator, consensuses, self.confusions,
                    self.glossary, suggestions, self.cfg.verify_max_per_page,
                    self.cfg.verify_confirm_passes)
            except Exception as exc:   # validation must never kill recognition
                return [{"error": f"DeepSeek 裁决失败: {exc}"}]
        if self.lm is not None and self.verifier is None:
            return self._lm_verify(consensuses)
        if self.verifier is None:
            return []

        jobs = []
        budget = max(0, self.cfg.verify_max_per_page)
        for j, cons in enumerate(consensuses):
            for d in cons.disputes:
                if budget <= 0:
                    break
                if d.resolution == "source" or not d.chosen:
                    continue
                voted = [c for c, _ in sorted(d.candidates.items(),
                                              key=lambda kv: -kv[1]) if c]
                extra: List[str] = []
                for c in voted + [d.chosen]:
                    extra.extend(self.confusions.candidates(c))
                s = by_pos.get((j, d.index))
                if s and s.ref:
                    extra.append(s.ref)
                cands = build_candidates(d.chosen, voted, extra,
                                         self.cfg.verify_max_candidates)
                if len(cands) < 2:
                    continue
                if self.lm:
                    cands = self.lm.rank(cons.text, d.index, cands)
                window = crop_window(enhanced, mask, cols[j], len(cons.text),
                                     d.index, self.cfg.verify_window)
                if window is None:
                    continue
                prev = consensuses[j - 1].text if j > 0 else ""
                nxt = consensuses[j + 1].text if j + 1 < len(consensuses) else ""
                jobs.append((j, d, window, cands, prev, nxt))
                budget -= 1

        results: List[dict] = []
        if not jobs:
            return results

        def run(job):
            j, d, window, cands, prev, nxt = job
            if crop_dir is not None:
                crop_dir.mkdir(parents=True, exist_ok=True)
                preprocess.save_image(
                    crop_dir / f"{stem}_l{j}_i{d.index}.png", window.image)
            return verify_char(self.verifier, window, consensuses[j].text,
                               d.index, d.chosen, cands, prev, nxt,
                               confirm_passes=self.cfg.verify_confirm_passes)

        with ThreadPoolExecutor(max_workers=self.cfg.verify_max_workers) as ex:
            futs = {ex.submit(run, job): job for job in jobs}
            for fut in as_completed(futs):
                j, d, _, cands, _, _ = futs[fut]
                try:
                    res = fut.result()
                except Exception as exc:
                    res = {"chosen": "", "raw": f"复核失败: {exc}",
                           "candidates": cands, "current": d.chosen,
                           "index": d.index, "window": []}
                chosen = res.get("chosen", "")
                if chosen and chosen != d.chosen:
                    consensuses[j].text = apply_choice(
                        consensuses[j], d, chosen, res.get("raw", ""))
                    d.resolution = "verify"
                elif chosen:
                    d.resolution = "verify-keep"
                results.append({"line": j, "index": d.index,
                                **{k: res.get(k) for k in
                                   ("current", "chosen", "candidates", "raw")}})
        results.sort(key=lambda r: (r["line"], r["index"]))
        return results

    def _add_proactive_disputes(
            self, consensuses: List[ColumnConsensus]) -> None:
        """With a single OCR view there are no disagreements; treat chars
        that have confusable/glossary alternatives as review candidates."""
        budget = max(0, self.cfg.verify_max_per_page)
        for cons in consensuses:
            existing = {d.index for d in cons.disputes}
            for i, ch in enumerate(cons.text):
                if budget <= 0:
                    return
                if i in existing:
                    continue
                # Adjacent confusable pair: per-position adjudication tends
                # to "fix" both into each other and swap them; leave to source.
                if (i + 1 < len(cons.text)
                        and cons.text[i + 1] in self.confusions.candidates(ch)):
                    continue
                extra = list(self.confusions.candidates(ch))
                extra.extend(_glossary_candidates(
                    cons.text, i, self.glossary, self.confusions))
                deduped: List[str] = []
                for c in extra:
                    if c != ch and c not in deduped:
                        deduped.append(c)
                if not deduped:
                    continue
                cons.disputes.append(Dispute(
                    index=i, chosen=ch,
                    candidates={ch: 1, **{c: 1 for c in deduped[:3]}},
                    agreement=0.5, resolution="proactive"))
                budget -= 1

    def _lm_verify(self, consensuses: List[ColumnConsensus]) -> List[dict]:
        """Offline fallback: only change a char when the char bigram LM is
        decisively happier and another view proposed the replacement."""
        results: List[dict] = []
        budget = max(0, self.cfg.verify_max_per_page)
        for j, cons in enumerate(consensuses):
            for d in cons.disputes:
                if budget <= 0:
                    break
                if not d.chosen or d.resolution == "source":
                    continue
                voted = [c for c, _ in sorted(d.candidates.items(),
                                              key=lambda kv: -kv[1]) if c]
                extra: List[str] = []
                for c in voted + [d.chosen]:
                    extra.extend(self.confusions.candidates(c))
                cands = build_candidates(d.chosen, voted, extra,
                                         self.cfg.verify_max_candidates)
                if len(cands) < 2:
                    continue
                ranked = self.lm.rank(cons.text, d.index, cands)
                top = ranked[0]
                if top != d.chosen:
                    margin = (self.lm.score(cons.text, d.index, top)
                              - self.lm.score(cons.text, d.index, d.chosen))
                    if margin >= 1.5:
                        cons.text = apply_choice(cons, d, top,
                                                 evidence=f"LM +{margin:.2f}")
                        d.resolution = "lm"
                        results.append({"line": j, "index": d.index,
                                        "current": d.chosen, "chosen": top,
                                        "candidates": cands,
                                        "applied": True})
                budget -= 1
        results.sort(key=lambda r: (r["line"], r["index"]))
        return results

    def _phrase_supported(self, columns: List[str], line: int, index: int,
                          ch: str) -> bool:
        """True if putting ``ch`` at this position completes a proper term."""
        page = "".join(columns)
        pos = sum(len(t) for t in columns[:line]) + index
        if not (0 <= pos < len(page)):
            return False
        new = page[:pos] + ch + page[pos + 1:]
        for term in (self.glossary or {}).get("proper", {}):
            length = len(term)
            if length < 2:
                continue
            lo = max(0, pos - length + 1)
            hi = min(pos, len(new) - length)
            if any(new[start:start + length] == term
                   for start in range(lo, hi + 1)):
                return True
        return False

    def _collate(self, enhanced: np.ndarray, cols_scaled: List[layout.Column],
                 consensuses: List[ColumnConsensus], reference: Optional[str],
                 page_sequences: List[str],
                 mask: np.ndarray) -> List[dict]:
        """Reference/text proposals → glyph verification → accept or abstain."""
        columns = [c.text for c in consensuses]
        edits = []

        if self.cfg.collate_text_proposals and self.adjudicator is not None:
            try:
                edits.extend(propose_edits(
                    self.adjudicator, columns, self.glossary,
                    max_edits=self.cfg.collate_max_edits))
            except Exception:
                pass

        if reference:
            suggestions = source_constraints(columns, reference)
            edits.extend(edits_from_source(
                suggestions, columns,
                min_confidence=self.cfg.collate_reference_min_confidence))

        if page_sequences:
            edits.extend(page_insertions(columns, page_sequences,
                                         min_context=4))
        edits.extend(phrase_gap_edits(columns, self.glossary,
                                      max_edits=self.cfg.collate_max_edits))

        if self.lm is not None:
            edits.extend(lm_edits(
                columns, self.lm, self.confusions, self.glossary,
                min_margin=self.cfg.collate_lm_margin,
                max_edits=self.cfg.collate_max_edits))

        edits = [e for e in dedupe(edits)
                 if e.op != "sub" or e.proposed != e.current]
        # A text model's unsupported guess must at least be shape-plausible
        # or complete a known term; otherwise it is only a paraphrase.
        edits = [e for e in edits
                 if not (e.evidence == "text" and e.op == "sub")
                 or self.confusions.related(e.current, e.proposed)
                 or self.confusions.related(e.proposed, e.current)
                 or self._phrase_supported(columns, e.line, e.index,
                                           e.proposed)]
        edits = edits[: max(1, self.cfg.collate_max_edits * 2)]
        if not edits:
            return []

        verifier = self.verifier or self.second_client
        if verifier is None and self.clients:
            verifier = self.clients[0]

        results = collate_page(
            columns, edits,
            verifier=verifier,
            column_img=enhanced, cols=cols_scaled,
            confusions=self.confusions, glossary=self.glossary,
            verify_window=self.cfg.verify_window,
            confirm_passes=self.cfg.collate_confirm_passes,
            require_glyph=self.cfg.collate_require_glyph,
            judge=self.adjudicator,
        )
        for cons, text in zip(consensuses, columns):
            cons.text = text
        return [r.to_dict() for r in results]

    # ---------------------------------------------------------------- main API
    def recognize_file(self, path: str | Path, *, page_pass: bool = True,
                       keep: Optional[Path] = None,
                       prev_tail: str = "",
                       crop_dir: Optional[Path] = None) -> PageResult:
        img = preprocess.load_image(path)
        h, w = img.shape[:2]
        base = preprocess.enhance(
            img, upscale=1.0, clahe=self.cfg.clahe,
            denoise=self.cfg.denoise, deskew=self.cfg.deskew,
        )
        scale = self.cfg.upscale if self.cfg.upscale > 1 else 1.0
        enhanced = (cv2.resize(base, None, fx=scale, fy=scale,
                               interpolation=cv2.INTER_CUBIC)
                    if scale > 1.0 else base)
        if self.cfg.superres_enabled and self.cfg.sr_model:
            try:
                enhanced = preprocess.superres(
                    enhanced, self.cfg.sr_model, self.cfg.sr_algo,
                    self.cfg.sr_scale)
                scale *= self.cfg.sr_scale
            except Exception as exc:
                errors.append(f"超分失败: {exc}")

        # Full-resolution image is used for column crops / char verification;
        # the page-level VLM gets a capped copy to stay CPU-friendly.
        page_img = enhanced
        if self.cfg.max_side and max(page_img.shape[:2]) > self.cfg.max_side:
            factor = self.cfg.max_side / max(page_img.shape[:2])
            page_img = cv2.resize(page_img, None, fx=factor, fy=factor,
                                  interpolation=cv2.INTER_AREA)
        if keep:
            keep.parent.mkdir(parents=True, exist_ok=True)
            preprocess.save_image(keep, page_img)

        gray = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY)
        cols = layout.detect_columns(gray, min_ratio=self.cfg.min_column_ratio)
        cols_scaled = [layout.Column(int(c.x0 * scale), int(c.x1 * scale),
                                     int(c.y0 * scale), int(c.y1 * scale))
                       for c in cols]
        n_cols = len(cols)
        boxes = [{"x0": c.x0, "x1": c.x1, "y0": c.y0, "y1": c.y1}
                 for c in cols_scaled] if n_cols >= 2 else []
        stem = Path(path).stem
        errors: List[str] = []

        if n_cols < 2:
            # Single-column or unsegmented page: keep the old whole-page path.
            lines: List[str] = []
            for _ in range(max(1, self.cfg.ocr_passes)):
                for client in self.clients:
                    try:
                        lines = client.recognize_page(page_img, None, prev_tail)
                    except Exception as exc:
                        errors.append(str(exc))
                    if lines:
                        break
                if lines:
                    break
            texts = normalize.normalize_lines(lines)
            result = PageResult(source=str(path), width=w, height=h,
                                text="\n".join(texts), column_texts=texts,
                                page_text="\n".join(lines) or None,
                                ocr_model=self.cfg.ocr_model,
                                view_errors=errors, prev_tail=prev_tail)
            return result

        consensuses = None
        insertion_lists = None
        if self.cfg.ocr_engine == "bimai":
            views, errs = self._bimai_views(enhanced, cols_scaled)
            errors.extend(errs)
            page_ref = None
        elif self.cfg.ocr_engine == "ensemble":
            bimai_views, errs = self._bimai_views(enhanced, cols_scaled)
            errors.extend(errs)
            qwen_views, errs = self._page_views(
                page_img, n_cols, prev_tail,
                clients=[self.second_client] if self.second_client else [])
            errors.extend(errs)
            qwen_views = self._materialize_page_views(
                qwen_views, enhanced, cols_scaled, n_cols, [])
            bimai_cols = self._views_to_columns(bimai_views, n_cols)
            qwen_cols = self._views_to_columns(qwen_views, n_cols)
            merged_texts, dispute_lists, insertion_lists = self._ensemble_merge(
                bimai_cols, qwen_cols)
            consensuses = []
            for j in range(n_cols):
                text = merged_texts[j]
                ds = dispute_lists[j]
                consensuses.append(ColumnConsensus(
                    text=text,
                    agreement=1.0 - len(ds) / max(1, len(text)),
                    views=2, disputes=ds))
            views = bimai_views + qwen_views
            page_ref = qwen_views[0].lines if qwen_views else None
        else:
            if page_pass and "page" in self.cfg.ocr_views:
                page_views, errs = self._page_views(page_img, n_cols, prev_tail)
            else:
                page_views, errs = [], []
            errors.extend(errs)

            second_views, errs = self._second_views(enhanced, cols_scaled, n_cols,
                                                    prev_tail, None)
            errors.extend(errs)
            page_views = self._materialize_page_views(
                page_views, enhanced, cols_scaled, n_cols, second_views)
            page_ref = page_views[0].lines if page_views else None
            views = page_views + second_views

        if not views:
            raise OCRError("所有视角识别均失败: " + "; ".join(errors[:5]))
        if consensuses is None:
            consensuses = self._consensus(views, n_cols)

        suggestions: List[SourceSuggestion] = []
        reference = load_reference(self.cfg.source_dir, stem)
        if reference:
            suggestions = source_constraints(
                [c.text for c in consensuses], reference)
            if self.cfg.source_auto_apply:
                for s in suggestions:
                    if not (s.confidence >= 0.8 and s.ref and s.ocr):
                        continue
                    cons = consensuses[s.line]
                    if 0 <= s.offset < len(cons.text):
                        cons.text = (cons.text[:s.offset] + s.ref
                                     + cons.text[s.offset + 1:])
                        for d in cons.disputes:
                            if d.index == s.offset:
                                d.resolution = "source"
                                d.chosen = s.ref

        mask = layout._ink_mask(cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY))
        verification = self._verify(enhanced, mask, cols_scaled, consensuses,
                                    suggestions, crop_dir, stem)
        if insertion_lists:
            verification.extend(self._adjudicate_insertions(
                consensuses, insertion_lists))

        collation: List[dict] = []
        if self.cfg.collate_enabled:
            page_sequences = ["".join(v.lines) for v in views
                              if v.kind in ("page", "halves")]
            collation = self._collate(enhanced, cols_scaled, consensuses,
                                      reference, page_sequences, mask)
            verification.extend(
                {**item, "resolution": "collate"} for item in collation
                if item.get("applied"))

        column_texts = [c.text for c in consensuses]
        if self.cfg.normalize_traditional:
            column_texts = normalize.normalize_lines(column_texts)
            for cons, text in zip(consensuses, column_texts):
                cons.text = text
        result = PageResult(
            source=str(path), width=w, height=h,
            text="\n".join(column_texts), column_texts=column_texts,
            column_boxes=boxes,
            page_text="\n".join(page_ref) if page_ref else None,
            ocr_model=self.cfg.ocr_model,
            views=[v.to_dict() for v in views],
            consensus=[c.to_dict() for c in consensuses],
            verification=verification,
            collation=collation,
            source_suggestions=[s.to_dict() for s in suggestions],
            view_errors=errors, prev_tail=prev_tail,
        )
        self._cache[str(path)] = {
            "enhanced": enhanced, "mask": mask, "cols": cols_scaled,
            "n_cols": n_cols,
        }
        return result

    # ------------------------------------------------------------------ others
    def proofread(self, result: PageResult) -> str:
        if not self.corrector:
            return result.text
        corrected = proofread(self.corrector, result.text)
        new_lines = clean_lines(corrected)
        old_lines = result.text.splitlines()
        merged = []
        for i, old in enumerate(old_lines):
            new = new_lines[i] if i < len(new_lines) else old
            merged.append(new if len(new) == len(old) else old)
        result.corrected_text = "\n".join(merged)
        return result.corrected_text

    def recheck_suspects(self, result: PageResult,
                         report: TranslationReport) -> List[dict]:
        """Re-check translation-flagged characters against the page image."""
        if not report.suspects:
            return []
        lines = list(result.column_texts)
        if self.adjudicator is not None:
            positions = []
            for s in report.suspects:
                if not s.anchored or s.line is None or not s.suggestion:
                    continue
                if len(s.suggestion) != len(s.wrong):
                    continue
                for k, (a, b) in enumerate(zip(s.wrong, s.suggestion)):
                    if a == b:
                        continue
                    line = s.line
                    idx = (s.line_offset or 0) + k
                    if not (0 <= line < len(lines) and 0 <= idx < len(lines[line])):
                        continue
                    current = lines[line][idx]
                    # Only act on shape-plausible suggestions: the
                    # translation model's semantic guesses must not edit text.
                    if not (b in self.confusions.candidates(current)
                            or current in self.confusions.candidates(b)):
                        continue
                    positions.append({
                        "line": line, "index": idx, "voted": [b],
                        "extra": (self.confusions.candidates(current)
                                  + self.confusions.candidates(b)),
                    })
            if not positions:
                return []
            try:
                entries = adjudicate_positions(
                    self.adjudicator, lines, positions, self.confusions,
                    self.glossary, confirm_passes=self.cfg.verify_confirm_passes,
                    threshold=0.7)
            except Exception:
                return []
            result.recheck = entries
            result.rechecked_text = ("\n".join(lines)
                                     if any(e["applied"] for e in entries)
                                     else None)
            return entries

        cache = self._cache.get(result.source)
        if not self.verifier or not cache:
            return []
        enhanced = cache["enhanced"]
        mask = cache["mask"]
        cols = cache["cols"]
        lines = list(result.column_texts)
        entries: List[dict] = []
        jobs = []
        seen = set()

        for s in report.suspects:
            if not s.anchored or s.line is None or not s.suggestion:
                continue
            if len(s.suggestion) != len(s.wrong):
                continue
            for k, (a, b) in enumerate(zip(s.wrong, s.suggestion)):
                if a == b:
                    continue
                line = s.line
                idx = (s.line_offset or 0) + k
                if not (0 <= line < len(cols) and 0 <= idx < len(lines[line])):
                    continue
                if (line, idx) in seen:
                    continue
                seen.add((line, idx))
                current = lines[line][idx]
                extra = (self.confusions.candidates(current)
                         + self.confusions.candidates(b))
                cands = build_candidates(current, [b], extra,
                                         self.cfg.verify_max_candidates)
                if len(cands) < 2:
                    continue
                if self.lm:
                    cands = self.lm.rank(lines[line], idx, cands)
                window = crop_window(enhanced, mask, cols[line],
                                     len(lines[line]), idx,
                                     self.cfg.verify_window)
                if window is None:
                    continue
                prev = lines[line - 1] if line > 0 else ""
                nxt = lines[line + 1] if line + 1 < len(lines) else ""
                jobs.append((line, idx, window, cands, current, prev, nxt))

        if not jobs:
            return entries

        def run(job):
            line, idx, window, cands, current, prev, nxt = job
            return verify_char(self.verifier, window, lines[line], idx,
                               current, cands, prev, nxt,
                               confirm_passes=self.cfg.verify_confirm_passes)

        with ThreadPoolExecutor(max_workers=self.cfg.verify_max_workers) as ex:
            futs = {ex.submit(run, job): job for job in jobs}
            for fut in as_completed(futs):
                line, idx, _, cands, current, _, _ = futs[fut]
                try:
                    res = fut.result()
                except Exception as exc:
                    res = {"chosen": "", "raw": f"复核失败: {exc}",
                           "candidates": cands, "current": current,
                           "index": idx, "window": []}
                chosen = res.get("chosen", "")
                if chosen and chosen != current and idx < len(lines[line]):
                    lines[line] = lines[line][:idx] + chosen + lines[line][idx + 1:]
                entries.append({"line": line, "index": idx,
                                "current": current, "chosen": chosen,
                                "candidates": cands, "raw": res.get("raw", "")})

        entries.sort(key=lambda e: (e["line"], e["index"]))
        result.recheck = entries
        changed = any(e["chosen"] and e["chosen"] != e["current"] for e in entries)
        result.rechecked_text = "\n".join(lines) if changed else None
        return entries

    def translate(self, result: PageResult,
                  source: str = "raw") -> TranslationReport:
        """Translation annotates the OCR text; it never edits it."""
        if not self.translator:
            raise OCRError("翻译未启用（config translate.enabled 或 --translate）")
        if source == "verified" and result.rechecked_text:
            text = result.rechecked_text
        elif source == "corrected" and result.corrected_text:
            text = result.corrected_text
        else:
            text = result.text
        return self.translator.translate_lines(text.splitlines())
