# -*- coding: utf-8 -*-
"""judge.py —— 通用字级判断层（不依赖参考原文）。

证据（书无关）：
  1. 平台 OCR 的 top-N 候选与置信度（word.choices / word.scores）
  2. 字形模板投票（guji_ocr_app.verify.template_vote / _glyph_scores，三套字体）
可选：
  3. 参考原文对齐（reference.py，命中才用）

规则：
  · 模板明显偏向某候选，且该候选在平台候选里（分数/排名达标）→ 采纳
  · 复杂度过低（丢偏旁）→ 否决
  · 证据不足 → 弃权（abstain），不改，列入复核
默认只输出判断，不改数据。
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field, asdict
from functools import lru_cache

import cv2
import numpy as np

from guji_ocr_app import verify

TEMPLATE_MARGIN = 0.15       # 模板分差（均值）阈值
PLATFORM_MIN_SCORE = 0.15    # 候选在平台分布里的最低概率
PLATFORM_MAX_RANK = 2        # 且排名不超过第 2
CURRENT_MAX_SCORE = 0.15     # 当前字的模板分必须足够低（否则视为“字形已吻合”）


@lru_cache(maxsize=8192)
def _render_cached(ch: str, font: str):
    return verify._render_glyph(ch, font)


def glyph_scores(crop: np.ndarray, ch: str) -> list[float]:
    """三套字体的模板相似度（带渲染缓存）。"""
    scores = []
    a = cv2.GaussianBlur(crop, (5, 5), 0).astype(np.float32)
    for font in verify._GLYPH_FONTS:
        tmpl = _render_cached(ch, font)
        if tmpl is None:
            continue
        b = cv2.GaussianBlur(tmpl, (5, 5), 0).astype(np.float32)
        scores.append(float(cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)[0][0]))
    return scores


@dataclass
class Decision:
    li: int
    wi: int
    current: str
    chosen: str
    action: str                 # keep / change / abstain
    reason: str
    evidence: dict = field(default_factory=dict)


def crop_char(img_gray: np.ndarray, position, scale: float,
              pad_ratio: float = 0.10) -> np.ndarray | None:
    """按页面坐标从原图裁一个字，返回 64×64 归一化墨迹图。"""
    x0, y0, x1, y1 = [v * scale for v in position]
    w, h = max(1.0, x1 - x0), max(1.0, y1 - y0)
    px, py = int(w * pad_ratio), int(h * pad_ratio)
    a = img_gray
    rx0 = max(0, int(x0) - px); ry0 = max(0, int(y0) - py)
    rx1 = min(a.shape[1], int(x1) + px); ry1 = min(a.shape[0], int(y1) + py)
    crop = a[ry0:ry1, rx0:rx1]
    if crop.size == 0:
        return None
    ink = 255 - crop
    _, binary = cv2.threshold(ink, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ys, xs = np.where(binary > 0)
    if len(ys) < 8:
        return None
    binary = binary[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    return verify._norm_glyph(cv2.resize(binary, (64, 64), interpolation=cv2.INTER_AREA))


def _candidates(word: dict) -> list[tuple[str, float, int]]:
    """返回 [(char, score, rank), ...]：平台 top-N 候选。"""
    out = []
    choices = str(word.get("choices") or "")
    scores = word.get("scores") or []
    for i, ch in enumerate(choices[:10]):
        sc = float(scores[i]) if i < len(scores) else 0.0
        out.append((ch, sc, i + 1))
    cur = word.get("text") or ""
    if cur and all(c != cur for c, _, _ in out):
        out.append((cur, 1.0, 0))
    return out


def judge_word(img_gray, word, li: int, wi: int, scale: float,
               reference_char: str | None = None) -> Decision:
    current = word.get("text") or ""
    cands = _candidates(word)
    crop = crop_char(img_gray, word.get("position") or [0, 0, 0, 0], scale)
    if crop is None or not current:
        return Decision(li, wi, current, current, "abstain", "no_crop_or_text")

    # 模板分：每个候选取三字体均值
    scored = []
    for ch, sc, rank in cands:
        gs = glyph_scores(crop, ch)
        if gs:
            scored.append((ch, sum(gs) / len(gs), sc, rank))
    if not scored:
        return Decision(li, wi, current, current, "abstain", "no_glyph_scores")

    by_char = {c: (g, s, r) for c, g, s, r in scored}
    if current not in by_char:
        return Decision(li, wi, current, current, "abstain", "current_not_scored")
    cur_g = by_char[current][0]
    best = max(scored, key=lambda x: x[1])
    best_ch, best_g, best_s, best_rank = best
    ev = {"current_g": round(cur_g, 3), "best": best_ch, "best_g": round(best_g, 3),
          "best_score": round(best_s, 4), "best_rank": best_rank}

    if best_ch == current:
        return Decision(li, wi, current, current, "keep", "template_best_is_current", ev)

    margin = best_g - cur_g
    ev["margin"] = round(margin, 3)
    ref_ok = bool(reference_char and reference_char == best_ch)
    # 当前字形模板已足够吻合 → 不轻易改
    if cur_g >= CURRENT_MAX_SCORE and not ref_ok:
        return Decision(li, wi, current, current, "abstain", "current_glyph_ok", ev)
    # 平台证据：必须高概率且高排名
    platform_ok = best_rank == 0 or (best_s >= PLATFORM_MIN_SCORE and best_rank <= PLATFORM_MAX_RANK)
    if margin < TEMPLATE_MARGIN:
        return Decision(li, wi, current, current, "abstain", f"margin<{TEMPLATE_MARGIN}", ev)
    if not platform_ok and not ref_ok:
        return Decision(li, wi, current, current, "abstain", "glyph_only", ev)
    if verify.complexity_veto(current, best_ch) and not ref_ok:
        return Decision(li, wi, current, current, "abstain", "complexity_veto", ev)
    # 至少两票：模板 + (平台或参考)
    votes = 1 + (1 if platform_ok else 0) + (1 if ref_ok else 0)
    if votes < 2:
        return Decision(li, wi, current, current, "abstain", "single_vote", ev)
    ev["votes"] = votes
    return Decision(li, wi, current, best_ch, "change", "glyph+platform" if platform_ok else "glyph+ref", ev)


def judge_page(result: dict, img_gray: np.ndarray,
               reference_chars: dict | None = None) -> dict:
    page = result.get("page") or {}
    scale = img_gray.shape[1] / float(page.get("width") or 1)
    decisions = []
    for li, ln in enumerate(page.get("lines") or []):
        for wi, w in enumerate(ln.get("words") or []):
            ref = (reference_chars or {}).get((li, wi))
            decisions.append(judge_word(img_gray, w, li, wi, scale, ref))
    changes = [d for d in decisions if d.action == "change"]
    abstain = [d for d in decisions if d.action == "abstain"]
    return {
        "nWords": len(decisions),
        "nChanges": len(changes),
        "nAbstain": len(abstain),
        "changes": [asdict(d) for d in changes],
        "abstain": [asdict(d) for d in abstain],
        "decisions": [asdict(d) for d in decisions],
    }


def _line_column_text(line) -> str:
    return "".join(w.get("text") or "" for w in line.get("words") or [])


def rapidocr_votes(img_rgb: np.ndarray, result: dict, engine) -> dict:
    """每列旋转 90° 后用 RapidOCR 独立识别，再按列对齐回每个 word。"""
    page = result.get("page") or {}
    W = float(page.get("width") or 1)
    H = float(page.get("height") or 1)
    sx = img_rgb.shape[1] / W
    sy = img_rgb.shape[0] / H
    votes = {}
    for li, ln in enumerate(page.get("lines") or []):
        pos = ln.get("position") or [0, 0, 0, 0]
        x0, y0, x1, y1 = pos[0] * sx, pos[1] * sy, pos[2] * sx, pos[3] * sy
        pad = 6
        rx0 = max(0, int(x0) - pad); ry0 = max(0, int(y0) - pad)
        rx1 = min(img_rgb.shape[1], int(x1) + pad); ry1 = min(img_rgb.shape[0], int(y1) + pad)
        crop = img_rgb[ry0:ry1, rx0:rx1]
        if crop.size == 0:
            continue
        rot = np.rot90(crop, k=1)  # 竖列 -> 横排
        try:
            res, _ = engine(rot)
        except Exception:
            continue
        text = "".join(it[1] for it in res) if res else ""
        plat = _line_column_text(ln)
        if not text or not plat:
            continue
        sm = difflib.SequenceMatcher(None, plat, text, autojunk=False)
        for a, b, n in sm.get_matching_blocks():
            for k in range(n):
                votes[(li, a + k)] = text[b + k]
    return votes


def judge_page_models(result: dict, img_rgb: np.ndarray, engine,
                      reference_chars: dict | None = None) -> dict:
    """双模型判断：一致=keep；不一致=flag（不改）；无第二意见=abstain。"""
    page = result.get("page") or {}
    sx = img_rgb.shape[1] / float(page.get("width") or 1)
    rapid = rapidocr_votes(img_rgb, result, engine)
    img_gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    decisions = []
    for li, ln in enumerate(page.get("lines") or []):
        for wi, w in enumerate(ln.get("words") or []):
            cur = w.get("text") or ""
            if not cur:
                continue
            rap = rapid.get((li, wi))
            ref = (reference_chars or {}).get((li, wi))
            if rap is None:
                d = Decision(li, wi, cur, cur, "abstain", "no_second_model")
            elif rap == cur:
                d = Decision(li, wi, cur, cur, "keep", "two_models_agree")
            else:
                crop = crop_char(img_gray, w.get("position") or [0, 0, 0, 0], sx)
                gp = gr = None
                if crop is not None:
                    a = glyph_scores(crop, cur)
                    b = glyph_scores(crop, rap)
                    gp = round(sum(a) / len(a), 3) if a else None
                    gr = round(sum(b) / len(b), 3) if b else None
                ev = {"rapid": rap, "template_current": gp, "template_rapid": gr}
                if ref:
                    ev["ref"] = ref
                d = Decision(li, wi, cur, rap, "flag", "models_disagree", ev)
            decisions.append(d)
    return _summarize(decisions)


def _summarize(decisions) -> dict:
    changes = [d for d in decisions if d.action == "change"]
    flags = [d for d in decisions if d.action == "flag"]
    abstain = [d for d in decisions if d.action == "abstain"]
    return {"nWords": len(decisions), "nChanges": len(changes), "nFlags": len(flags),
            "nAbstain": len(abstain),
            "changes": [asdict(d) for d in changes],
            "flags": [asdict(d) for d in flags],
            "abstain": [asdict(d) for d in abstain],
            "decisions": [asdict(d) for d in decisions]}


REF_TEMPLATE_MARGIN = 0.15   # 参考提名后，模板至少要比原字高这么多才改


def judge_page_ref(result: dict, img_gray: np.ndarray,
                   ref_map: dict, ref_margin: float = REF_TEMPLATE_MARGIN) -> dict:
    """参考提名 + 模板裁决。

    规则：参考字与原字不同时，只有模板明显偏向参考字（margin≥阈值）且复杂度不降级才改；
    否则视为异体/证据不足，保留原字。
    """
    page = result.get("page") or {}
    scale = img_gray.shape[1] / float(page.get("width") or 1)
    decisions = []
    for li, ln in enumerate(page.get("lines") or []):
        for wi, w in enumerate(ln.get("words") or []):
            cur = w.get("text") or ""
            ref = (ref_map or {}).get((li, wi))
            if not cur:
                continue
            if not ref or ref == cur:
                d = Decision(li, wi, cur, cur, "keep", "ref_same_or_none")
            else:
                crop = crop_char(img_gray, w.get("position") or [0, 0, 0, 0], scale)
                gp = gr = None
                if crop is not None:
                    a = glyph_scores(crop, cur); b = glyph_scores(crop, ref)
                    gp = sum(a) / len(a) if a else None
                    gr = sum(b) / len(b) if b else None
                ev = {"ref": ref, "template_current": round(gp, 3) if gp is not None else None,
                      "template_ref": round(gr, 3) if gr is not None else None}
                if gp is None or gr is None:
                    d = Decision(li, wi, cur, ref, "flag", "ref_nominated_no_crop", ev)
                else:
                    margin = gr - gp
                    ev["margin"] = round(margin, 3)
                    if verify.complexity_veto(cur, ref):
                        d = Decision(li, wi, cur, ref, "keep", "complexity_veto", ev)
                    elif margin >= ref_margin:
                        d = Decision(li, wi, cur, ref, "change", "ref+template", ev)
                    else:
                        d = Decision(li, wi, cur, ref, "keep", "variant_or_weak", ev)
            decisions.append(d)
    return _summarize(decisions)


def _parse_bimai(raw: str) -> str:
    from guji_ocr_app.engine import clean_text, parse_single_column
    t = parse_single_column(raw or "")
    if t:
        return t
    m = re.search(r'"text"\s*:\s*"([^"]+)"', raw or "")
    if m:
        return clean_text(m.group(1))
    return clean_text(raw or "")


def bimai_votes(img_rgb: np.ndarray, result: dict, client) -> dict:
    """BiMai 逐列识别（竖排，不旋转），再按列对齐回每个 word。"""
    from guji_ocr_app.engine import COLUMN_PROMPT
    return _bimai_column_votes(img_rgb, result, client, COLUMN_PROMPT, hint=False)


def bimai_hint_votes(img_rgb: np.ndarray, result: dict, client) -> dict:
    """带平台文字提示的 BiMai 逐列核对（对齐更稳）。"""
    from guji_ocr_app.engine import COLUMN_HINT_PROMPT
    return _bimai_column_votes(img_rgb, result, client, COLUMN_HINT_PROMPT, hint=True)


def _bimai_column_votes(img_rgb, result, client, prompt, hint: bool) -> dict:
    page = result.get("page") or {}
    sx = img_rgb.shape[1] / float(page.get("width") or 1)
    sy = img_rgb.shape[0] / float(page.get("height") or 1)
    votes = {}
    for li, ln in enumerate(page.get("lines") or []):
        pos = ln.get("position") or [0, 0, 0, 0]
        x0, y0, x1, y1 = pos[0] * sx, pos[1] * sy, pos[2] * sx, pos[3] * sy
        pad = 6
        rx0 = max(0, int(x0) - pad); ry0 = max(0, int(y0) - pad)
        rx1 = min(img_rgb.shape[1], int(x1) + pad); ry1 = min(img_rgb.shape[0], int(y1) + pad)
        crop = img_rgb[ry0:ry1, rx0:rx1]
        if crop.size == 0:
            continue
        plat = _line_column_text(ln)
        try:
            raw = client.chat(prompt.format(line=plat) if hint else prompt, crop)
        except Exception:
            continue
        text = _parse_bimai(raw)
        if not text or not plat:
            continue
        # 始终用序列对齐，避免“同长度但整体错位”造成成片假分歧
        sm = difflib.SequenceMatcher(None, plat, text, autojunk=False)
        for tag, a0, a1, b0, b1 in sm.get_opcodes():
            if tag in ("equal", "replace") and (a1 - a0) == (b1 - b0):
                for k in range(a1 - a0):
                    votes[(li, a0 + k)] = text[b0 + k]
    return votes


def judge_page_bimai(result: dict, img_rgb: np.ndarray, client,
                     reference_chars: dict | None = None, hint: bool = False) -> dict:
    """平台 OCR + BiMai 双模型：一致=keep；不一致=flag（不改）；无票=abstain。"""
    page = result.get("page") or {}
    sx = img_rgb.shape[1] / float(page.get("width") or 1)
    bimai = bimai_hint_votes(img_rgb, result, client) if hint else bimai_votes(img_rgb, result, client)
    img_gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    decisions = []
    for li, ln in enumerate(page.get("lines") or []):
        for wi, w in enumerate(ln.get("words") or []):
            cur = w.get("text") or ""
            if not cur:
                continue
            bv = bimai.get((li, wi))
            ref = (reference_chars or {}).get((li, wi))
            if bv is None:
                d = Decision(li, wi, cur, cur, "abstain", "no_bimai_vote")
            elif bv == cur:
                d = Decision(li, wi, cur, cur, "keep", "two_models_agree")
            else:
                crop = crop_char(img_gray, w.get("position") or [0, 0, 0, 0], sx)
                gp = gb = None
                if crop is not None:
                    a = glyph_scores(crop, cur); b = glyph_scores(crop, bv)
                    gp = round(sum(a) / len(a), 3) if a else None
                    gb = round(sum(b) / len(b), 3) if b else None
                ev = {"bimai": bv, "template_current": gp, "template_bimai": gb}
                if ref:
                    ev["ref"] = ref
                d = Decision(li, wi, cur, bv, "flag", "models_disagree", ev)
            decisions.append(d)
    return _summarize(decisions)
