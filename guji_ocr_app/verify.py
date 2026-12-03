"""Sparse character-level verification.

Instead of asking the vision model to transcribe a whole page again (which
invites it to "smooth over" hard characters), crop a small high-resolution
window around one disputed character and ask a closed multiple-choice
question. This is cheap and keeps the model anchored to the actual glyph.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .layout import Column
from .normalize import to_traditional

_CACHE_DIR = Path(__file__).resolve().parent.parent / ".tools" / "verify_cache"
_CACHE_VERSION = 1


def _cache_key(window: "CharWindow", column_text: str, index: int,
               candidates: List[str], passes: int) -> str:
    h = hashlib.md5()
    h.update(_CACHE_VERSION.to_bytes(2, "little"))
    h.update(window.image.tobytes())
    h.update(f"|{column_text}|{index}|{','.join(candidates)}|{passes}"
             .encode("utf-8"))
    return h.hexdigest()


def _cache_read(key: str) -> Optional[dict]:
    path = _CACHE_DIR / f"{key}.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _cache_write(key: str, payload: dict) -> None:
    try:
        _CACHE_DIR.mkdir(parents=True, exist_ok=True)
        (_CACHE_DIR / f"{key}.json").write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass


SYSTEM = "你是古籍行草字校勘专家。只输出选项序号和字，不解释。"

PROMPT = """图中是一列竖排古籍文字的一段（从上到下），红框标出其中一个字。
整列文字（可能有个别误字，仅供参考）：「{column}」，红框是第 {index} 字。
相邻列参考：右列末「{prev}」，左列首「{next}」。

候选：
{candidates}

请只看红框内实际字形，结合上下文，从候选里选一个最可能的。
只输出「序号 字」（例如「2 凡」）；确实无法判断时输出「0 不确定」。"""


@dataclass
class CharWindow:
    image: np.ndarray
    start: int          # index of first character in the crop
    end: int            # index of last character in the crop
    target: int         # index of the boxed character inside the crop
    box: Tuple[int, int, int, int]   # x0, y0, x1, y1 in crop coordinates


def char_bands(mask: np.ndarray, col: Column, n_chars: int,
               scale: float = 1.0) -> List[Tuple[int, int]]:
    """Estimate per-character vertical bands inside one column."""
    if n_chars <= 0:
        return []
    h, w = mask.shape[:2]
    x0 = max(0, min(w - 1, int(col.x0)))
    x1 = max(x0 + 1, min(w, int(col.x1)))
    y0 = max(0, min(h - 1, int(col.y0)))
    y1 = max(y0 + 1, min(h, int(col.y1)))

    profile = (mask[y0:y1, x0:x1] > 0).sum(axis=1).astype(np.float32)
    if profile.size == 0:
        pitch = max(1.0, (y1 - y0) / n_chars)
        return [(int(y0 + i * pitch), int(y0 + (i + 1) * pitch))
                for i in range(n_chars)]

    # Keep the largest text-like ink block: page margins carry specks and
    # rules that would otherwise shift every character band upward.
    threshold = max(3.0, (x1 - x0) * 0.04)
    above = profile > threshold
    gap_tol = max(6, int((y1 - y0) * 0.03))
    runs = []
    start = last = None
    for i, flag in enumerate(above):
        if flag:
            if start is None:
                start = i
            last = i
        elif start is not None and i - last > gap_tol:
            runs.append((start, last + 1))
            start = None
    if start is not None:
        runs.append((start, last + 1))
    if runs:
        by0, by1 = max(runs, key=lambda r: profile[r[0]:r[1]].sum())
        if by1 - by0 >= (y1 - y0) * 0.35:
            y0, y1 = y0 + by0, y0 + by1
            profile = profile[by0:by1]

    pitch = (y1 - y0) / n_chars
    if pitch < 4:
        return [(int(y0 / scale + i * pitch), int((y0 + (i + 1) * pitch) / scale))
                for i in range(n_chars)]

    smooth = profile if profile.size < 3 else np.convolve(
        profile, np.ones(5, np.float32) / 5, mode="same")
    cuts = _dp_cuts(smooth, n_chars, pitch)
    boundaries = [y0] + [y0 + c for c in cuts] + [y1]

    bands = []
    for a, b in zip(boundaries, boundaries[1:]):
        if b <= a:
            b = a + 1
        bands.append((int(a / scale), int(b / scale)))
    return bands


def _dp_cuts(profile: np.ndarray, n_chars: int, pitch: float) -> List[int]:
    """Place n_chars-1 cut points at ink valleys via dynamic programming.

    Each character band must be 0.45–1.9 pitch tall; among all such
    partitions pick the one whose cuts cross the least ink. This survives
    cursive glyphs that touch, where a fixed grid drifts.
    """
    height = len(profile)
    n_cuts = n_chars - 1
    if n_cuts <= 0 or height < 3:
        return []
    min_h = max(2, int(pitch * 0.45))
    max_h = max(min_h + 1, int(pitch * 1.9))

    from collections import deque

    inf = float("inf")
    cost = profile.astype(np.float64)
    prev = [inf] * (height + 1)
    prev[0] = 0.0
    parents: List[List[int]] = []
    for i in range(1, n_cuts + 1):
        cur = [inf] * (height + 1)
        parent = [-1] * (height + 1)
        dq = deque()
        for y in range(1, height):
            add = y - min_h
            if add >= 0:
                while dq and prev[dq[-1]] >= prev[add]:
                    dq.pop()
                dq.append(add)
            low = y - max_h
            while dq and dq[0] < low:
                dq.popleft()
            if dq and prev[dq[0]] < inf:
                cur[y] = prev[dq[0]] + cost[y]
                parent[y] = dq[0]
        parents.append(parent)
        prev = cur

    best_y, best = -1, inf
    for y in range(1, height):
        if prev[y] == inf:
            continue
        if height - y < min_h or height - y > max_h:
            continue
        if prev[y] < best:
            best, best_y = prev[y], y
    if best_y < 0:
        return [int(round(i * height / n_chars)) for i in range(1, n_chars)]

    cuts = [best_y]
    for i in range(n_cuts - 1, 0, -1):
        cuts.append(parents[i][cuts[-1]])
    cuts.reverse()
    return cuts


def crop_window(img: np.ndarray, mask: np.ndarray, col: Column,
                n_chars: int, index: int, window: int = 2,
                scale: float = 1.0) -> Optional[CharWindow]:
    """Crop ``index`` ± ``window`` characters with a red box on the target."""
    if n_chars <= 0:
        return None
    index = max(0, min(n_chars - 1, index))
    bands = char_bands(mask, col, n_chars, scale)
    if not bands:
        return None

    start = max(0, index - max(1, window))
    end = min(n_chars - 1, index + max(1, window))
    h, w = img.shape[:2]
    ty0, ty1 = bands[index]
    pitch = max(4, (bands[end][1] - bands[start][0]) // max(1, end - start + 1))
    pad_y = int(pitch * 0.15)
    y0 = max(0, bands[start][0] - pad_y)
    y1 = min(h, bands[end][1] + pad_y)
    x_pad = int(col.width * 0.3)
    x0 = max(0, col.x0 - x_pad)
    x1 = min(w, col.x1 + x_pad)

    crop = img[y0:y1, x0:x1].copy()
    bx0 = max(0, col.x0 - x0)
    bx1 = min(crop.shape[1], col.x1 - x0)
    by0 = max(0, ty0 - y0)
    by1 = min(crop.shape[0], ty1 - y0)
    thickness = max(2, int(round((x1 - x0) * 0.012)))
    cv2.rectangle(crop, (bx0, by0), (bx1, by1), (0, 0, 255), thickness)
    return CharWindow(crop, start, end, index - start,
                      (bx0, by0, bx1, by1))


_GLYPH_FONTS = (
    "C:/Windows/Fonts/simkai.ttf",
    "C:/Windows/Fonts/simfang.ttf",
    "C:/Windows/Fonts/simsun.ttc",
)


def _norm_glyph(arr: np.ndarray) -> np.ndarray:
    arr = arr.astype(np.float32)
    lo, hi = float(arr.min()), float(arr.max())
    arr = (arr - lo) / (hi - lo + 1e-6)
    return (arr * 255).astype(np.uint8)


def char_crop(img: np.ndarray, mask: np.ndarray, col: Column,
              n_chars: int, index: int, pad: float = 0.12
              ) -> Optional[np.ndarray]:
    """Ink-only 64×64 glyph crop, used for font-template comparison."""
    bands = char_bands(mask, col, n_chars)
    if not bands or not (0 <= index < len(bands)):
        return None
    y0, y1 = bands[index]
    h = max(1, y1 - y0)
    y0 = max(0, y0 - int(h * pad))
    y1 = min(img.shape[0], y1 + int(h * pad))
    x0 = max(0, col.x0 - 3)
    x1 = min(img.shape[1], col.x1 + 3)
    gray = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    ink = 255 - gray
    _, binary = cv2.threshold(ink, 0, 255,
                              cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ys, xs = np.where(binary > 0)
    if len(ys) == 0:
        return None
    binary = binary[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    return _norm_glyph(cv2.resize(binary, (64, 64),
                                  interpolation=cv2.INTER_AREA))


def _render_glyph(ch: str, font_path: str) -> Optional[np.ndarray]:
    try:
        from PIL import Image, ImageDraw, ImageFont
        font = ImageFont.truetype(font_path, 160)
        im = Image.new("L", (200, 200), 0)
        ImageDraw.Draw(im).text((20, 10), ch, fill=255, font=font)
        arr = np.array(im)
        ys, xs = np.where(arr > 0)
        if len(ys) == 0:
            return None
        arr = arr[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        return _norm_glyph(cv2.resize(arr, (64, 64),
                                      interpolation=cv2.INTER_AREA))
    except Exception:
        return None


def _glyph_scores(crop: np.ndarray, ch: str) -> List[float]:
    scores: List[float] = []
    for font in _GLYPH_FONTS:
        tmpl = _render_glyph(ch, font)
        if tmpl is None:
            continue
        a = cv2.GaussianBlur(crop, (5, 5), 0).astype(np.float32)
        b = cv2.GaussianBlur(tmpl, (5, 5), 0).astype(np.float32)
        scores.append(float(cv2.matchTemplate(
            a, b, cv2.TM_CCOEFF_NORMED)[0][0]))
    return scores


def _glyph_ink(ch: str) -> float:
    inks: List[float] = []
    for font in _GLYPH_FONTS:
        tmpl = _render_glyph(ch, font)
        if tmpl is not None:
            inks.append(float((tmpl > 96).sum()))
    return sum(inks) / len(inks) if inks else 0.0


def complexity_veto(current: str, proposed: str,
                    ratio: float = 0.72) -> bool:
    """Reject a change to a much simpler glyph (a dropped radical).

    OCR models occasionally drop a radical (諷→風). An n-gram model will
    happily endorse the simpler reading, so the glyph complexity itself has
    to veto it unless a reference edition says otherwise.
    """
    if not current or not proposed:
        return False
    cur_ink = _glyph_ink(current)
    new_ink = _glyph_ink(proposed)
    return bool(cur_ink and new_ink and new_ink < cur_ink * ratio)


def template_vote(crop: np.ndarray, current: str, proposed: str) -> int:
    """+1 when the ink looks more like the proposal than the OCR char.

    Handwriting against printed fonts gives low absolute scores, so only the
    per-font winner is used. Two of three fonts must agree.
    """
    if crop is None or not current or not proposed:
        return 0
    cur = _glyph_scores(crop, current)
    new = _glyph_scores(crop, proposed)
    if not cur or not new:
        return 0
    wins = sum(1 for a, b in zip(cur, new) if b > a)
    losses = sum(1 for a, b in zip(cur, new) if a > b)
    if wins >= 2 and wins > losses:
        return 1
    if losses >= 2 and losses > wins:
        return -1
    return 0


def build_candidates(current: str, voted: List[str], extra: List[str],
                     max_candidates: int = 4) -> List[str]:
    out: List[str] = []
    seen = set()

    def add(ch: str) -> None:
        ch = to_traditional((ch or "").strip()[:1])
        key = to_traditional(ch)
        if ch and ch != "□" and key not in seen:
            seen.add(key)
            out.append(ch)

    add(current)
    for ch in voted:
        add(ch)
    for ch in extra:
        add(ch)
    return out[:max(0, max_candidates)]


def parse_choice(text: str, candidates: List[str]) -> Tuple[str, str]:
    """Return (chosen_char, raw) where chosen is "" when undecided."""
    raw = (text or "").strip()
    if not raw or not candidates:
        return "", raw
    m = re.search(r"(?<!\d)([0-9])(?!\d)", raw)
    if m:
        n = int(m.group(1))
        if n == 0:
            return "", raw
        if 1 <= n <= len(candidates):
            return candidates[n - 1], raw
    hits = [c for c in candidates if c in raw]
    if len(hits) == 1:
        return hits[0], raw
    return "", raw


def _order(candidates: List[str], seed: str) -> List[str]:
    return sorted(candidates,
                  key=lambda c: hashlib.md5(f"{seed}:{c}".encode()).hexdigest())


def verify_char(client, window: CharWindow, column_text: str, index: int,
                current: str, candidates: List[str],
                prev_text: str = "", next_text: str = "",
                confirm_passes: int = 2) -> Dict:
    """Ask a closed multiple-choice question, optionally twice.

    The current OCR character is never revealed in the prompt: anchoring the
    model to it made it rationalize the wrong glyph. Two passes with
    different option orders must agree before a change is accepted.
    """
    key = _cache_key(window, column_text, index, sorted(candidates),
                     confirm_passes)
    cached = _cache_read(key)
    if cached is not None:
        cached["cached"] = True
        return cached
    choices: List[str] = []
    raws: List[str] = []
    # Hide the OCR character at the target: showing it anchors a small VLM
    # to the wrong glyph and turns the "independent" check into a rubber stamp.
    hint = (column_text[:index] + "□" + column_text[index + 1:]
            if 0 <= index < len(column_text) else column_text)
    for p in range(max(1, confirm_passes)):
        ordered = _order(candidates, f"{index}:{p}")
        listing = "\n".join(f"{i + 1}. {c}" for i, c in enumerate(ordered))
        prompt = PROMPT.format(column=hint, index=index + 1,
                               candidates=listing,
                               prev=(prev_text or "")[-10:] or "（无）",
                               next=(next_text or "")[:10] or "（无）")
        raw = client.chat(prompt, window.image, system=SYSTEM)
        chosen, raw = parse_choice(raw, ordered)
        choices.append(chosen)
        raws.append(raw)
    chosen = choices[0] if choices and all(c == choices[0] for c in choices) else ""
    payload = {
        "chosen": chosen,
        "choices": choices,
        "raw": " ｜ ".join(raws),
        "candidates": candidates,
        "current": current,
        "index": index,
        "window": [window.start, window.end],
    }
    _cache_write(key, payload)
    return payload
