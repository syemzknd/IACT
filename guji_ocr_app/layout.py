"""Layout analysis: locate vertical text columns on a page scan."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import cv2
import numpy as np


@dataclass
class Column:
    x0: int
    x1: int
    y0: int
    y1: int

    @property
    def width(self) -> int:
        return self.x1 - self.x0


def _ink_mask(gray: np.ndarray) -> np.ndarray:
    """Adaptive-threshold ink mask on an illumination-normalized page."""
    # Estimate paper background (large morphological close) and divide it
    # out: suppresses shadow gradients without losing faint strokes.
    bg = cv2.morphologyEx(
        gray, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)),
    )
    norm = cv2.divide(gray, bg, scale=255)
    norm = np.clip(norm, 0, 255).astype(np.uint8)

    binary = cv2.adaptiveThreshold(
        norm, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 31, 12,
    )
    h, w = gray.shape[:2]
    # Remove long straight rules (page frame and column separators).
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(30, h // 12)))
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(30, w // 12), 1))
    rules = cv2.bitwise_or(
        cv2.morphologyEx(binary, cv2.MORPH_OPEN, v_kernel),
        cv2.morphologyEx(binary, cv2.MORPH_OPEN, h_kernel),
    )
    rules = cv2.dilate(rules, np.ones((3, 3), np.uint8), iterations=1)
    return cv2.subtract(binary, rules)


def detect_columns(gray: np.ndarray, min_ratio: float = 0.35) -> List[Column]:
    """Return text columns ordered right-to-left.

    Uses a smoothed vertical ink projection: contiguous ink bands become
    columns; narrow bands (page noise, stray strokes) are dropped.
    """
    mask = _ink_mask(gray)
    ink = (mask > 0).astype(np.float32)
    proj = ink.sum(axis=0)
    if proj.max() <= 0:
        return []

    # Suppress the outer 2% (scan edge / shadow).
    w = len(proj)
    edge = max(2, int(w * 0.02))
    proj = proj.copy()
    proj[:edge] = 0
    proj[-edge:] = 0

    # Smooth with a window ~1/40 of the page width.
    win = max(5, int(w / 40) | 1)
    kernel = np.ones(win, np.float32) / win
    smooth = np.convolve(proj, kernel, mode="same")

    # Rows actually occupied by text (ignore top/bottom margins' noise).
    row_ink = ink.sum(axis=1)
    occupied = np.where(row_ink > row_ink.max() * 0.05)[0]
    if len(occupied) == 0:
        return []
    y0, y1 = int(occupied.min()), int(occupied.max()) + 1

    threshold = max(2.0, smooth.max() * 0.12)
    above = smooth > threshold

    runs = []
    start = None
    for x, flag in enumerate(above):
        if flag and start is None:
            start = x
        elif not flag and start is not None:
            runs.append([start, x])
            start = None
    if start is not None:
        runs.append([start, w])

    if not runs:
        return []

    widths = [b - a for a, b in runs]
    median_w = float(np.median(widths))

    # Per-run statistics used to tell text columns from the spine shadow:
    # glyphs leave vertical gaps (nonzero_frac ≈ 0.6), a shadow texture does
    # not (≈ 1.0); shadow bands also lack glyph-sized connected components.
    densities, max_components, nonzero = [], [], []
    for a, b in runs:
        band = ink[:, a:b]
        densities.append(band.sum() / max(1, (b - a) * ink.shape[0]))
        nonzero.append(float((band.sum(axis=1) > 0).mean()))
        n, _, stats, _ = cv2.connectedComponentsWithStats(
            band.astype(np.uint8), 8)
        max_components.append(int(stats[1:, cv2.CC_STAT_AREA].max())
                              if n > 1 else 0)

    # Medians over candidate-width runs only (narrow slivers would skew them).
    cand = [i for i, (a, b) in enumerate(runs)
            if (b - a) >= median_w * min_ratio]
    if not cand:
        return []
    median_d = float(np.median([densities[i] for i in cand]))
    median_cc = float(np.median([max_components[i] for i in cand]))
    median_nz = float(np.median([nonzero[i] for i in cand]))

    cols: List[Column] = []
    for i, (a, b) in enumerate(runs):
        width = b - a
        if i not in cand:
            continue
        if densities[i] < median_d * 0.55:
            continue
        if median_cc > 0 and max_components[i] < median_cc * 0.75:
            continue
        if nonzero[i] > max(0.85, median_nz * 1.35):
            continue

        band = ink[:, a:b]
        rows = np.where(band.sum(axis=1) > band.shape[1] * 0.02)[0]
        if len(rows) == 0:
            continue
        ry0, ry1 = int(rows.min()), int(rows.max()) + 1

        # Split runs that clearly contain several glued columns.
        parts = max(1, round(width / median_w)) if width > median_w * 1.35 else 1
        step = width / parts
        for k in range(parts):
            xa, xb = int(a + k * step), int(a + (k + 1) * step)
            band = ink[ry0:ry1, xa:xb]
            colsum = band.sum(axis=0)
            if colsum.max() <= 0:
                continue
            strong = np.where(colsum > band.shape[0] * 0.02)[0]
            if len(strong) == 0:
                continue
            cols.append(Column(xa + int(strong.min()), xa + int(strong.max()) + 1,
                               int(ry0), int(ry1) + 1))

    # Reading order: right to left.
    cols.sort(key=lambda c: c.x1, reverse=True)
    return cols


def crop_column(img: np.ndarray, col: Column, pad_ratio: float = 0.12) -> np.ndarray:
    """Crop a column with horizontal padding so edge strokes stay intact."""
    h, w = img.shape[:2]
    pad = int(col.width * pad_ratio)
    x0 = max(0, col.x0 - pad)
    x1 = min(w, col.x1 + pad)
    return img[col.y0:col.y1, x0:x1]


def crop_columns(img: np.ndarray, cols: List[Column],
                 pad: int = 16) -> np.ndarray:
    """Crop a contiguous run of columns as one image (for half-page views)."""
    h, w = img.shape[:2]
    x0 = max(0, min(c.x0 for c in cols) - pad)
    x1 = min(w, max(c.x1 for c in cols) + pad)
    y0 = max(0, min(c.y0 for c in cols) - pad)
    y1 = min(h, max(c.y1 for c in cols) + pad)
    return img[y0:y1, x0:x1]
