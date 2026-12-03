"""Character normalization (simplified → traditional)."""

from __future__ import annotations

from typing import List

try:
    import opencc
    _CC = opencc.OpenCC("s2t")
except Exception:  # optional dependency
    _CC = None

# OpenCC's s2t prefers a few orthodox variants that most modern typesetting
# does not use; map the common ones back to the familiar form.
_VARIANTS = str.maketrans({"爲": "為", "僞": "偽", "衆": "眾",
                           "觧": "解", "妪": "嫗"})


def to_traditional(text: str) -> str:
    return _CC.convert(text).translate(_VARIANTS) if _CC else text


def normalize_lines(lines: List[str]) -> List[str]:
    return [to_traditional(line) for line in lines]
