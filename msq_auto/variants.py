# -*- coding: utf-8 -*-
"""variants.py —— Unihan 异体/繁简查询（公开 Unicode 数据）。

用于：
  - 判断两字是否只是异体（保留原书字形）；
  - 判断简体→繁体（参考原文为繁体时允许转换）。
"""
from __future__ import annotations

import zipfile
from functools import lru_cache
from pathlib import Path

ZIP = Path(".tools/unihan/Unihan.zip")


@lru_cache(maxsize=1)
def _load():
    z = zipfile.ZipFile(ZIP)
    trad = {}   # 简体 -> {繁体}
    zvariant = {}  # 字 -> {异体}
    for line in z.open("Unihan_Variants.txt"):
        s = line.decode("utf-8").strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split("\t")
        if len(parts) < 3:
            continue
        cp, field, vals = parts[0], parts[1], parts[2]
        try:
            c = chr(int(cp[2:], 16))
        except Exception:
            continue
        vs = set()
        for v in vals.split():
            try:
                vs.add(chr(int(v[2:], 16)))
            except Exception:
                pass
        if field == "kTraditionalVariant":
            trad.setdefault(c, set()).update(vs)
        elif field in ("kZVariant", "kCompatibilityVariant"):
            zvariant.setdefault(c, set()).update(vs)
    return trad, zvariant


def traditional_variants(c: str) -> set[str]:
    return _load()[0].get(c, set())


def z_variants(c: str) -> set[str]:
    return _load()[1].get(c, set())


def is_trad_conversion(old: str, new: str) -> bool:
    """old 是简体、new 是它的繁体变体 → 允许按参考转繁体。"""
    return new in traditional_variants(old)


def is_variant(a: str, b: str) -> bool:
    if a == b:
        return True
    if b in traditional_variants(a) or a in traditional_variants(b):
        return True
    if b in z_variants(a) or a in z_variants(b):
        return True
    return False
