"""Confusable character groups loaded from confusions.txt."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Set


DEFAULT_PATH = Path(__file__).with_name("confusions.txt")


class Confusions:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else DEFAULT_PATH
        self.groups: List[str] = []
        self._index: Dict[str, Set[str]] = {}
        if self.path.exists():
            for raw in self.path.read_text(encoding="utf-8").splitlines():
                line = raw.split("#", 1)[0].strip()
                if not line:
                    continue
                group = "".join(ch for ch in line if not ch.isspace())
                if len(group) < 2:
                    continue
                self.groups.append(group)
                for ch in group:
                    self._index.setdefault(ch, set()).update(group)

    def candidates(self, ch: str) -> List[str]:
        """Other characters this one is likely to be confused with."""
        return sorted(c for c in self._index.get(ch, set()) if c != ch)

    def related(self, a: str, b: str) -> bool:
        return a != b and b in self._index.get(a, set())
