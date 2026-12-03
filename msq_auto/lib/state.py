# -*- coding: utf-8 -*-
"""state.py —— 逐页进度与运行状态（断点续跑）。"""
from __future__ import annotations

import json
import time
from pathlib import Path


def today() -> str:
    return time.strftime("%Y-%m-%d")


class State:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.dir = Path(cfg["state_dir"])
        self.dir.mkdir(parents=True, exist_ok=True)
        self.file = self.dir / "pages.json"
        self.data = self._read()

    def _read(self) -> dict:
        try:
            return json.loads(self.file.read_text(encoding="utf-8"))
        except Exception:
            return {"book_id": self.cfg.get("book_id"), "pages": {}, "runs": []}

    def save(self) -> None:
        self.file.write_text(json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8")

    def page_status(self, page_num: int) -> str | None:
        return (self.data.get("pages", {}).get(str(page_num)) or {}).get("status")

    def is_done(self, page_num: int) -> bool:
        return self.page_status(page_num) in ("saved", "skipped")

    def mark(self, page_num: int, status: str, **extra) -> None:
        rec = {"status": status, "at": time.strftime("%Y-%m-%dT%H:%M:%S"), **extra}
        self.data.setdefault("pages", {})[str(page_num)] = rec
        self.save()

    def add_run(self, rec: dict) -> None:
        self.data.setdefault("runs", []).append(
            {"at": time.strftime("%Y-%m-%dT%H:%M:%S"), **rec})
        self.data["runs"] = self.data["runs"][-200:]
        self.save()

    def pending(self, start: int, end: int) -> list[int]:
        out = []
        for n in range(start, end + 1):
            if self.cfg.get("skip_completed", True) and self.is_done(n):
                continue
            out.append(n)
        return out
