# -*- coding: utf-8 -*-
"""统一日志（UTF-8，Windows cmd 不乱码），并落盘到 日志/。"""
from __future__ import annotations

import sys
import time
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

_LOG_FILE: Path | None = None


def set_log_file(path: str | Path | None) -> None:
    global _LOG_FILE
    _LOG_FILE = Path(path) if path else None
    if _LOG_FILE:
        _LOG_FILE.parent.mkdir(parents=True, exist_ok=True)


def _stamp() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _emit(line: str) -> None:
    print(line, flush=True)
    if _LOG_FILE:
        try:
            with _LOG_FILE.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
        except Exception:
            pass


def info(msg: str) -> None:
    _emit(f"[{_stamp()}] {msg}")


def warn(msg: str) -> None:
    _emit(f"[{_stamp()}] [警告] {msg}")


def error(msg: str) -> None:
    line = f"[{_stamp()}] [错误] {msg}"
    print(line, file=sys.stderr, flush=True)
    if _LOG_FILE:
        try:
            with _LOG_FILE.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
        except Exception:
            pass
