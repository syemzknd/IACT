# -*- coding: utf-8 -*-
"""escalate.py —— 无法自动处理时的“升级给 AI”队列。

脚本遇到下列情况会写一条升级记录并停止该页的自动保存，等 AI 用屏幕/接口工具人工处理：
  · 复杂版式（重切列后仍异常）
  · 真分歧 / 无票率过高
  · 保存后状态异常
AI 处理完可运行 `python -m msq_auto.escalate --done <页>` 从队列移除。
"""
from __future__ import annotations

import json
import time
from pathlib import Path


def _dir(cfg: dict) -> Path:
    d = Path(cfg["state_dir"]) / "escalations"
    d.mkdir(parents=True, exist_ok=True)
    return d


def write(cfg: dict, page_num: int, reasons: list[str], details: dict | None = None,
          screenshot: str | None = None) -> dict:
    rec = {
        "page": page_num,
        "reasons": reasons,
        "details": details or {},
        "screenshot": screenshot,
        "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "status": "pending",
    }
    p = _dir(cfg) / f"page_{page_num}.json"
    p.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    return rec


def list_pending(cfg: dict) -> list[dict]:
    out = []
    for p in sorted(_dir(cfg).glob("page_*.json")):
        try:
            rec = json.loads(p.read_text(encoding="utf-8"))
            if rec.get("status") == "pending":
                out.append(rec)
        except Exception:
            pass
    return out


def mark_done(cfg: dict, page_num: int) -> bool:
    p = _dir(cfg) / f"page_{page_num}.json"
    if not p.exists():
        return False
    rec = json.loads(p.read_text(encoding="utf-8"))
    rec["status"] = "done"
    rec["doneAt"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    p.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    return True


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="msq_auto.escalate")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--done", type=int)
    args = ap.parse_args(argv)
    from .lib.config import load_config
    cfg = load_config()
    if args.done:
        ok = mark_done(cfg, args.done)
        print(f"page {args.done}: {'done' if ok else 'not found'}")
        return 0
    items = list_pending(cfg)
    if not items:
        print("没有待处理的升级项")
        return 0
    for it in items:
        print(f"page {it['page']}: {', '.join(it['reasons'])}  screenshot={it.get('screenshot')}")
        d = it.get("details") or {}
        if d.get("realFlags"):
            print("  真分歧:", d["realFlags"])
        if d.get("layoutAbnormal"):
            print("  版式异常列:", d["layoutAbnormal"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
