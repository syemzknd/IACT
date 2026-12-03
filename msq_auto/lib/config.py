# -*- coding: utf-8 -*-
"""config.py —— 读取 msq_auto/config.json，补默认值并解析路径。"""
from __future__ import annotations

import json
import os
from pathlib import Path

AUTO_DIR = Path(__file__).resolve().parent.parent          # .../msq_auto
PROJECT_ROOT = AUTO_DIR.parent                             # 项目根

DEFAULTS = {
    "base_url": "http://www.msqonline.com:85",
    "username": "",
    "password": "",
    "book_id": "",
    "book_title": "",
    "image_list": 0,
    "start_page": 1,
    "end_page": 0,
    "skip_completed": True,

    "chrome_profile_dir": "msq_profile",
    "browser_channel": "msedge",
    "browser_executable": "",
    "headless": False,
    "browser_minimized": True,
    "proxy": "",
    "proxy_bypass": "",

    "state_dir": "状态",
    "log_dir": "日志",
    "output_dir": "产出",
    "page_timeout_sec": 60,
    "action_delay_ms": 700,

    "save_mode": "return",
    "captcha_file": "状态/captcha.png",
    "captcha_answer_file": "状态/captcha.txt",
    "captcha_wait_sec": 300,
}


def _merge(base, extra):
    if isinstance(extra, dict):
        out = dict(base) if isinstance(base, dict) else {}
        for k, v in extra.items():
            out[k] = _merge(base.get(k) if isinstance(base, dict) else None, v)
        return out
    return base if extra is None else extra


def load_config() -> dict:
    cfg = dict(DEFAULTS)
    path = AUTO_DIR / "config.json"
    if path.exists():
        with path.open(encoding="utf-8") as f:
            cfg = _merge(DEFAULTS, json.load(f))

    for key in ("state_dir", "log_dir", "output_dir", "captcha_file", "captcha_answer_file"):
        p = Path(cfg[key])
        cfg[key] = str(p if p.is_absolute() else (AUTO_DIR / p).resolve())
    prof = Path(cfg["chrome_profile_dir"])
    cfg["chrome_profile_dir"] = str(prof if prof.is_absolute() else (AUTO_DIR / prof).resolve())

    cfg["auto_dir"] = str(AUTO_DIR)
    cfg["project_root"] = str(PROJECT_ROOT)
    return cfg
