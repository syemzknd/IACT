# -*- coding: utf-8 -*-
"""api.py —— 美斯齐古籍标注接口（按当前前端实测）。

读取：GET  /api/ocrResults/readPageResultDetail?bookId=3892&pageNum=N&proofreadId=1491
保存：POST /api/ocrResults/proofread/PageResult  （AES-256-CBC + RSA 混合加密）
明文： {userId, bookId, pageNum, content: JSON.stringify(result), isDeleteInDoubt, formatText}
"""
from __future__ import annotations

import json
from pathlib import Path

import requests

from msq_bridge.api import hybrid_encrypt

BASE = "http://www.msqonline.com:85"


def _headers(token: str) -> dict:
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/json, text/plain, */*",
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
        "Referer": f"{BASE}/frontend/",
    }


def get_account(token: str, timeout: int = 30) -> dict:
    r = requests.get(f"{BASE}/api/account", headers=_headers(token), timeout=timeout)
    r.raise_for_status()
    d = r.json()
    return d.get("data") or d


def read_page(token: str, book_id, page_num: int, proofread_id: int, timeout: int = 60) -> dict:
    """返回 {result: <content 解析后的对象>, dto: <ocrResultDTO>, page_state_list: [...]}"""
    params = {"bookId": book_id, "pageNum": page_num, "proofreadId": proofread_id}
    r = requests.get(f"{BASE}/api/ocrResults/readPageResultDetail",
                     params=params, headers=_headers(token), timeout=timeout)
    r.raise_for_status()
    data = r.json()
    if data.get("code") not in (None, 200):
        raise RuntimeError(f"读取失败 code={data.get('code')} msg={data.get('msg')}")
    d = data.get("data") or {}
    dto = d.get("ocrResultDTO") or {}
    content = dto.get("content")
    result = json.loads(content) if isinstance(content, str) else content
    return {
        "result": result,
        "dto": dto,
        "page_state_list": d.get("pageStateList") or [],
        "book_state": d.get("bookState"),
    }


def save_page(token: str, book_id, page_num: int, result: dict, user_id: int,
              is_delete_indoubt: int = 0, format_text: str = "", timeout: int = 60) -> dict:
    content = json.dumps(result, ensure_ascii=False, separators=(",", ":"))
    plain = {
        "userId": user_id,
        "bookId": book_id,
        "pageNum": page_num,
        "content": content,
        "isDeleteInDoubt": is_delete_indoubt,
        "formatText": format_text,
    }
    body = hybrid_encrypt(json.dumps(plain, ensure_ascii=False))
    r = requests.post(f"{BASE}/api/ocrResults/proofread/PageResult",
                      json=body, headers=_headers(token), timeout=timeout)
    r.raise_for_status()
    return r.json()


def load_token(path: str | Path) -> str:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return d["token"]
