# -*- coding: utf-8 -*-
"""glyph_verify.py —— 字形复核门（本地 Qwen2.5-VL）。

参考原文可能用标准字（芎/朮/煮/丸），原书却印异体（芳/莪/煑/九）。
改字前让 VLM 只看字框裁图：
  - 读出原字 → 否决参考改字（照原书字形）
  - 读出新字 → 允许
  - 都不是 → 升级
"""
from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import requests
from PIL import Image

from . import variants

CACHE = Path("work/glyph_cache.json")
OLLAMA = "http://127.0.0.1:11434/api/generate"
CJK = __import__("re").compile(r"[㐀-鿿豈-﫿]")


def _cache() -> dict:
    if CACHE.exists():
        try:
            return json.loads(CACHE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def read_char(im: Image.Image, pos, sx: float, sy: float, model: str) -> str:
    key = "%s|%s|%s|%s" % (round(pos[0]), round(pos[1]), round(pos[2]), round(pos[3]), model)
    c = _cache()
    if key in c:
        return c[key]
    box = [max(0, int(pos[0] * sx)), max(0, int(pos[1] * sy)),
           min(im.width, int(pos[2] * sx)), min(im.height, int(pos[3] * sy))]
    crop = im.crop(box)
    crop = crop.resize((crop.width * 3, crop.height * 3))
    buf = io.BytesIO(); crop.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode()
    try:
        r = requests.post(OLLAMA, json={
            "model": model,
            "prompt": "只输出图片中的这一个汉字，按原书字形，不要解释。",
            "images": [b64], "stream": False, "options": {"temperature": 0},
        }, timeout=180)
        txt = (r.json().get("response") or "").strip()
    except Exception:
        txt = ""
    m = CJK.search(txt)
    val = m.group(0) if m else ""
    c[key] = val
    CACHE.write_text(json.dumps(c, ensure_ascii=False, indent=1), encoding="utf-8")
    return val


def verify(page: int, decisions: list[dict], model: str = "qwen2.5vl:3b"):
    """返回 (allowed, vetoed, uncertain)。"""
    img_path = Path("msq_auto/产出/images") / f"page_{page}.jpg"
    if not img_path.exists():
        return decisions, [], []
    im = Image.open(img_path).convert("RGB")
    # page 坐标与图片比例：调用方传入的 pos 是 page 坐标；这里按图/页宽高换算
    # 由于没有 page 对象，使用常见比例：图片宽/1500、高/2988 不通用。
    # 改由调用方传 sx/sy；本函数签名保留，实际用 verify_with_size。
    return decisions, [], []


def verify_with_size(page: int, decisions: list[dict], sx: float, sy: float,
                     model: str = "qwen2.5vl:3b"):
    img_path = Path("msq_auto/产出/images") / f"page_{page}.jpg"
    if not img_path.exists():
        return decisions, [], []
    im = Image.open(img_path).convert("RGB")
    allowed, vetoed, uncertain = [], [], []
    for d in decisions:
        v = read_char(im, d["pos"], sx, sy, model)
        if not v:
            uncertain.append({**d, "glyph": v, "why": "VLM无输出"})
        elif v == d["old"] or variants.is_variant(v, d["old"]):
            vetoed.append({**d, "glyph": v, "why": "原书字形支持旧字"})
        elif v == d["new"] or variants.is_variant(v, d["new"]):
            allowed.append({**d, "glyph": v})
        else:
            uncertain.append({**d, "glyph": v, "why": "VLM读出第三字"})
    return allowed, vetoed, uncertain
