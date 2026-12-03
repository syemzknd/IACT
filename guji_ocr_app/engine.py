"""Vision-LLM OCR client (OpenAI-compatible endpoint)."""

from __future__ import annotations

import base64
import io
import re
import time
from typing import Dict, List

import cv2
import numpy as np
import requests


class OCRError(RuntimeError):
    pass


def encode_png_b64(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise OCRError("图片编码失败")
    return base64.b64encode(buf.tobytes()).decode("ascii")


PAGE_PROMPT = """你是一位精通行书、草书的中国古籍 OCR 专家。请严格识别图中文字。

规则：
1. 这是竖排文字，从右向左排列；每一列内从上到下。
2. 必须输出繁体字（正體字），不得输出简体字。
3. 保持原文字形：不转繁简、不加标点、不做解释、不补字。
4. 完全无法辨认的字用 □，能辨认但不确定的照常输出最可能的字。
5. 列与列之间文句连续：每一列的首字可能承接右邻列末字，不要凭空断句或改字。
6. 只输出 JSON，不要解释。"""

PAGE_PROMPT_WITH_COUNT = """图中是竖排古籍行草文字，共 {n} 列，从右到左。逐列识别，从最右列到最左列。
列与列之间文句连续，不要因为换列就改字。
只输出 JSON，不要解释、不要 Markdown：
{{"columns":["第1列文字","第2列文字","..."]}}
数组必须正好 {n} 项；繁体字，不加标点，不补字。"""

PAGE_PROMPT_CONTEXT = """{base}

衔接参考（只用于判断文义，不要输出）：
- 上一页最后一列：「{prev_tail}」"""

COLUMN_PROMPT = """你是一位精通行书、草书的中国古籍 OCR 专家。图中是一列竖排文字。
请从上到下逐字识别。必须输出繁体字（正體字），不得输出简体字；
保持原字形，不加标点、不解释、不补字。完全无法辨认的字用 □。
只输出 JSON：{{"column": "本列文字"}}"""

COLUMN_CONTEXT_PROMPT = """你是一位精通行书、草书的中国古籍 OCR 专家。图中是一列竖排文字（第 {index} 列，共 {total} 列）。
请从上到下逐字识别，必须输出繁体字（正體字），不加标点、不解释、不补字。
列与列之间文句连续，可参考相邻列，但只输出本列文字。
- 右邻列末尾：「{prev}」
- 左邻列开头：「{next}」
- 上一页末列末尾：「{prev_page}」
完全无法辨认的字用 □。只输出本列文字。
只输出 JSON：{{"column": "本列文字"}}"""

COLUMN_HINT_PROMPT = """你是一位精通行书、草书的中国古籍 OCR 专家。图中是一列竖排文字。
同一页的整页识别结果里，对应这一列的文字如下（可能有误）：
{line}

请以图中实际字形为准，逐字核对后输出这一列的正确文字。
必须输出繁体字（正體字），不加标点、不解释、不补字。只输出文字本身。"""

COLUMN_ARBITER_PROMPT = """你是一位精通行书、草书的中国古籍 OCR 专家。图中是一列竖排文字。
同一列的多次识别结果如下（都可能有个别错字）：
{candidates}

请以图中实际字形为准逐字核对，给出这一列的正确文字。
必须输出繁体字（正體字），不加标点、不解释、不补字。只输出文字本身。"""

BIMAI_PROMPT = """這是古典文稿中的一個「直列」（由上往下書寫，可能為手寫或草書）。
只根據圖中可見筆畫逐字釋讀。禁止默寫唐詩或名帖全文。
只輸出你確實看見的繁體字，看不清就停；不要標點、不要解說。"""

CJK_RE = re.compile(r"[㐀-䶿一-鿿豈-﫿]")


def clean_cjk(text: str) -> str:
    return "".join(CJK_RE.findall(text or ""))


def degenerated(text: str) -> bool:
    if re.search(r"(.)\1{7,}", text):
        return True
    for length in (2, 3, 4):
        if re.search(rf"(.{{{length}}})\1{{3,}}", text):
            return True
    return False


GROUP_PROMPT = """你是一位精通行书、草书的中国古籍 OCR 专家。图中是整页中的连续 {n} 列竖排文字（第 {first}–{last} 列，从右到左）。
请逐列识别，从右到左，列内从上到下。
必须输出繁体字（正體字），不得输出简体字，不加标点、不解释、不补字。
列与列之间文句连续，本组首列首字可能承接右邻列末字，不要改字。
只输出 JSON：{{"columns": ["第1列文字", ..., "第{n}列文字"]}}，数组必须正好 {n} 项。"""


class OpenAIVisionClient:
    def __init__(self, base_url: str, api_key: str, model: str,
                 temperature: float = 0.0, max_tokens: int = 2048,
                 timeout: int = 240, max_retries: int = 3):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.max_retries = max_retries

    def chat(self, prompt: str, image: np.ndarray,
             system: str = "只按要求输出文字或 JSON，不要解释。") -> str:
        if not self.api_key:
            raise OCRError("缺少视觉模型 API Key（本地 Ollama 可填任意非空值，如 ollama）")

        b64 = encode_png_b64(image)
        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": [
                    {"type": "image_url",
                     "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    {"type": "text", "text": prompt},
                ]},
            ],
        }
        headers = {"Authorization": f"Bearer {self.api_key}",
                   "Content-Type": "application/json"}

        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                r = requests.post(f"{self.base_url}/chat/completions",
                                  headers=headers, json=payload,
                                  timeout=self.timeout)
                if r.status_code == 429 or r.status_code >= 500:
                    raise OCRError(f"HTTP {r.status_code}: {r.text[:300]}")
                if r.status_code != 200:
                    raise OCRError(f"HTTP {r.status_code}: {r.text[:500]}")
                data = r.json()
                return data["choices"][0]["message"]["content"] or ""
            except OCRError:
                last_err = OCRError("retryable")
                time.sleep(2 ** attempt)
            except Exception as exc:  # network errors
                last_err = exc
                time.sleep(2 ** attempt)
        raise OCRError(f"OCR 请求失败: {last_err}")

    def recognize_page(self, image: np.ndarray, n_columns: int | None = None,
                       prev_tail: str = "") -> List[str]:
        base = (PAGE_PROMPT_WITH_COUNT.format(n=n_columns)
                if n_columns else PAGE_PROMPT)
        prompt = (PAGE_PROMPT_CONTEXT.format(base=base, prev_tail=prev_tail)
                  if prev_tail else base)
        raw = self.chat(prompt, image)
        frags = parse_columns_raw(raw)
        if frags is not None:
            if n_columns is None or len(frags) == n_columns:
                return frags
            # The model split the page into arbitrary fragments: return one
            # block so the pipeline can re-split it using layout/OCR evidence.
            return ["".join(frags)]
        return clean_lines(raw)

    def recognize_column(self, image: np.ndarray, hint: str | None = None,
                         *, index: int | None = None, total: int | None = None,
                         prev: str = "", next: str = "",
                         prev_page: str = "") -> str:
        if hint:
            prompt = COLUMN_HINT_PROMPT.format(line=hint)
        elif index is not None:
            prompt = COLUMN_CONTEXT_PROMPT.format(
                index=index + 1, total=total or (index + 1),
                prev=prev[-12:] or "（无）", next=next[:12] or "（无）",
                prev_page=prev_page[-20:] or "（无）",
            )
        else:
            prompt = COLUMN_PROMPT
        raw = self.chat(prompt, image)
        parsed = parse_single_column(raw)
        return parsed if parsed is not None else clean_text(raw)

    def recognize_bimai_column(self, image: np.ndarray,
                               prompt: str | None = None) -> str:
        text = clean_cjk(self.chat(prompt or BIMAI_PROMPT, image))
        if text and degenerated(text):
            retry = clean_cjk(self.chat(prompt or BIMAI_PROMPT, image))
            if retry and not degenerated(retry):
                return retry
            return re.split(r"(.)\1{6,}", text)[0]
        return text

    def recognize_group(self, image: np.ndarray, n_columns: int,
                        first: int, last: int) -> List[str]:
        prompt = GROUP_PROMPT.format(n=n_columns, first=first + 1, last=last + 1)
        raw = self.chat(prompt, image)
        cols = parse_columns(raw, n_columns)
        return cols if cols is not None else clean_lines(raw)

    def arbitrate_column(self, image: np.ndarray,
                         candidates: list[str]) -> str:
        listing = "\n".join(f"{i + 1}. {c}" for i, c in enumerate(candidates))
        prompt = COLUMN_ARBITER_PROMPT.format(candidates=listing)
        text = self.chat(prompt, image)
        return clean_text(text)


class TextLLMClient:
    """Plain-text LLM used for optional proof-reading."""

    def __init__(self, base_url: str, api_key: str, model: str,
                 temperature: float = 0.0, max_tokens: int = 4096,
                 timeout: int = 240, json_mode: bool = False):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.json_mode = json_mode

    def chat(self, system: str, user: str) -> str:
        if not self.api_key:
            raise OCRError("缺少文本模型 API Key（DEEPSEEK_API_KEY 或 GUJI_CORRECT_API_KEY / GUJI_TRANSLATE_API_KEY）")
        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        if self.json_mode:
            payload["response_format"] = {"type": "json_object"}
        r = requests.post(f"{self.base_url}/chat/completions",
                          headers={"Authorization": f"Bearer {self.api_key}"},
                          json=payload, timeout=self.timeout)
        if r.status_code != 200:
            raise OCRError(f"纠错请求失败 HTTP {r.status_code}: {r.text[:300]}")
        return r.json()["choices"][0]["message"]["content"] or ""


def _load_json(raw: str):
    import json
    raw = raw.strip()
    raw = raw.replace("```json", "").replace("```", "").strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        start, end = raw.find("{"), raw.rfind("}")
        if start >= 0 and end > start:
            try:
                return json.loads(raw[start:end + 1])
            except json.JSONDecodeError:
                pass
        start, end = raw.find("["), raw.rfind("]")
        if start >= 0 and end > start:
            try:
                return json.loads(raw[start:end + 1])
            except json.JSONDecodeError:
                pass
    return None


def parse_columns_raw(raw: str) -> List[str] | None:
    """Extract every non-empty string from a JSON column array."""
    data = _load_json(raw)
    items = None
    if isinstance(data, dict):
        for key in ("columns", "column", "列", "result", "text"):
            value = data.get(key)
            if isinstance(value, list):
                items = value
                break
        if items is None and len(data) == 1:
            value = next(iter(data.values()))
            if isinstance(value, list):
                items = value
    elif isinstance(data, list):
        items = data
    if not isinstance(items, list):
        # Truncated / malformed JSON: salvage quoted CJK strings.
        quoted = [clean_text(x) for x in re.findall(r'"([^"]*)"', raw)]
        quoted = [x for x in quoted if x
                  and x not in ("columns", "column", "text", "result", "列")
                  and any("㐀" <= ch <= "鿿" for ch in x)]
        return quoted or None
    out = [clean_text(str(x)) for x in items]
    out = [x for x in out if x]
    return out or None


def parse_columns(raw: str, expected: int | None = None) -> List[str] | None:
    out = parse_columns_raw(raw)
    if out is None:
        return None
    if expected is not None and len(out) != expected:
        return None
    return out


def parse_single_column(raw: str) -> str | None:
    data = _load_json(raw)
    if isinstance(data, dict):
        for key in ("column", "text", "列", "content", "result"):
            value = data.get(key)
            if isinstance(value, str) and clean_text(value):
                return clean_text(value)
        if len(data) == 1:
            value = next(iter(data.values()))
            if isinstance(value, str) and clean_text(value):
                return clean_text(value)
    if isinstance(data, list) and data and all(isinstance(x, str) for x in data):
        joined = clean_text("".join(data))
        if joined:
            return joined
    return None


def clean_text(text: str) -> str:
    """Strip model artifacts while preserving every recognized character."""
    lines = clean_lines(text)
    return "".join(lines)


def clean_lines(text: str) -> List[str]:
    import re
    out = []
    for raw in text.replace("\r", "\n").split("\n"):
        line = raw.strip()
        line = line.strip("`").strip()
        line = line.replace(" ", "").replace("　", "")
        if not line:
            continue
        # Drop common meta prefixes and list numbering the model may add.
        for prefix in ("识别结果：", "识别结果:", "结果：", "结果:"):
            if line.startswith(prefix):
                line = line[len(prefix):].strip()
        line = re.sub(r"^[（(]?\d+[）).、]\s*", "", line)
        line = line.strip('",')
        line = line.strip("[]{}")
        if line:
            out.append(line)
    return out
