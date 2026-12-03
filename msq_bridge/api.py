# -*- coding: utf-8 -*-
"""美斯齐 OCR 平台 API 客户端。

关键点（从前端 bundle 还原）：
- 鉴权：Authorization: Bearer <token>
- 取页面结果：POST /api/ocrResults/readPageResult {bookId, pageNum}
- 保存校对结果：POST /api/ocrResults/proofread/PageResult
  body = {encryptedData, iv, encryptedAESKey}
  明文 = {userId, bookId, pageNum, content: JSON.stringify(result),
          isDeleteInDoubt, formatText}
  加密 = AES-256-CBC(PKCS7) + RSA-1024/PKCS1v15 加密 AES 密钥
- 标注流程：/api/ocrResults/markPageDetail、markPageSubmit
"""
from __future__ import annotations

import base64
import json
import os
import time
from pathlib import Path

import requests
from cryptography.hazmat.primitives import padding
from cryptography.hazmat.primitives.asymmetric import padding as rsa_padding
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.serialization import load_der_public_key

RSA_PUBLIC_KEY_B64 = (
    "MIGfMA0GCSqGSIb3DQEBAQUAA4GNADCBiQKBgQDKvdPKNABkNuJcqGN4n7EUGy3Ppwp/"
    "+VZHyyUHpmtW0vJ0iN2gegXMG0xByLSGB3r6+Nn6tzIS6tVS8AArGKKW5JWMgED/zByw"
    "UuZYAE4aeSc3u8S27FGzzrRRz5oRqQDqawkUHRQyc0ZdxhP1qPh9/DqixhjG50CLOQGD"
    "SzeTCQIDAQAB"
)

DEFAULT_BASE = "http://www.msqonline.com:85"


def _b64(b: bytes) -> str:
    return base64.b64encode(b).decode()


def hybrid_encrypt(text: str) -> dict:
    key = os.urandom(32)
    iv = os.urandom(16)
    padder = padding.PKCS7(128).padder()
    data = padder.update(text.encode("utf-8")) + padder.finalize()
    enc = Cipher(algorithms.AES(key), modes.CBC(iv)).encryptor()
    ciphertext = enc.update(data) + enc.finalize()
    pub = load_der_public_key(base64.b64decode(RSA_PUBLIC_KEY_B64))
    enc_key = pub.encrypt(_b64(key).encode("ascii"), rsa_padding.PKCS1v15())
    return {
        "encryptedData": _b64(ciphertext),
        "iv": _b64(iv),
        "encryptedAESKey": _b64(enc_key),
    }


class MsqClient:
    def __init__(self, token: str, base: str = DEFAULT_BASE, timeout: int = 60):
        self.base = base.rstrip("/")
        self.token = token
        self.s = requests.Session()
        self.s.headers.update({
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "Accept": "application/json, text/plain, */*",
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
            "Referer": f"{self.base}/frontend/",
        })
        self.timeout = timeout

    def _post(self, path: str, payload: dict):
        r = self.s.post(self.base + path, json=payload, timeout=self.timeout)
        r.raise_for_status()
        try:
            return r.json()
        except ValueError:
            raise RuntimeError(f"{path} 返回非 JSON：{r.text[:300]}")

    def user_info(self):
        r = self.s.get(self.base + "/api/account", timeout=self.timeout)
        r.raise_for_status()
        return r.json()

    def get_page_result(self, book_id, page_num):
        """校对流程：取平台机器识别结果（含字框坐标）。"""
        data = self._post("/api/ocrResults/readPageResult",
                          {"bookId": book_id, "pageNum": page_num})
        return _unwrap(data)

    def get_mark_page(self, book_id, page_num):
        """标注流程：取标注页详情。"""
        data = self._post("/api/ocrResults/markPageDetail",
                          {"bookId": book_id, "pageNum": page_num})
        return _unwrap(data)

    def save_page_result(self, book_id, page_num, page: dict, user_id,
                         is_delete_indoubt=0, format_text=""):
        content = json.dumps(page, ensure_ascii=False, separators=(",", ":"))
        plain = {
            "userId": user_id,
            "bookId": book_id,
            "pageNum": page_num,
            "content": content,
            "isDeleteInDoubt": is_delete_indoubt,
            "formatText": format_text,
        }
        body = hybrid_encrypt(json.dumps(plain, ensure_ascii=False))
        return self._post("/api/ocrResults/proofread/PageResult", body)

    def mark_page_submit(self, book_id, page_num, page: dict, user_id,
                         extra: dict | None = None, encrypt: bool = False):
        content = json.dumps(page, ensure_ascii=False, separators=(",", ":"))
        plain = {"userId": user_id, "bookId": book_id,
                 "pageNum": page_num, "content": content}
        plain.update(extra or {})
        body = hybrid_encrypt(json.dumps(plain, ensure_ascii=False)) if encrypt else plain
        return self._post("/api/ocrResults/markPageSubmit", body)

    def download_image(self, book_id, page_num, out_path):
        url = f"{self.base}/api/bookImages/{book_id}/{page_num}"
        r = self.s.get(url, timeout=self.timeout)
        r.raise_for_status()
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_bytes(r.content)
        return out_path


def _unwrap(data):
    if not isinstance(data, dict):
        return data
    if data.get("code") not in (None, 200):
        raise RuntimeError(f"接口失败：code={data.get('code')} msg={data.get('msg')}")
    return data.get("data") if "data" in data else data


def load_token(path=".msq_token.json"):
    p = Path(path)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8")).get("token")
    except Exception:
        return None


def save_token(token: str, path=".msq_token.json", extra: dict | None = None):
    Path(path).write_text(json.dumps({"token": token, **(extra or {})},
                                     ensure_ascii=False, indent=1),
                          encoding="utf-8")


def browser_login(url: str = DEFAULT_BASE, username: str = "", password: str = "",
                  token_path=".msq_token.json", timeout_s: int = 600):
    """打开浏览器完成带验证码的登录，登录后把 token 写入 token_path。

    验证码需要人工输入；登录成功后自动读取 localStorage 里的 vuex token。
    """
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=False)
        ctx = browser.new_context()
        page = ctx.new_page()
        page.goto(url + "/#/login")
        page.wait_for_timeout(1500)
        if page.locator("input").count() == 0:
            page.goto(url + "/frontend/#/login")
            page.wait_for_timeout(1500)
        if username:
            try:
                page.locator("input").nth(0).fill(username)
                page.locator("input[type=password]").first.fill(password)
            except Exception:
                pass
        print("请在打开的浏览器里完成登录（含验证码），最多等待 %d 秒..." % timeout_s)
        token = None
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            page.wait_for_timeout(1500)
            try:
                token = page.evaluate("""() => {
                    const pick = (v) => {
                        if (!v || typeof v !== 'object') return null;
                        if (typeof v.token === 'string' && v.token.length > 20) return v.token;
                        if (v.state) return pick(v.state);
                        return null;
                    };
                    const raw = localStorage.getItem('vuex');
                    if (raw) {
                        try { const t = pick(JSON.parse(raw)); if (t) return t; }
                        catch (e) {}
                    }
                    for (let i = 0; i < localStorage.length; i++) {
                        const k = localStorage.key(i);
                        try {
                            const t = pick(JSON.parse(localStorage.getItem(k)));
                            if (t) return t;
                        } catch (e) {}
                    }
                    return null;
                }""")
            except Exception:
                token = None
            if token:
                break
        if not token:
            browser.close()
            raise RuntimeError("没有拿到 token：登录未完成或页面结构变化")
        save_token(token, token_path, {"base": url, "login_at": int(time.time())})
        print(f"登录成功，token 已保存到 {token_path}")
        browser.close()
        return token
