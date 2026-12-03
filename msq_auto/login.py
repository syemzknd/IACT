# -*- coding: utf-8 -*-
"""login.py —— 一次性登录，登录态写入 msq_auto/msq_profile 长期复用。

用法：
    python -m msq_auto.login            # 打开浏览器，截图验证码到 状态/captcha.png
    # 人工（或调用方）把验证码写入 状态/captcha.txt，程序自动提交
    python -m msq_auto.login --check    # 只检查是否已登录

设计：验证码不内置识别，首次登录由人工补一次；之后靠持久化 profile 免登录。
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from .lib.browser import BrowserSession, page_ready, screenshot
from .lib.config import load_config
from .lib.log import error, info, warn, set_log_file

TOKEN_FILE = ".msq_token.json"


def _read_token(page):
    try:
        return page.evaluate("""() => {
          const pick = (v) => {
            if (!v || typeof v !== 'object') return null;
            if (typeof v.token === 'string' && v.token.length > 20) return v.token;
            if (v.state) return pick(v.state);
            return null;
          };
          try {
            const raw = localStorage.getItem('vuex');
            if (raw) { const t = pick(JSON.parse(raw)); if (t) return t; }
          } catch (e) {}
          for (let i = 0; i < localStorage.length; i++) {
            const k = localStorage.key(i);
            try { const t = pick(JSON.parse(localStorage.getItem(k))); if (t) return t; } catch (e) {}
          }
          return null;
        }""")
    except Exception:
        return None


def is_logged_in(page, cfg) -> bool:
    try:
        if "/login" in page.url:
            return False
    except Exception:
        pass
    if _read_token(page):
        return True
    try:
        return page.evaluate("""() => !/请选择进入项目|账号密码登录/.test(document.body.innerText || '')""")
    except Exception:
        return False


def _save_token(page, cfg) -> str | None:
    token = _read_token(page)
    if token:
        p = Path(cfg["state_dir"]).parent / TOKEN_FILE
        p.write_text(json.dumps({"token": token, "base": cfg["base_url"],
                                 "login_at": int(time.time())}, ensure_ascii=False, indent=1),
                     encoding="utf-8")
        info(f"[login] token 已保存：{p}")
    return token


def _find_captcha_img(page):
    """找登录卡片里的验证码图片（可见、尺寸像验证码）。"""
    try:
        loc = page.evaluate_handle("""() => {
          const imgs = [...document.querySelectorAll('img')];
          const cand = imgs.map(im => {
            const r = im.getBoundingClientRect();
            return {im, x:r.x, y:r.y, w:r.width, h:r.height, src:im.src||''};
          }).filter(o => o.w > 40 && o.h > 15 && o.w < 260 && o.h < 90);
          if (!cand.length) return null;
          // 取最靠右下的那张（验证码在输入框右侧）
          cand.sort((a,b) => (b.x + b.y) - (a.x + a.y));
          return cand[0].im;
        }""")
        return loc.as_element()
    except Exception:
        return None


def _modal_present(page) -> bool:
    try:
        return page.evaluate("""() => {
          const t = document.body.innerText || '';
          const vis = [...document.querySelectorAll('.el-dialog__wrapper')]
            .some(d => d.offsetParent !== null);
          return vis || /我已阅读完整|更新内容/.test(t);
        }""")
    except Exception:
        return False


def dismiss_update_modal(page, max_wait: int = 130) -> None:
    """关掉登录后的『更新内容』说明弹窗；没有弹窗时立即返回。"""
    time.sleep(0.8)
    if not _modal_present(page):
        return
    # 1) 直接点关闭按钮
    for sel in (".el-dialog__headerbtn", ".el-dialog__close", "button[aria-label='close']"):
        try:
            el = page.locator(sel).first
            if el.count() and el.is_visible():
                el.click(timeout=2000)
                info("[login] 已关闭更新说明弹窗")
                time.sleep(0.8)
                return
        except Exception:
            continue
    # 2) 等待『我已阅读完整』可点
    t0 = time.time()
    while time.time() - t0 < max_wait:
        try:
            btn = page.get_by_role("button", name="我已阅读完整")
            if btn.count():
                if btn.first.is_enabled():
                    btn.first.click(timeout=3000)
                    info("[login] 已点击『我已阅读完整』")
                    time.sleep(0.8)
                    return
        except Exception:
            pass
        time.sleep(3)
    warn("[login] 未找到可关闭的更新弹窗（继续）")


def do_login(cfg: dict, minimized: bool = False) -> bool:
    set_log_file(Path(cfg["log_dir"]) / f"login_{time.strftime('%Y-%m-%d')}.log")
    with BrowserSession(cfg, url=cfg["base_url"] + "/#/login", minimized=minimized, label="login") as (ctx, page):
        page.wait_for_timeout(1800)
        if is_logged_in(page, cfg):
            info("[login] 已登录（复用 profile）")
            dismiss_update_modal(page)
            _save_token(page, cfg)
            return True

        # 填账号密码
        inputs = page.locator("input")
        n = inputs.count()
        info(f"[login] 登录页输入框 {n} 个")
        if n < 2:
            error("[login] 页面结构异常：找不到账号/密码输入框")
            screenshot(page, cfg, "login_page")
            return False
        inputs.nth(0).fill(cfg["username"])
        page.locator("input[type=password]").first.fill(cfg["password"])

        # 截图验证码
        cap_path = Path(cfg["captcha_file"])
        ans_path = Path(cfg["captcha_answer_file"])
        cap_path.parent.mkdir(parents=True, exist_ok=True)
        if ans_path.exists():
            ans_path.unlink()
        img = _find_captcha_img(page)
        if img:
            try:
                img.screenshot(path=str(cap_path))
                info(f"[login] 验证码已截图：{cap_path}")
            except Exception as e:
                warn(f"[login] 验证码元素截图失败：{e}")
                page.screenshot(path=str(cap_path))
        else:
            page.screenshot(path=str(cap_path))
            warn("[login] 未定位到验证码图片，已截整页")

        info(f"[login] 请把验证码写入 {ans_path}（程序最多等 {cfg['captcha_wait_sec']} 秒）")
        t0 = time.time()
        code = None
        while time.time() - t0 < int(cfg["captcha_wait_sec"]):
            if ans_path.exists():
                try:
                    code = ans_path.read_text(encoding="utf-8").strip()
                except Exception:
                    code = None
                if code:
                    break
            time.sleep(1)
        if not code:
            error("[login] 等待验证码超时")
            return False
        ans_path.unlink(missing_ok=True)

        # 填验证码 + 点登录
        try:
            page.locator("input[placeholder*='验证码']").first.fill(code)
        except Exception:
            inputs.nth(2).fill(code)
        page.get_by_text("登录", exact=True).click()
        info("[login] 已提交登录，等待跳转…")

        # 等待登录成功
        t0 = time.time()
        while time.time() - t0 < 40:
            page.wait_for_timeout(1000)
            if is_logged_in(page, cfg):
                info("[login] 登录成功")
                dismiss_update_modal(page)
                _save_token(page, cfg)
                return True
        error("[login] 登录未成功（验证码错误或页面变化）")
        screenshot(page, cfg, "login_failed")
        return False


def check_only(cfg: dict) -> bool:
    with BrowserSession(cfg, url=cfg["base_url"] + "/#/galleryList", minimized=True, label="check") as (ctx, page):
        page.wait_for_timeout(1500)
        ok = is_logged_in(page, cfg)
        info(f"[login] 登录态：{'有效' if ok else '无效'}")
        if ok:
            _save_token(page, cfg)
        return ok


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="msq_auto.login")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--show", action="store_true", help="登录时显示窗口")
    args = ap.parse_args(argv)
    cfg = load_config()
    if args.check:
        return 0 if check_only(cfg) else 1
    return 0 if do_login(cfg, minimized=not args.show) else 2


if __name__ == "__main__":
    raise SystemExit(main())
