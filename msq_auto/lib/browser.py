# -*- coding: utf-8 -*-
"""browser.py —— 持久化浏览器会话（一次登录，长期复用）+ 通用页面工具。

参考 `自动化生成商业化图片/引擎/lib/browser.py` 的做法：
  · launch_persistent_context 使用 msq_auto/msq_profile，登录态长期保留
  · 会话锁：同一 profile 同时只允许一个实例
  · 启动前清理父进程已死的孤儿浏览器
  · 静默模式：窗口移到屏幕外，不打扰桌面；需要人工时传 minimized=False
"""
from __future__ import annotations

import ctypes
import json
import os
import subprocess
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

from .log import info, warn

ANTI_THROTTLE_ARGS = [
    "--disable-background-timer-throttling",
    "--disable-backgrounding-occluded-windows",
    "--disable-renderer-backgrounding",
]

PROCESS_QUERY_LIMITED_INFORMATION = 0x1000


def pid_alive(pid: int) -> bool:
    if not pid:
        return False
    try:
        kernel32 = ctypes.windll.kernel32
        h = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if h:
            kernel32.CloseHandle(h)
            return True
    except Exception:
        pass
    return False


def _ps(cmd: str, timeout: int = 20) -> str:
    try:
        r = subprocess.run(["powershell.exe", "-NoProfile", "-Command", cmd],
                           capture_output=True, text=True, timeout=timeout,
                           encoding="utf-8", errors="replace")
        return (r.stdout or "").strip()
    except Exception:
        return ""


def inspect_profile_browser(profile_dir: str, allow_kill: bool = False) -> dict:
    tail = Path(profile_dir).name
    out = _ps(
        "Get-CimInstance Win32_Process -Filter \"Name='chrome.exe' or Name='msedge.exe'\" | "
        f"Where-Object {{ $_.CommandLine -like '*{tail}*' }} | "
        "Select-Object ProcessId,ParentProcessId | ConvertTo-Json -Compress"
    )
    result = {"total": 0, "killed": 0, "alive": 0}
    if not out:
        return result
    try:
        data = json.loads(out)
        procs = data if isinstance(data, list) else [data]
    except Exception:
        return result
    result["total"] = len(procs)
    orphans = []
    for p in procs:
        ppid = p.get("ParentProcessId")
        if pid_alive(ppid):
            result["alive"] += 1
        else:
            orphans.append(p.get("ProcessId"))
    if allow_kill:
        for pid in orphans:
            _ps(f"Stop-Process -Id {pid} -Force -ErrorAction SilentlyContinue")
            result["killed"] += 1
    return result


def _lock_file(profile_dir: str) -> Path:
    return Path(profile_dir) / ".msq_session.lock"


def acquire_lock(profile_dir: str, label: str) -> Path:
    Path(profile_dir).mkdir(parents=True, exist_ok=True)
    lock = _lock_file(profile_dir)
    if lock.exists():
        try:
            held = json.loads(lock.read_text(encoding="utf-8"))
            if held.get("pid") and pid_alive(held["pid"]):
                raise RuntimeError(
                    f"[browser] profile 已被占用：{held.get('label')} (PID {held['pid']})，"
                    f"请等它结束或先关闭窗口。"
                )
            warn(f"[browser] 过期锁（PID {held.get('pid')} 已不存在），自动接管。")
        except RuntimeError:
            raise
        except Exception:
            pass
    lock.write_text(json.dumps({"pid": os.getpid(), "label": label,
                                "startedAt": time.strftime("%Y-%m-%dT%H:%M:%S")},
                               ensure_ascii=False, indent=2), encoding="utf-8")
    return lock


def release_lock(lock: Path) -> None:
    try:
        if lock and lock.exists():
            lock.unlink()
    except Exception:
        pass


class BrowserSession:
    """with BrowserSession(cfg, url=..., minimized=...) as (context, page): ..."""

    def __init__(self, cfg: dict, url: str | None = None, minimized: bool | None = None,
                 label: str = "session", profile_override: str | None = None):
        self.cfg = cfg
        self.url = url
        self.label = label
        self.profile_dir = profile_override or cfg["chrome_profile_dir"]
        self.minimized = cfg.get("browser_minimized", True) if minimized is None else minimized
        self.pw = None
        self.context = None
        self.page = None
        self.lock = None

    def __enter__(self):
        Path(self.profile_dir).mkdir(parents=True, exist_ok=True)
        try:
            orphan = inspect_profile_browser(self.profile_dir, allow_kill=True)
            if orphan["killed"]:
                warn(f"[browser] 已清理 {orphan['killed']} 个孤儿浏览器进程")
        except Exception:
            pass

        self.lock = acquire_lock(self.profile_dir, self.label)

        args = [
            "--disable-blink-features=AutomationControlled",
            "--no-first-run",
            "--disable-default-apps",
            *ANTI_THROTTLE_ARGS,
            "--window-position=-32000,-32000" if self.minimized else "--start-maximized",
            "--window-size=1440,900",
        ]
        launch_kwargs = dict(headless=bool(self.cfg.get("headless")), viewport=None, args=args)
        if self.cfg.get("proxy"):
            launch_kwargs["proxy"] = {"server": self.cfg["proxy"]}
            if self.cfg.get("proxy_bypass"):
                launch_kwargs["proxy"]["bypass"] = self.cfg["proxy_bypass"]
        else:
            args.append("--no-proxy-server")
        if self.cfg.get("browser_executable"):
            launch_kwargs["executable_path"] = self.cfg["browser_executable"]
        else:
            launch_kwargs["channel"] = self.cfg.get("browser_channel", "msedge")

        self.pw = sync_playwright().start()
        try:
            self.context = self.pw.chromium.launch_persistent_context(self.profile_dir, **launch_kwargs)
        except Exception as e:
            self.pw.stop()
            self.pw = None
            release_lock(self.lock)
            raise RuntimeError(f"[browser] 启动失败：{e}")

        self.page = self.context.pages[0] if self.context.pages else self.context.new_page()
        if self.minimized and not self.cfg.get("headless"):
            try:
                self._minimize(self.page)
            except Exception:
                pass
        if self.url:
            try:
                self.page.goto(self.url, wait_until="domcontentloaded", timeout=60000)
            except Exception as e:
                warn(f"[browser] 打开页面超时，继续等待渲染：{e}")
        return self.context, self.page

    def __exit__(self, exc_type, exc, tb):
        try:
            if self.context:
                self.context.close()
        except Exception:
            pass
        try:
            if self.pw:
                self.pw.stop()
        except Exception:
            pass
        release_lock(self.lock)
        return False

    @staticmethod
    def _minimize(page):
        cdp = page.context.new_cdp_session(page)
        try:
            info_ = cdp.send("Browser.getWindowForTarget")
            cdp.send("Browser.setWindowBounds", {
                "windowId": info_["windowId"], "bounds": {"windowState": "minimized"}})
        finally:
            try:
                cdp.detach()
            except Exception:
                pass


def page_ready(page, timeout: int = 45, min_text: int = 20) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            st = page.evaluate("""() => {
                const body = (document.body && document.body.innerText) || '';
                return { ready: document.readyState, len: body.trim().length,
                         err: /net::ERR_|无法访问此网站|ERR_CONNECTION|ERR_NAME_NOT_RESOLVED/i.test(body) };
            }""")
        except Exception:
            time.sleep(1.0)
            continue
        if st.get("err"):
            raise RuntimeError("[browser] 页面加载异常（疑似断网或被拦截）")
        if st.get("ready") == "complete" and st.get("len", 0) >= min_text:
            return True
        time.sleep(1.0)
    return False


def safe_goto(page, url: str, timeout: int = 60000) -> None:
    try:
        page.goto(url, wait_until="domcontentloaded", timeout=timeout)
    except Exception as e:
        warn(f"[browser] goto 超时：{e}")
    page.wait_for_timeout(1200)


def screenshot(page, cfg: dict, name: str) -> str | None:
    try:
        d = Path(cfg["state_dir"])
        d.mkdir(parents=True, exist_ok=True)
        f = d / f"{name}_{int(time.time())}.png"
        page.screenshot(path=str(f))
        info(f"[截图] {f}")
        return str(f)
    except Exception as e:
        warn(f"[截图] 失败：{e}")
        return None
