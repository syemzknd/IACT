# -*- coding: utf-8 -*-
"""点左下角刷新按钮，抓识别方案菜单与网络请求。"""
import json
import sys

from playwright.sync_api import sync_playwright


def main():
    reqs = []
    with sync_playwright() as p:
        b = p.chromium.connect_over_cdp("http://127.0.0.1:9222")
        pg = next(pg for c in b.contexts for pg in c.pages if "ocrResult" in pg.url)
        pg.on("request", lambda r: reqs.append({"method": r.method, "url": r.url,
                                                "post": (r.post_data or "")[:3000]}))
        pg.wait_for_timeout(500)
        icon = pg.locator(".image-tools.viewer i.el-icon-refresh").first
        print("icon visible:", icon.is_visible())
        icon.hover()
        pg.wait_for_timeout(800)
        tip = pg.evaluate("""() => Array.from(document.querySelectorAll('.el-tooltip__popper, .popper__arrow'))
            .filter(e => e.offsetParent !== null).map(e => (e.innerText||'').trim()).filter(Boolean)""")
        print("hover tips:", tip)
        icon.click()
        pg.wait_for_timeout(2500)
        state = pg.evaluate(
            """() => {
              const vis = el => { const r = el.getBoundingClientRect(); const s = getComputedStyle(el);
                return r.width>0 && r.height>0 && s.display!=='none' && s.visibility!=='hidden' && s.opacity!=='0'; };
              const items = [];
              document.querySelectorAll('.el-dropdown-menu, .el-popover, .el-dialog, .el-drawer, .el-select-dropdown, .el-menu, [class*=panel], [class*=popup]').forEach(el => {
                if (!vis(el)) return;
                items.push({cls: String(el.className), text: (el.innerText||'').trim().slice(0,1500),
                            html: el.outerHTML.slice(0,3000)});
              });
              return items;
            }"""
        )
        with open("work/refresh_probe.json", "w", encoding="utf-8") as f:
            json.dump({"tips": tip, "panels": state, "requests": reqs}, f, ensure_ascii=False, indent=1)
        print("panels:", len(state), "requests:", len(reqs))
        return 0


if __name__ == "__main__":
    sys.exit(main())
