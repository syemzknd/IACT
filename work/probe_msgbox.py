# -*- coding: utf-8 -*-
"""列出当前可见弹窗文本与按钮。"""
import json
import sys

from playwright.sync_api import sync_playwright

CLICK = sys.argv[1] if len(sys.argv) > 1 else ""


def main():
    with sync_playwright() as p:
        b = p.chromium.connect_over_cdp("http://127.0.0.1:9222")
        pg = next(pg for c in b.contexts for pg in c.pages if "ocrResult" in pg.url)
        boxes = pg.evaluate("""() => {
          const vis = el => { const r = el.getBoundingClientRect(); const s = getComputedStyle(el);
            return r.width>0 && r.height>0 && s.display!=='none' && s.visibility!=='hidden'; };
          return Array.from(document.querySelectorAll('.el-message-box, .el-dialog, .el-notification, .el-message'))
            .filter(vis).map(el => ({cls: String(el.className), text: (el.innerText||'').trim().slice(0,600),
              buttons: Array.from(el.querySelectorAll('button')).map(b => (b.innerText||'').trim())}));
        }""")
        with open("work/msgbox.json", "w", encoding="utf-8") as f:
            json.dump(boxes, f, ensure_ascii=False, indent=1)
        print(json.dumps(boxes, ensure_ascii=False, indent=1))
        if CLICK:
            btn = pg.locator(".el-message-box button", has_text=CLICK).first
            if btn.count():
                btn.click()
                pg.wait_for_timeout(1000)
                print("clicked", CLICK)
        return 0


if __name__ == "__main__":
    sys.exit(main())
