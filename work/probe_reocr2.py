# -*- coding: utf-8 -*-
"""重识别并抓响应体，确认结果落点。"""
import json
import sys
import time

from playwright.sync_api import sync_playwright

PAGE = int(sys.argv[1]) if len(sys.argv) > 1 else 2
BASE = ("http://www.msqonline.com:85/#/ocrResult?pageNum=%d"
        "&imagsList=15&bookId=3892" % PAGE)


def main():
    events = []

    def on_response(r):
        if "/api/" not in r.url:
            return
        rec = {"t": round(time.time(), 2), "url": r.url, "status": r.status}
        if "manualReOCROne" in r.url or "readPageResult" in r.url:
            try:
                body = r.text()
                rec["body_len"] = len(body)
                rec["body"] = body[:30000]
            except Exception as e:
                rec["err"] = str(e)
        events.append(rec)

    with sync_playwright() as p:
        b = p.chromium.connect_over_cdp("http://127.0.0.1:9222")
        pg = next(pg for c in b.contexts for pg in c.pages if "ocrResult" in pg.url)
        pg.on("response", on_response)
        pg.goto(BASE)
        pg.wait_for_timeout(2500)
        pg.locator(".image-tools.viewer i.el-icon-refresh").first.click()
        dlg = pg.locator(".el-dialog", has_text="检测模型").first
        dlg.wait_for(state="visible", timeout=10000)
        dlg.locator("button", has_text="确 定").first.click()
        t0 = time.time()
        done = False
        while time.time() - t0 < 180:
            pg.wait_for_timeout(2000)
            if any("manualReOCROne" in e["url"] and e.get("body") for e in events):
                # 等 UI 收尾
                pg.wait_for_timeout(3000)
                done = True
                break
        info = pg.evaluate("""() => ({
            body: document.body.innerText.slice(0, 400),
            dialogs: Array.from(document.querySelectorAll('.el-dialog')).filter(d => d.offsetParent !== null).map(d => d.innerText.slice(0,300)),
            loading: !!Array.from(document.querySelectorAll('.el-loading-mask')).find(m => m.offsetParent !== null),
        })""")
        with open("work/reocr_body_%d.json" % PAGE, "w", encoding="utf-8") as f:
            json.dump({"events": events, "ui": info, "done": done}, f, ensure_ascii=False, indent=1)
        print("done:", done, "events:", len(events))
        for e in events:
            print(e["url"], e["status"], e.get("body_len"))
        return 0


if __name__ == "__main__":
    sys.exit(main())
