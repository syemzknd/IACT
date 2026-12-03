# -*- coding: utf-8 -*-
"""在第 N 页执行平台自带「重新识别」(V2 不增强)，抓接口与返回。"""
import json
import sys
import time

from playwright.sync_api import sync_playwright

PAGE = int(sys.argv[1]) if len(sys.argv) > 1 else 2
BASE = ("http://www.msqonline.com:85/#/ocrResult?pageNum=%d"
        "&imagsList=15&bookId=3892" % PAGE)


def main():
    reqs = []
    with sync_playwright() as p:
        b = p.chromium.connect_over_cdp("http://127.0.0.1:9222")
        pg = next(pg for c in b.contexts for pg in c.pages if "ocrResult" in pg.url)
        pg.on("request", lambda r: reqs.append({
            "t": round(time.time(), 2), "method": r.method, "url": r.url,
            "post": (r.post_data or "")[:4000]}))
        pg.on("response", lambda r: reqs.append({
            "t": round(time.time(), 2), "method": "RESP", "url": r.url,
            "status": r.status}) if "/api/" in r.url else None)

        pg.goto(BASE)
        pg.wait_for_timeout(3000)
        print("url:", pg.url)

        icon = pg.locator(".image-tools.viewer i.el-icon-refresh").first
        icon.click()
        dlg = pg.locator(".el-dialog", has_text="检测模型").first
        dlg.wait_for(state="visible", timeout=10000)
        sel = dlg.evaluate("""el => {
          const out = {};
          el.querySelectorAll('.model-box').forEach(g => {
            const lab = (g.querySelector(':scope > span')||{}).innerText || '';
            const c = Array.from(g.querySelectorAll('label.el-radio.is-checked')).map(r => (r.innerText||'').trim());
            if (lab.trim()) out[lab.trim()] = c;
          });
          return out;
        }""")
        print("selected:", json.dumps(sel, ensure_ascii=False))

        dlg.locator("button", has_text="确 定").first.click()
        print("confirmed, waiting...")
        t0 = time.time()
        while time.time() - t0 < 180:
            pg.wait_for_timeout(3000)
            busy = pg.evaluate("""() => {
              const m = document.querySelector('.el-loading-mask');
              const vis = m && m.offsetParent !== null && getComputedStyle(m).display !== 'none';
              const dlg = document.querySelector('.el-dialog');
              const dlgOpen = dlg && dlg.offsetParent !== null;
              return {loading: !!vis, dialog: !!dlgOpen, body: document.body.innerText.slice(0,200)};
            }""")
            apis = [r for r in reqs if "/api/" in r["url"]]
            if not busy["loading"] and not busy["dialog"] and apis:
                if time.time() - t0 > 8:
                    break
        pg.wait_for_timeout(2000)
        with open("work/reocr_probe_%d.json" % PAGE, "w", encoding="utf-8") as f:
            json.dump(reqs, f, ensure_ascii=False, indent=1)
        print("requests:", len(reqs), "api:", sum('/api/' in r['url'] for r in reqs))
        print("url now:", pg.url)
        return 0


if __name__ == "__main__":
    sys.exit(main())
