# -*- coding: utf-8 -*-
"""只读探针：连上已登录的 Edge，列出标注页工具栏按钮/刷新菜单。"""
import json
import sys

from playwright.sync_api import sync_playwright


def main():
    with sync_playwright() as p:
        b = p.chromium.connect_over_cdp("http://127.0.0.1:9222")
        pages = [pg for c in b.contexts for pg in c.pages]
        for i, pg in enumerate(pages):
            print(f"[page {i}] {pg.url}  title={pg.title()!r}")
        target = None
        for pg in pages:
            if "ocrResult" in pg.url:
                target = pg
                break
        if not target:
            print("NO ocrResult page")
            return 1
        target.wait_for_timeout(2000)
        info = target.evaluate(
            """() => {
              const out = {buttons: [], hits: [], bottom: null};
              document.querySelectorAll('button, [role=button], .el-button, [class*=btn], [class*=tool]').forEach(el => {
                const r = el.getBoundingClientRect();
                const t = (el.innerText || el.getAttribute('title') || el.getAttribute('aria-label') || '').trim();
                if (t) out.buttons.push({tag: el.tagName, cls: el.className, text: t.slice(0,40),
                                         title: el.getAttribute('title'), x: Math.round(r.x), y: Math.round(r.y),
                                         w: Math.round(r.width), h: Math.round(r.height)});
              });
              const all = Array.from(document.querySelectorAll('*'));
              for (const el of all) {
                const t = (el.getAttribute && (el.getAttribute('title') || el.getAttribute('aria-label'))) || '';
                const own = Array.from(el.childNodes).filter(n => n.nodeType === 3).map(n => n.textContent).join('').trim();
                const s = t || own;
                if (/重新识别|识别|刷新|重识别|方案/.test(s)) {
                  const r = el.getBoundingClientRect();
                  out.hits.push({tag: el.tagName, cls: String(el.className).slice(0,80), text: s.slice(0,60),
                                 x: Math.round(r.x), y: Math.round(r.y), w: Math.round(r.width), h: Math.round(r.height)});
                }
              }
              const vh = innerHeight, vw = innerWidth;
              const bl = [];
              document.querySelectorAll('*').forEach(el => {
                const r = el.getBoundingClientRect();
                if (r.width > 0 && r.height > 0 && r.x < 260 && r.y > vh - 220)
                  bl.push({tag: el.tagName, cls: String(el.className).slice(0,60),
                           text: (el.innerText||'').trim().slice(0,40),
                           title: el.getAttribute('title'), x: Math.round(r.x), y: Math.round(r.y),
                           w: Math.round(r.width), h: Math.round(r.height)});
              });
              out.bottom = bl.slice(0, 120);
              out.tools_html = Array.from(document.querySelectorAll('.tools-box, .image-tools, [class*=tool]'))
                  .map(e => e.outerHTML.slice(0, 6000));
              out.size = [vw, vh];
              return out;
            }"""
        )
        out = "work/ui_probe.json"
        with open(out, "w", encoding="utf-8") as f:
            json.dump(info, f, ensure_ascii=False, indent=1)
        print("written", out)
        return 0


if __name__ == "__main__":
    sys.exit(main())
