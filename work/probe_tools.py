# -*- coding: utf-8 -*-
"""列出底部工具栏的图标与提示。"""
import json
import sys

from playwright.sync_api import sync_playwright


def main():
    with sync_playwright() as p:
        b = p.chromium.connect_over_cdp("http://127.0.0.1:9222")
        pg = next(pg for c in b.contexts for pg in c.pages if "ocrResult" in pg.url)
        pg.wait_for_timeout(1000)
        data = pg.evaluate(
            """() => {
              const pick = sel => Array.from(document.querySelectorAll(sel)).map(el => {
                const r = el.getBoundingClientRect();
                return {tag: el.tagName, cls: String(el.className), title: el.getAttribute('title'),
                        text: (el.innerText||'').trim().slice(0,60), html: el.outerHTML.slice(0,400),
                        x: Math.round(r.x), y: Math.round(r.y), w: Math.round(r.width), h: Math.round(r.height)};
              });
              const tooltips = Array.from(document.querySelectorAll('.el-tooltip')).map(el => ({
                  cls: String(el.className), content: el.getAttribute('content') || el.getAttribute('aria-describedby'),
                  text: (el.innerText||'').trim().slice(0,40), x: Math.round(el.getBoundingClientRect().x),
                  y: Math.round(el.getBoundingClientRect().y), html: el.outerHTML.slice(0,300)}));
              return {left: pick('.image-tools.viewer i, .image-tools.viewer [class*=el-icon]'),
                      tooltips: tooltips.slice(0,80),
                      left_html: (document.querySelector('.image-tools.viewer')||{}).outerHTML || ''};
            }"""
        )
        with open("work/tools_probe.json", "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
        print("left icons:", len(data["left"]), "tooltips:", len(data["tooltips"]))
        return 0


if __name__ == "__main__":
    sys.exit(main())
