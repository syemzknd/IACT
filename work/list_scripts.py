# -*- coding: utf-8 -*-
"""列出编辑器页面实际加载的脚本。"""
import json

from playwright.sync_api import sync_playwright

with sync_playwright() as p:
    b = p.chromium.connect_over_cdp("http://127.0.0.1:9222")
    pg = next(pg for c in b.contexts for pg in c.pages if "ocrResult" in pg.url)
    urls = pg.evaluate("""() => performance.getEntriesByType('resource')
        .map(e => e.name).filter(u => u.endsWith('.js'))""")
    with open("work/loaded_scripts.json", "w", encoding="utf-8") as f:
        json.dump(urls, f, ensure_ascii=False, indent=1)
    print(len(urls))
