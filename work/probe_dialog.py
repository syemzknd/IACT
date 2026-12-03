# -*- coding: utf-8 -*-
"""读取刷新对话框的选项与当前选中值，然后取消。"""
import json
import sys

from playwright.sync_api import sync_playwright


def main():
    with sync_playwright() as p:
        b = p.chromium.connect_over_cdp("http://127.0.0.1:9222")
        pg = next(pg for c in b.contexts for pg in c.pages if "ocrResult" in pg.url)
        dlg = pg.locator(".el-dialog", has_text="检测模型").first
        print("dialog visible:", dlg.is_visible())
        data = dlg.evaluate(
            """el => {
              const groups = [];
              el.querySelectorAll('.el-radio-group, .model-box').forEach(g => {
                const label = (g.querySelector('span')||{}).innerText || '';
                const radios = Array.from(g.querySelectorAll('label.el-radio')).map(r => ({
                  text: (r.innerText||'').trim(),
                  checked: r.classList.contains('is-checked'),
                  value: (r.querySelector('input')||{}).value}));
                groups.push({label: label.trim(), radios});
              });
              return {groups, text: (el.innerText||'').trim().slice(0,800)};
            }"""
        )
        with open("work/dialog_state.json", "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
        print(json.dumps(data, ensure_ascii=False, indent=1))
        # 取消
        dlg.locator("button", has_text="取 消").first.click()
        pg.wait_for_timeout(500)
        print("cancelled")
        return 0


if __name__ == "__main__":
    sys.exit(main())
