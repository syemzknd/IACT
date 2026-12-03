# -*- coding: utf-8 -*-
"""page_ops.py —— 古籍标注编辑器的读写封装。

平台一页 = Vue 组件 TexttoImage.lines[].words[]；
画布 = shardingadJustments.canvas（Fabric.js），每个字框/列框都是一个 rect。
本模块只做「读状态 / 导航 / 点按钮」，不改数据。
"""
from __future__ import annotations

import json
import time
from urllib.parse import quote

from .lib.log import info, warn

# 在页面里查找 Vue 组件：返回 lines 数组（155 字）
JS_GET_LINES = """() => {
  const root = document.querySelector('#app').__vue__;
  const seen = new Set(); let vm = null;
  (function walk(v, d) {
    if (!v || seen.has(v) || d > 18) return; seen.add(v);
    const dd = v.$data || {};
    if ('lines' in dd && 'the_word_change' in dd) vm = v;
    (v.$children || []).forEach(c => walk(c, d + 1));
  })(root, 0);
  if (!vm) return null;
  const lines = vm.lines.map((ln, li) => ({
    li,
    position: ln.position,
    words: (ln.words || []).map((w, wi) => ({
      wi,
      text: w.text, wordFlag: w.wordFlag, orderNumber: w.orderNumber,
      position: w.position, score: w.score, id: w.id, databaseId: w.databaseId,
      left: w.left, top: w.top, width: w.width, height: w.height,
      isNew: w.isNew, choices: w.choices
    }))
  }));
  return { nLines: lines.length, nWords: lines.reduce((s, l) => s + l.words.length, 0), lines };
}"""

JS_GET_FABRIC = """() => {
  const root = document.querySelector('#app').__vue__;
  const seen = new Set(); let vm = null;
  (function walk(v, d) {
    if (!v || seen.has(v) || d > 18) return; seen.add(v);
    const dd = v.$data || {};
    if ((v.$options && v.$options.name === 'shardingadJustments') ||
        (dd.canvas && typeof dd.canvas.getObjects === 'function' && dd.canvas.getObjects().length > 0)) vm = v;
    (v.$children || []).forEach(c => walk(c, d + 1));
  })(root, 0);
  if (!vm) return null;
  const vt = vm.canvas.viewportTransform || [1,0,0,1,0,0];
  return {
    width: vm.canvas.width, height: vm.canvas.height,
    viewportTransform: vt,
    objects: vm.canvas.getObjects().map((o, i) => ({
      i, type: o.type, stroke: String(o.stroke || ''),
      left: o.left, top: o.top,
      w: o.width * (o.scaleX || 1), h: o.height * (o.scaleY || 1),
      dataType: o.data && o.data.type,
      text: o.data && o.data.data && o.data.data.text,
      wordFlag: o.data && o.data.data && o.data.data.wordFlag
    }))
  };
}"""

JS_PAGE_STATES = """() => {
  const root = document.querySelector('#app').__vue__;
  const seen = new Set(); let vm = null;
  (function walk(v, d) {
    if (!v || seen.has(v) || d > 18) return; seen.add(v);
    const dd = v.$data || {};
    if ('pageStateList' in dd) vm = v;
    (v.$children || []).forEach(c => walk(c, d + 1));
  })(root, 0);
  if (!vm) return null;
  return {
    bookPageStatus: vm.bookPageStatus,
    pageNum: vm.pageNum,
    pages: (vm.pageStateList || []).map(p => ({
      n: p.pageCount, state: p.pageProofreadState, approve: p.pageApproveState, file: p.fileName
    }))
  };
}"""


def page_url(cfg: dict, page_num: int) -> str:
    title = quote(cfg.get("book_title") or "")
    return (f"{cfg['base_url']}/#/ocrResult?pageNum={page_num}"
            f"&imagsList={cfg.get('image_list')}&bookId={cfg.get('book_id')}&title={title}")


def open_page(page, cfg: dict, page_num: int) -> None:
    url = page_url(cfg, page_num)
    try:
        page.goto(url, wait_until="domcontentloaded", timeout=60000)
    except Exception as e:
        warn(f"[page] 打开第 {page_num} 页超时：{e}")
    # 等 Vue 数据集出现
    t0 = time.time()
    while time.time() - t0 < int(cfg.get("page_timeout_sec", 60)):
        try:
            ok = page.evaluate("""() => {
              const root = document.querySelector('#app') && document.querySelector('#app').__vue__;
              if (!root) return false;
              const seen = new Set(); let found = false;
              (function walk(v, d) {
                if (!v || seen.has(v) || d > 18) return; seen.add(v);
                const dd = v.$data || {};
                if ('lines' in dd && 'the_word_change' in dd) found = true;
                (v.$children || []).forEach(c => walk(c, d + 1));
              })(root, 0);
              return found;
            }""")
            if ok:
                break
        except Exception:
            pass
        page.wait_for_timeout(800)
    page.wait_for_timeout(int(cfg.get("action_delay_ms", 700)))


def get_lines(page):
    return page.evaluate(JS_GET_LINES)


def get_fabric(page):
    return page.evaluate(JS_GET_FABRIC)


def get_page_states(page):
    return page.evaluate(JS_PAGE_STATES)


def click_return(page, cfg: dict) -> None:
    """『返回』——按用户说明：编辑完直接点返回（保存并退出编辑区）。"""
    btn = page.get_by_role("button", name="返回")
    if not btn.count():
        btn = page.locator("button:has-text('返回')")
    btn.first.click()
    page.wait_for_timeout(int(cfg.get("action_delay_ms", 700)))


def click_save(page, cfg: dict) -> bool:
    """『保存结果 / 更新结果』按钮（备用保存方式）。"""
    for name in ("保存结果", "更新结果"):
        btn = page.get_by_role("button", name=name)
        if btn.count():
            btn.first.click()
            page.wait_for_timeout(int(cfg.get("action_delay_ms", 700)))
            return True
    return False


def dismiss_overlays(page, max_wait: int = 130) -> None:
    """关掉可能挡住页面的说明弹窗（登录后偶发）；没有弹窗时立即返回。"""
    try:
        present = page.evaluate("""() => {
          const t = document.body.innerText || '';
          const vis = [...document.querySelectorAll('.el-dialog__wrapper')]
            .some(d => d.offsetParent !== null);
          return vis || /我已阅读完整|更新内容/.test(t);
        }""")
    except Exception:
        present = False
    if not present:
        return
    for sel in (".el-dialog__headerbtn", ".el-dialog__close"):
        try:
            el = page.locator(sel).first
            if el.count() and el.is_visible():
                el.click(timeout=1500)
                page.wait_for_timeout(500)
                return
        except Exception:
            continue
    try:
        btn = page.get_by_role("button", name="我已阅读完整")
        if btn.count():
            t0 = time.time()
            while time.time() - t0 < max_wait:
                if btn.first.is_enabled():
                    btn.first.click(timeout=2000)
                    page.wait_for_timeout(500)
                    return
                page.wait_for_timeout(3000)
    except Exception:
        pass


def dump_lines_summary(lines) -> str:
    if not lines:
        return "(无数据)"
    parts = []
    for ln in lines["lines"]:
        txt = "".join(w["text"] or "□" for w in ln["words"])
        parts.append(f"L{ln['li']}({len(ln['words'])}):{txt}")
    return " | ".join(parts)
