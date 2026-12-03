# -*- coding: utf-8 -*-
"""inspect.py —— 按 Fabric 字框的屏幕坐标截取单字（含原图），供核对原书字形。

用法：
    python -m msq_auto.inspect --page 2 --words 6,21,49,87,97,104,142
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

from . import page_ops
from .lib.browser import BrowserSession
from .lib.config import load_config
from .lib.log import info, set_log_file
from .login import dismiss_update_modal, is_logged_in

JS_CANVAS_INFO = """() => {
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
  const c = vm.canvas;
  const el = document.querySelector('#canvasImg') || document.querySelector('canvas.lower-canvas');
  const r = el.getBoundingClientRect();
  return {
    vt: c.viewportTransform, w: c.width, h: c.height,
    rect: {x: r.x, y: r.y, w: r.width, h: r.height},
    words: c.getObjects().filter(o => o.data && o.data.type === 'word').map(o => ({
      id: o.data.data.id, text: o.data.data.text, flag: o.data.data.wordFlag,
      left: o.left, top: o.top, w: o.width * (o.scaleX || 1), h: o.height * (o.scaleY || 1)
    }))
  };
}"""


def shot_clip(page, clip: dict, path: Path) -> bool:
    try:
        page.screenshot(path=str(path), clip={
            "x": max(0, clip["x"]), "y": max(0, clip["y"]),
            "width": max(1, clip["w"]), "height": max(1, clip["h"]),
        })
        return True
    except Exception as e:
        info(f"截图失败：{e}")
        return False


def main(argv=None):
    ap = argparse.ArgumentParser(prog="msq_auto.inspect")
    ap.add_argument("--page", type=int, default=2)
    ap.add_argument("--words", default="")
    args = ap.parse_args(argv)
    cfg = load_config()
    set_log_file(Path(cfg["log_dir"]) / f"inspect_{args.page}.log")
    want = [int(x) for x in args.words.replace("，", ",").split(",") if x.strip()]

    with BrowserSession(cfg, minimized=True, label="inspect") as (ctx, page):
        page.goto(cfg["base_url"] + "/#/galleryList", wait_until="domcontentloaded", timeout=60000)
        page.wait_for_timeout(1200)
        if not is_logged_in(page, cfg):
            raise SystemExit("未登录")
        dismiss_update_modal(page)
        page_ops.open_page(page, cfg, args.page)
        inf = page.evaluate(JS_CANVAS_INFO)
        if not inf:
            raise SystemExit("取不到 canvas")
        outdir = Path(cfg["output_dir"]) / "inspect" / f"p{args.page}"
        outdir.mkdir(parents=True, exist_ok=True)
        (outdir / "canvas_info.json").write_text(json.dumps(inf, ensure_ascii=False, indent=1), encoding="utf-8")

        rect = inf["rect"]; vt = inf["vt"]
        for gi in want:
            if gi >= len(inf["words"]):
                continue
            w = inf["words"][gi]
            x = rect["x"] + (w["left"] + vt[4]) * (vt[0] or 1)
            y = rect["y"] + (w["top"] + vt[5]) * (vt[3] or 1)
            ww = w["w"] * (vt[0] or 1)
            hh = w["h"] * (vt[3] or 1)
            pad = 6
            clip = {"x": x - pad, "y": y - pad, "w": ww + pad * 2, "h": hh + pad * 2}
            raw = outdir / f"_w{gi}.png"
            if shot_clip(page, clip, raw):
                try:
                    im = Image.open(raw).convert("RGB")
                    im = im.resize((im.width * 8, im.height * 8), Image.LANCZOS)
                    im.save(outdir / f"w{gi}_{w['text']}.png")
                except Exception as e:
                    info(f"放大失败：{e}")
            info(f"#{gi} {w['text']} ({w['flag']}) screen=({x:.0f},{y:.0f},{ww:.0f}x{hh:.0f})")
        info(f"输出目录: {outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
