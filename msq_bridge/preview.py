# -*- coding: utf-8 -*-
"""把 page JSON 画成可核对的离线 HTML。"""
from __future__ import annotations

import html
import json
from pathlib import Path

from .page_model import _num, _sorted_words


def build_html(page: dict, image_path: str | Path, title: str = "标注预览") -> str:
    w = _num(page.get("width")) or 1
    h = _num(page.get("height")) or 1
    img = Path(image_path)
    try:
        src = img.resolve().as_uri()
    except ValueError:
        src = str(img)

    lines = sorted(page.get("lines") or [],
                   key=lambda l: (l.get("indexSort") is None,
                                  _num(l.get("indexSort"))))
    boxes, labels = [], []
    for li, line in enumerate(lines):
        for wi, word in enumerate(_sorted_words(line)):
            x, y = _num(word.get("left")), _num(word.get("top"))
            bw, bh = _num(word.get("width")), _num(word.get("height"))
            text = html.escape(word.get("text") or "")
            cls = "empty" if not text else ("doubt" if word.get("undis") else "")
            boxes.append(
                f'<div class="box {cls}" style="left:{x / w * 100:.4f}%;'
                f'top:{y / h * 100:.4f}%;width:{bw / w * 100:.4f}%;'
                f'height:{bh / h * 100:.4f}%" title="第{li + 1}列 第{wi + 1}字：{text}">'
                f'<span>{text}</span></div>')
            labels.append(f'<td>{li + 1}</td><td>{wi + 1}</td>'
                          f'<td class="ch">{text}</td>'
                          f'<td>{x:.0f},{y:.0f},{bw:.0f}×{bh:.0f}</td>')

    return f"""<!doctype html>
<html lang="zh"><head><meta charset="utf-8">
<title>{html.escape(title)}</title>
<style>
  :root {{ --line: #d33; }}
  body {{ margin: 0; font: 14px/1.5 "Microsoft YaHei", sans-serif;
         background: #f4f1e8; color: #222; }}
  header {{ padding: 10px 16px; background: #fff; border-bottom: 1px solid #ddd;
           position: sticky; top: 0; z-index: 10; }}
  main {{ display: flex; gap: 16px; padding: 16px; align-items: flex-start; }}
  .stage {{ position: relative; flex: 0 0 auto; max-width: 62vw;
           box-shadow: 0 2px 12px rgba(0,0,0,.15); }}
  .stage img {{ display: block; width: 100%; height: auto; }}
  .box {{ position: absolute; border: 1px solid rgba(200,30,30,.65);
         box-sizing: border-box; }}
  .box span {{ position: absolute; left: 0; top: 0; font-size: 10px;
              color: #c00; background: rgba(255,255,255,.75); line-height: 1; }}
  .box.empty {{ border-color: #0a0; background: rgba(0,160,0,.12); }}
  .box.doubt {{ border-color: #e80; background: rgba(255,150,0,.2); }}
  .side {{ flex: 1 1 320px; max-height: 86vh; overflow: auto; background: #fff;
          border: 1px solid #ddd; }}
  table {{ border-collapse: collapse; width: 100%; }}
  th, td {{ border-bottom: 1px solid #eee; padding: 2px 6px; font-size: 12px; }}
  th {{ position: sticky; top: 0; background: #faf7ef; }}
  td.ch {{ font-size: 16px; }}
  .bar {{ font-size: 12px; color: #666; margin-top: 4px; }}
</style></head>
<body>
<header><strong>{html.escape(title)}</strong>
  <div class="bar">页面 {w:.0f}×{h:.0f} ｜ {len(lines)} 列 ｜
  {sum(len(_sorted_words(l)) for l in lines)} 字框（绿色=空框，橙色=存疑）</div>
</header>
<main>
  <div class="stage"><img src="{src}" alt="page">
    {''.join(boxes)}
  </div>
  <div class="side"><table>
    <thead><tr><th>列</th><th>序</th><th>字</th><th>框(x,y,w×h)</th></tr></thead>
    <tbody>{''.join(f'<tr>{x}</tr>' for x in labels)}</tbody>
  </table></div>
</main>
</body></html>"""


def write_preview(page: dict, image_path, out_html, title="标注预览"):
    Path(out_html).write_text(build_html(page, image_path, title), encoding="utf-8")
    return out_html
