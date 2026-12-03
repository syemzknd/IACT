# -*- coding: utf-8 -*-
"""annotate.py —— 单页自动标注。

流程（与平台四步一致，机器先做一遍）：
  1. 打开页，读取 lines / fabric
  2. 短语级纠错（只在整页文字序列里命中固定错词，避免逐字误改）
  3. 字框体检（重叠 / 异常尺寸）
  4. 保存结果 + 返回（按用户说明：编辑完直接点返回；保存结果作为兜底）
  5. 回读校验：改动确实落库才算成功，否则报错停止
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from . import page_ops
from .lib.log import info, warn

# 文本纠错原则（重要）：
# 培训要求「原书是哪个字就录哪个字」。实测原书大量使用俗写/异体（芳、擯、木、九、立…），
# 机器 OCR 多数是忠于原书的。按“医学正字”做词典替换会把对的改错，故默认不做任何文本替换。
# 只有当「图像证据」明确显示是另一个字形时才允许改字（后续按字裁图人工/模型复核再启用）。
PHRASE_FIXES: list[tuple[str, str]] = []


def find_phrase_fixes(lines: dict) -> list[dict]:
    """在每列文字里匹配固定错词，返回 [(li, wi, old, new), ...]。"""
    fixes = []
    for ln in lines["lines"]:
        chars = [w["text"] or "" for w in ln["words"]]
        s = "".join(chars)
        for old, new in PHRASE_FIXES:
            if len(old) != len(new):
                continue
            start = 0
            while True:
                pos = s.find(old, start)
                if pos < 0:
                    break
                # 映射字符偏移到 word 下标（每个 word 默认 1 字）
                fixes.append({"li": ln["li"], "wi_start": pos, "old": old, "new": new})
                start = pos + 1
    return fixes


def apply_fixes(page, fixes: list[dict]) -> int:
    """把纠错写入 Vue lines + Fabric word.data（同一引用则同步）。返回改动字数。"""
    if not fixes:
        return 0
    payload = []
    for f in fixes:
        for k, ch in enumerate(f["new"]):
            payload.append({"li": f["li"], "wi": f["wi_start"] + k, "text": ch})
    page.evaluate("""(payload) => {
      const root = document.querySelector('#app') && document.querySelector('#app').__vue__;
      if (!root) return {ok:false, why:'no app'};
      const seen = new Set(); let mainVm=null, canvasVm=null;
      (function walk(v, d) {
        if (!v || seen.has(v) || d > 18) return; seen.add(v);
        const dd = v.$data || {};
        if ('lines' in dd && 'the_word_change' in dd) mainVm = v;
        if ((v.$options && v.$options.name === 'shardingadJustments') ||
            (dd.canvas && typeof dd.canvas.getObjects === 'function' && dd.canvas.getObjects().length > 0)) canvasVm = v;
        (v.$children || []).forEach(c => walk(c, d + 1));
      })(root, 0);
      if (!mainVm) return {ok:false, why:'no lines vm'};
      const byId = {};
      if (canvasVm) {
        canvasVm.canvas.getObjects().forEach(o => {
          if (o.data && o.data.type === 'word' && o.data.data) byId[o.data.data.id] = o;
        });
      }
      let changed = 0;
      payload.forEach(p => {
        const w = mainVm.lines[p.li] && mainVm.lines[p.li].words[p.wi];
        if (!w) return;
        if (w.text !== p.text) { w.text = p.text; changed++; }
        if (byId[w.id]) byId[w.id].data.data.text = p.text;
      });
      mainVm.$forceUpdate();
      if (canvasVm && canvasVm.canvas.requestRenderAll) canvasVm.canvas.requestRenderAll();
      return {ok:true, changed};
    }""", payload)
    return len(payload)


def box_report(lines: dict, fabric: dict) -> dict:
    """字框体检：重叠、异常尺寸、行列数量。"""
    words = []
    for o in (fabric or {}).get("objects", []):
        if o.get("dataType") == "word":
            words.append(o)
    overlaps = []
    for i in range(len(words)):
        for j in range(i + 1, len(words)):
            a, b = words[i], words[j]
            x1 = max(a["left"], b["left"]); y1 = max(a["top"], b["top"])
            x2 = min(a["left"] + a["w"], b["left"] + b["w"])
            y2 = min(a["top"] + a["h"], b["top"] + b["h"])
            inter = max(0, x2 - x1) * max(0, y2 - y1)
            uni = a["w"] * a["h"] + b["w"] * b["h"] - inter
            iou = inter / uni if uni > 0 else 0
            if iou > 0.25:
                overlaps.append({"a": a.get("text"), "b": b.get("text"), "iou": round(iou, 2)})
    tiny = [w for w in words if w["w"] < 8 or w["h"] < 8]
    return {
        "nWords": len(words),
        "nLines": (lines or {}).get("nLines", 0),
        "overlaps": overlaps[:20],
        "nOverlap": len(overlaps),
        "nTiny": len(tiny),
        "tiny": [{"text": t.get("text"), "w": round(t["w"], 1), "h": round(t["h"], 1)} for t in tiny[:10]],
    }


def save_and_return(page, cfg: dict) -> dict:
    """保存当前步骤草稿 + 返回；以 proofread/PageResult 接口响应判定是否真正落库。"""
    try:
        page.on("dialog", lambda d: d.accept())
    except Exception:
        pass

    resp = None
    saved = False
    try:
        with page.expect_response(lambda r: "proofread/PageResult" in r.url, timeout=20000) as ri:
            saved = page_ops.click_save(page, cfg)
        resp = ri.value
    except Exception as e:
        warn(f"[annotate] 未捕获到保存接口响应（{e}），改在『返回』时捕获")

    if resp is None:
        try:
            with page.expect_response(lambda r: "proofread/PageResult" in r.url, timeout=20000) as ri:
                page_ops.click_return(page, cfg)
            resp = ri.value
        except Exception as e:
            raise RuntimeError(f"保存接口未响应：{e}")

    body = None
    try:
        body = resp.json()
    except Exception:
        pass
    code = body.get("code") if isinstance(body, dict) else None
    msg = body.get("msg") if isinstance(body, dict) else None
    info(f"[annotate] 保存响应 status={resp.status} code={code} msg={msg}")
    if resp.status != 200 or (code not in (None, 200)):
        raise RuntimeError(f"保存接口失败 status={resp.status} code={code} msg={msg}")

    if saved:
        page_ops.click_return(page, cfg)
    return {"status": resp.status, "code": code, "msg": msg}


def read_page_again(page, cfg: dict, page_num: int) -> dict | None:
    page_ops.open_page(page, cfg, page_num)
    return page_ops.get_lines(page)


def verify_after_save(page, cfg: dict, page_num: int, expected_texts: dict) -> bool:
    """expected_texts: {(li,wi): text}。回读后逐一核对。"""
    lines = read_page_again(page, cfg, page_num)
    if not lines:
        return False
    for (li, wi), text in expected_texts.items():
        try:
            got = lines["lines"][li]["words"][wi]["text"]
        except Exception:
            return False
        if got != text:
            warn(f"[annotate] 校验失败 L{li}W{wi}: 期望 {text!r} 实得 {got!r}")
            return False
    return True


def verify_page_state(page, cfg: dict, page_num: int) -> str | None:
    """保存后重开该页，读页面状态：应不再是 *_QUEUED。"""
    page_ops.open_page(page, cfg, page_num)
    st = page_ops.get_page_states(page)
    if not st:
        return None
    for p in st.get("pages", []):
        if p.get("n") == page_num:
            return p.get("state")
    return None


def annotate_page(page, cfg: dict, page_num: int) -> dict:
    """自动标注一页并保存。返回报告；异常会抛出，由上层停止。"""
    page_ops.dismiss_overlays(page)
    page_ops.open_page(page, cfg, page_num)
    lines = page_ops.get_lines(page)
    if not lines:
        raise RuntimeError(f"第 {page_num} 页读取不到 lines")
    fabric = page_ops.get_fabric(page)
    report = {"page": page_num, "nLines": lines["nLines"], "nWords": lines["nWords"]}

    fixes = find_phrase_fixes(lines)
    changed = apply_fixes(page, fixes)
    report["phraseFixes"] = [f"{f['old']}→{f['new']}" for f in fixes]
    report["changedChars"] = changed
    if fixes:
        info(f"第 {page_num} 页纠错：{report['phraseFixes']}")

    report["boxes"] = box_report(lines, fabric)
    if report["boxes"]["nOverlap"]:
        warn(f"第 {page_num} 页有 {report['boxes']['nOverlap']} 处框重叠，请人工复核")

    # 低分字：不改，只标记，供人工/后续图像复核
    low = []
    for ln in lines["lines"]:
        for w in ln["words"]:
            if (w.get("score") or 100) < 60:
                low.append({"li": ln["li"], "wi": w["wi"], "text": w.get("text"),
                            "score": w.get("score")})
    report["lowConfidence"] = low
    if low:
        warn(f"第 {page_num} 页有 {len(low)} 个低分字（<60），未改动，建议复核")

    # 期望回读的文本
    expect = {}
    for f in fixes:
        for k, ch in enumerate(f["new"]):
            expect[(f["li"], f["wi_start"] + k)] = ch

    save_res = save_and_return(page, cfg)
    report["save"] = save_res
    report["saved"] = True

    # 保存的是当前步骤草稿；页面状态要到「确认结果」才变，这里只记录不报错
    st = verify_page_state(page, cfg, page_num)
    report["pageState"] = st

    if expect:
        ok = verify_after_save(page, cfg, page_num, expect)
        report["verified"] = ok
        if not ok:
            raise RuntimeError(f"第 {page_num} 页保存后回读校验失败（改动未落库）")
    else:
        report["verified"] = None

    info(f"第 {page_num} 页完成：改动 {changed} 字，状态={st}，校验={report['verified']}")
    return report
