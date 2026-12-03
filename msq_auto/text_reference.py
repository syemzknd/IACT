# -*- coding: utf-8 -*-
"""text_reference.py —— 参考原文整页对齐（自动纠错）。

用法：把原文放到 msq_auto/references/page_NN.txt（纯文本即可，标点会被忽略），
运行 python -m msq_auto.run --text-reference --pages 5。
只处理主文字列（Big）；等长替换自动提议，增删/错位升级。
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from statistics import median

import opencc

from . import api, reranker, variants

T2S = opencc.OpenCC("t2s")
CJK = re.compile(r"[㐀-鿿豈-﫿]")


def _key(c: str) -> str:
    return T2S.convert(c)


def _main_chars(result, page_num):
    page = result.get("page") or {}
    horizontal = page.get("direction") == "H"
    lines = list(page.get("lines") or [])
    lines.sort(key=(lambda l: (l.get("position") or [0])[0]) if not horizontal
               else (lambda l: (l.get("position") or [0, 0])[1]), reverse=not horizontal)
    out = []
    for li, line in enumerate(lines):
        ws = [w for w in (line.get("words") or []) if w.get("position")]
        ws.sort(key=lambda w: w["position"][1] if not horizontal else w["position"][0])
        for wi, w in enumerate(ws):
            if (w.get("wordFlag") or "Big") != "Big":
                continue
            t = (w.get("text") or "").strip()
            if len(t) != 1 or not CJK.match(t):
                continue
            out.append({"c": t, "page": page_num, "line": li, "wi": wi,
                        "pos": w["position"], "score": w.get("score")})
    return out


def _votes(models, pos, ch, mw, mh) -> int:
    """同位置有多少模型读出 ch（含异体）。"""
    cx = (pos[0] + pos[2]) / 2; cy = (pos[1] + pos[3]) / 2
    n = 0
    for m, ws in models.items():
        for w in ws:
            p = w["pos"]
            if abs((p[0] + p[2]) / 2 - cx) <= 0.6 * mw and \
                    abs((p[1] + p[3]) / 2 - cy) <= 0.6 * mh and \
                    (w["text"] == ch or variants.is_variant(w["text"], ch)):
                n += 1
                break
    return n


def _model_words(page_num, cfg):
    out = {}
    for m in (cfg.get("fuse_models") or [0, 1, 2, 4, 5]):
        path = Path(cfg.get("fuse_cache_dir") or "work/model_matrix") / f"p{page_num}_det{m}.json"
        if not path.exists():
            continue
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        words = []
        for l in (d.get("page") or {}).get("lines") or []:
            for w in l.get("words") or []:
                p = w.get("position"); t = (w.get("text") or "").strip()
                if p and len(t) == 1 and CJK.match(t):
                    words.append({"m": m, "text": t, "pos": p, "score": w.get("score") or 0})
        out[m] = words
    return out


def _region(prev, nxt, mw, mh):
    if prev and nxt:
        return [min(prev[0], nxt[0]) - 0.5 * mw, prev[3] - 0.3 * mh,
                max(prev[2], nxt[2]) + 0.5 * mw, nxt[1] + 0.3 * mh]
    if prev:
        return [prev[0] - 0.5 * mw, prev[1] - 0.5 * mh,
                prev[2] + 0.5 * mw, prev[3] + 2.5 * mh]
    if nxt:
        return [nxt[0] - 0.5 * mw, nxt[1] - 2.5 * mh,
                nxt[2] + 0.5 * mw, nxt[3] + 0.5 * mh]
    return None


def _inside(pos, reg):
    if not reg:
        return True
    cx = (pos[0] + pos[2]) / 2; cy = (pos[1] + pos[3]) / 2
    return reg[0] <= cx <= reg[2] and reg[1] <= cy <= reg[3]


def _segment_ops(page, chars, a, b, i1, i2, j1, j2, skip, confusable):
    """多字/不等长片段：二次对齐，拆成单字替换 + 缺字/多字。"""
    import difflib
    dec = []; structs = []; esc = []
    sa = a[i1:i2]; sb = b[j1:j2]
    sm = difflib.SequenceMatcher(None, _key(sa), _key(sb), autojunk=False)
    for tag, k1, k2, l1, l2 in sm.get_opcodes():
        gi1 = i1 + k1; gi2 = i1 + k2; gj1 = j1 + l1; gj2 = j1 + l2
        if tag == "equal":
            continue
        if tag == "insert":
            if (gj2 - gj1) > 6:
                esc.append({"page": page, "kind": "reference_gap",
                            "missing_len": gj2 - gj1, "reason": "参考跨度，非本页漏字"})
                continue
            prev = chars[gi1 - 1]["pos"] if gi1 > 0 else None
            nxt = chars[gi1]["pos"] if gi1 < len(chars) else None
            structs.append({"page": page, "kind": "insert", "missing": b[gj1:gj2],
                            "prev": prev, "next": nxt})
        elif tag == "delete":
            extra = [{"c": chars[i]["c"], "pos": chars[i]["pos"]}
                     for i in range(gi1, gi2)]
            structs.append({"page": page, "kind": "delete", "chars": extra})
        elif (k2 - k1) == (l2 - l1):
            proposals = []; ok = True
            for t in range(k2 - k1):
                old = a[gi1 + t]; new = b[gj1 + t]
                if old == new or (old, new) in skip:
                    continue
                if (old, new) in confusable or variants.is_trad_conversion(old, new):
                    proposals.append((t, old, new))
                elif _key(old) == _key(new):
                    # 异体字形：保留原书字形
                    continue
                else:
                    ok = False
                    break
            if not ok:
                esc.append({"page": page, "tag": tag, "page_seg": sa[k1:k2][:30],
                            "ref_seg": sb[l1:l2][:30], "reason": "含未知字对"})
                continue
            for t, old, new in proposals:
                ch = chars[gi1 + t]
                dec.append({"page": page, "pos": ch["pos"], "old": old, "new": new,
                            "reason": "参考原文对齐（已知混淆对）",
                            "evidence": [{"context_prev": k1, "context_next": k2,
                                          "score": ch["score"]}]})
        else:
            esc.append({"page": page, "tag": tag, "page_seg": sa[k1:k2][:30],
                        "ref_seg": sb[l1:l2][:30], "pos": chars[gi1]["pos"] if gi1 < len(chars) else None})
    return dec, structs, esc


def _gap_boxes(op, missing, mw, mh, horizontal):
    """缺字处有足够空隙时，按字数均分补框；空隙不够返回 None。"""
    prev = op.get("prev"); nxt = op.get("next")
    if not prev or not nxt:
        return None
    n = len(missing)
    if horizontal:
        gap = nxt[0] - prev[2]
        if gap >= 0.55 * mw * n:
            step = gap / n
            return [{"pos": [prev[2] + i * step, min(prev[1], nxt[1]),
                             prev[2] + (i + 1) * step, max(prev[3], nxt[3])],
                     "text": c, "flag": "Big", "score": 80}
                    for i, c in enumerate(missing)]
    else:
        gap = nxt[1] - prev[3]
        if gap >= 0.55 * mh * n:
            step = gap / n
            return [{"pos": [min(prev[0], nxt[0]), prev[3] + i * step,
                             max(prev[2], nxt[2]), prev[3] + (i + 1) * step],
                     "text": c, "flag": "Big", "score": 80}
                    for i, c in enumerate(missing)]
    return None


def _resolve_structural(structs, models, mw, mh, horizontal=False):
    """结构操作：缺字先找模型框；无框但有足够空隙则均分补框；否则升级。"""
    out = []; esc = []
    for op in structs:
        page = op["page"]
        if op["kind"] == "insert":
            missing = op["missing"]
            reg = _region(op.get("prev"), op.get("next"), mw, mh)
            picked = []
            used = set()
            for c in missing:
                cands = []
                for m, ws in models.items():
                    for w in ws:
                        if w["text"] == c and _inside(w["pos"], reg):
                            cands.append(w)
                cands.sort(key=lambda x: x["score"], reverse=True)
                got = None
                for w in cands:
                    key = (round(w["pos"][0]), round(w["pos"][1]))
                    if key in used:
                        continue
                    got = w; used.add(key); break
                if got:
                    picked.append({"pos": got["pos"], "text": c,
                                   "flag": "Big", "score": got["score"]})
            if len(picked) == len(missing):
                out.append({"page": page, "kind": "add_words", "words": picked,
                            "reason": "参考缺字+模型有框"})
            else:
                gap = _gap_boxes(op, missing, mw, mh, horizontal)
                if gap:
                    out.append({"page": page, "kind": "add_words", "words": gap,
                                "reason": "参考缺字+空隙均分"})
                else:
                    esc.append({"page": page, "kind": "insert_unsupported",
                                "missing": missing, "prev": op.get("prev"),
                                "next": op.get("next"),
                                "reason": "模型无框且空隙不足，判版本差异，未硬补"})
        else:  # delete
            extra = op["chars"]
            counts = []
            for ch in extra:
                n = 0
                for m, ws in models.items():
                    if any(w["text"] == ch["c"]
                           and abs((w["pos"][0] + w["pos"][2]) / 2 - (ch["pos"][0] + ch["pos"][2]) / 2) <= 0.6 * mw
                           and abs((w["pos"][1] + w["pos"][3]) / 2 - (ch["pos"][1] + ch["pos"][3]) / 2) <= 0.6 * mh
                           for w in ws):
                        n += 1
                counts.append(n)
            if all(n < 2 for n in counts):
                out.append({"page": page, "kind": "delete", "chars": extra,
                            "reason": "参考无此字+多模型无框"})
            else:
                esc.append({"page": page, "kind": "page_specific",
                            "chars": extra, "models_with": counts,
                            "reason": "多模型也有此字，可能是页面特有文字"})
    return out, esc


def build(cfg, token, pages=None):
    ref_dir = Path(cfg.get("reference_dir") or "msq_auto/references")
    skip = {(s["old"], s["new"]) for s in (cfg.get("reference_skip_pairs") or [])}
    confusable = set()
    for o, n in (cfg.get("ocr_confusion_pairs") or []):
        confusable.add((o, n)); confusable.add((n, o))
    decisions = []; escalations = []; structural = []; summary = {}
    for page in (pages or range(1, 16)):
        if page in (cfg.get("reference_exclude_pages") or []):
            continue
        path = ref_dir / f"page_{page:02d}.txt"
        if not path.exists():
            continue
        ref = "".join(CJK.findall(path.read_text(encoding="utf-8")))
        cur = api.read_page(token, cfg["book_id"], page,
                            cfg.get("proofread_id") or 1491)["result"]
        chars = _main_chars(cur, page)
        if not chars or not ref:
            continue
        import difflib
        a = "".join(c["c"] for c in chars)
        b = ref
        sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
        blocks = sm.get_matching_blocks()
        # 参考可能是整卷：只保留与页面首尾匹配块之间的区间，避免整卷插入噪声
        nonempty = [blk for blk in blocks if blk.size > 0]
        if nonempty:
            rs = max(0, nonempty[0].b - 30)
            re = min(len(b), nonempty[-1].b + nonempty[-1].size + 30)
            if re - rs < len(b):
                b = b[rs:re]
                sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
                blocks = sm.get_matching_blocks()
        coverage = sum(blk.size for blk in blocks) / max(1, len(a))
        page_dec = []; page_esc = []; page_struct = []
        for k, op in enumerate(sm.get_opcodes()):
            tag, i1, i2, j1, j2 = op
            if tag == "equal":
                continue
            # 前后匹配块长度，过滤明显错位
            prev = next((blk.size for blk in reversed(blocks)
                         if blk.a + blk.size <= i1), 0)
            nxt = next((blk.size for blk in blocks if blk.a >= i2), 0)
            same_len = tag == "replace" and (i2 - i1) == (j2 - j1)
            variant_only = same_len and _key(a[i1:i2]) == _key(b[j1:j2])
            long_ctx = same_len and (max(prev, nxt) >= 5 or min(prev, nxt) >= 3
                                     or ((i2 - i1) == 1 and max(prev, nxt) >= 3))
            multi = (i2 - i1) > 1
            if same_len and (variant_only or (not multi and long_ctx)):
                for t in range(i2 - i1):
                    old = a[i1 + t]; new = b[j1 + t]
                    if old == new or (old, new) in skip:
                        continue
                    # 异体字保留原书字形；只有“简体→繁体”才按参考转换
                    if _key(old) == _key(new) and not variants.is_trad_conversion(old, new):
                        continue
                    ch = chars[i1 + t]
                    page_dec.append({"page": page, "pos": ch["pos"], "old": old,
                                     "new": new, "reason": "参考原文对齐",
                                     "evidence": [{"context_prev": prev, "context_next": nxt,
                                                   "score": ch["score"]}]})
            else:
                d2, s2, e2 = _segment_ops(page, chars, a, b, i1, i2, j1, j2,
                                          skip, confusable)
                page_dec.extend(d2); page_struct.extend(s2); page_esc.extend(e2)
        mw = median([c["pos"][2] - c["pos"][0] for c in chars]) or 80
        mh = median([c["pos"][3] - c["pos"][1] for c in chars]) or 80
        horizontal = (cur.get("page") or {}).get("direction") == "H"
        models = _model_words(page, cfg)
        # 字形票门：模型多数读原字→否决参考；多数读新字→允许；平票升级
        gated = []
        for d in page_dec:
            if reranker.decide(d["old"], d["new"]) < 0:
                page_esc.append({**d, "kind": "reranker_veto",
                                 "reason": "重排器否决（历史字对）"})
                continue
            ov = _votes(models, d["pos"], d["old"], mw, mh)
            nv = _votes(models, d["pos"], d["new"], mw, mh)
            if not models:
                page_esc.append({**d, "kind": "no_model_votes",
                                 "reason": "无多模型票，不自动改"})
            elif ov >= 3:
                page_esc.append({**d, "kind": "glyph_veto", "old_votes": ov,
                                 "new_votes": nv, "reason": "原书字形支持旧字"})
            elif nv >= 3 or (ov == 0 and nv >= 2):
                gated.append({**d, "old_votes": ov, "new_votes": nv})
            else:
                page_esc.append({**d, "kind": "glyph_tie", "old_votes": ov,
                                 "new_votes": nv, "reason": "字形票不足/平票"})
        page_dec = gated
        struct_dec, struct_esc = _resolve_structural(
            page_struct, models, mw, mh, horizontal)
        summary[page] = {"chars": len(chars), "ref": len(ref),
                         "coverage": round(coverage, 3),
                         "auto": len(page_dec), "structural": len(struct_dec),
                         "escalate": len(page_esc) + len(struct_esc)}
        if coverage >= 0.5:
            decisions.extend(page_dec)
            structural.extend(struct_dec)
        escalations.extend(page_esc)
        escalations.extend(struct_esc)
    skip = {(s["old"], s["new"]) for s in (cfg.get("reference_skip_pairs") or [])}
    decisions = [d for d in decisions if (d["old"], d["new"]) not in skip]
    out_dir = Path(cfg.get("output_dir") or "产出") / "reviews"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "reference_decisions.json").write_text(
        json.dumps(decisions, ensure_ascii=False, indent=1), encoding="utf-8")
    (out_dir / "reference_structural.json").write_text(
        json.dumps(structural, ensure_ascii=False, indent=1), encoding="utf-8")
    (out_dir / "reference_escalations.json").write_text(
        json.dumps(escalations, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"decisions": decisions, "escalations": escalations,
            "structural": structural, "summary": summary}
