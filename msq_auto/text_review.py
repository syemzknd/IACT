# -*- coding: utf-8 -*-
"""text_review.py —— 图文复核清单（只读）。

证据：
  1. 平台 word.score / choices / scores（top-N）
  2. 同位置其他平台模型（V1–V5）的投票（读 work/model_matrix 缓存）
  3. 上下文前后字

输出：
  产出/reviews/text_review.json  全量
  产出/reviews/text_review.md    人工复核清单（按页/优先级）

自动化思路（分级）：
  P1 低分 + 其他模型提出不同字   → 最该看图
  P2 低分 + 没有第二票           → 需人工/模板
  P3 分数不低但其他模型分歧       → 抽查
  P4 低分但多模型一致             → 多半是字形/异体，可低优先
  P5 平台 top1/top2 差距很小      → 候选二选一
  只有多证据一致才允许自动改；否则只出清单。
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from . import api

try:
    import opencc
    _CC = opencc.OpenCC("t2s")
except Exception:
    _CC = None

SYMBOLS = ("", " ", "○", "一", "□")


def _key(s: str) -> str:
    return _CC.convert(s) if _CC else s


def _words(result):
    out = []
    for li, line in enumerate((result.get("page") or {}).get("lines") or []):
        ws = line.get("words") or []
        for wi, w in enumerate(ws):
            if w.get("position"):
                out.append((li, wi, w, ws))
    return out


def _overlap(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / max(1.0, (a[2] - a[0]) * (a[3] - a[1]))


def _alts(page_num, pos, models):
    """同位置其他模型的字与分数。"""
    cx = (pos[0] + pos[2]) / 2; cy = (pos[1] + pos[3]) / 2
    out = []
    for m, res in models.items():
        best = None
        for l in (res.get("page") or {}).get("lines") or []:
            for w in l.get("words") or []:
                p = w.get("position"); t = (w.get("text") or "").strip()
                if not p or not t:
                    continue
                ox = (p[0] + p[2]) / 2; oy = (p[1] + p[3]) / 2
                if abs(ox - cx) <= 0.6 * (pos[2] - pos[0]) and \
                        abs(oy - cy) <= 0.6 * (pos[3] - pos[1]) and _overlap(pos, p) > 0.25:
                    cand = (t, w.get("score") or 0, p)
                    if best is None or cand[1] > best[1]:
                        best = cand
        if best:
            out.append({"model": m, "text": best[0], "score": best[1]})
    return out


def build(cfg, token) -> dict:
    book = cfg["book_id"]
    pid = cfg.get("proofread_id") or 1491
    rows = []
    summary = {}
    models_cache = {}
    for page in range(1, 16):
        cur = api.read_page(token, book, page, pid)
        result = cur["result"]
        state = None
        for p in cur.get("page_state_list") or []:
            if p.get("pageCount") == page:
                state = p.get("pageProofreadState")
        models = {}
        for m in (cfg.get("fuse_models") or [0, 1, 2, 4, 5]):
            path = Path(cfg.get("fuse_cache_dir") or "work/model_matrix") / f"p{page}_det{m}.json"
            if path.exists():
                try:
                    models[m] = json.loads(path.read_text(encoding="utf-8"))
                except Exception:
                    pass
        cnt = {"words": 0, "low": 0, "p1": 0, "p2": 0, "p3": 0, "p4": 0, "p5": 0}
        for li, wi, w, ws in _words(result):
            t = (w.get("text") or "").strip()
            if t in SYMBOLS:
                continue
            cnt["words"] += 1
            score = w.get("score")
            score = float(score) if isinstance(score, (int, float)) else 0.0
            scores = w.get("scores") or []
            margin = (float(scores[0]) - float(scores[1])) if len(scores) >= 2 else None
            alts = _alts(page, w["position"], models) if models else []
            cur_key = _key(t)
            diff = [a for a in alts if _key(a["text"]) != cur_key]
            agree = [a for a in alts if _key(a["text"]) == cur_key]
            votes = Counter(a["text"] for a in diff)
            suggest = None
            suggest_votes = 0
            if votes:
                cand, suggest_votes = votes.most_common(1)[0]
                if suggest_votes >= 2:
                    suggest = cand
            low = score < 60
            if low:
                cnt["low"] += 1
            if low and diff:
                pri = 1
            elif low and not alts:
                pri = 2
            elif diff:
                pri = 3
            elif low and agree:
                pri = 4
            elif margin is not None and margin < 0.15 and not alts:
                pri = 5
            else:
                continue
            cnt[f"p{pri}"] += 1
            prevs = [(x.get("text") or "").strip() for x in ws[max(0, wi - 3):wi]]
            nexts = [(x.get("text") or "").strip() for x in ws[wi + 1:wi + 4]]
            rows.append({
                "page": page, "line": li, "wi": wi, "state": state,
                "text": t, "score": round(score, 2),
                "choices": w.get("choices") or "",
                "top_scores": [round(float(x), 3) for x in scores[:5]],
                "margin": round(margin, 3) if margin is not None else None,
                "alts": alts, "diff": [a["text"] for a in diff],
                "agree": len(agree), "priority": pri,
                "suggest": suggest, "suggest_votes": suggest_votes,
                "suggest_total": len(diff),
                "context": "".join(prevs) + "【" + t + "】" + "".join(nexts),
                "pos": w["position"],
            })
        summary[page] = cnt
    out_dir = Path(cfg.get("output_dir") or "产出") / "reviews"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"summary": summary, "rows": rows}
    (out_dir / "text_review.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    lines = ["# 图文复核清单（只读）", "",
             "> 优先级：P1 低分+他模型异字；P2 低分+无第二票；P3 他模型分歧；"
             "P4 低分但多模型一致；P5 top1/top2 差距小。",
             "> 异体已用 OpenCC t2s 归一（为/為/爲、无/無、岁/歲 等不重复计）；"
             "“建议”= ≥2 个其他模型一致的异字。", ""]
    lines.append("| 页 | 字数 | 低分 | P1 | P2 | P3 | P4 | P5 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for p, c in summary.items():
        lines.append(f"| {p} | {c['words']} | {c['low']} | {c['p1']} | {c['p2']} | "
                     f"{c['p3']} | {c['p4']} | {c['p5']} |")
    lines.append("")
    for p in range(1, 16):
        prs = [r for r in rows if r["page"] == p and r["priority"] <= 3]
        if not prs:
            continue
        lines.append(f"## 第 {p} 页")
        lines.append("")
        lines.append("| 优先级 | 位置 | 现字 | 分数 | 平台候选 | 他模型票 | 建议 | 上下文 |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for r in prs:
            alts = "；".join(f"V{a['model']}:{a['text']}({a['score']})" for a in r["alts"])
            sug = (f"{r['suggest']}（{r['suggest_votes']}/{r['suggest_total']}）"
                   if r.get("suggest") else "")
            lines.append(f"| P{r['priority']} | L{r['line']}/W{r['wi']} | {r['text']} | "
                         f"{r['score']} | {r['choices'][:12]} | {alts} | {sug} | "
                         f"{r['context']} |")
        lines.append("")
    (out_dir / "text_review.md").write_text("\n".join(lines), encoding="utf-8")
    return report
