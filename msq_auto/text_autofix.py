# -*- coding: utf-8 -*-
"""text_autofix.py —— 图文自动纠错判定（证据门）。

候选来源：平台 choices（top-N）+ 同位置 V1–V5 投票 + 当前字。
打分：多模型票 + 平台候选排名 + 文言 bigram 上下文。
决策：
  - 高置信（票数足 + 上下文明显支持）→ 自动改；
  - 证据不足 → 写升级清单，交给 AI 查原文/查库，不交给人工。
只产出决策文件；真正落库由 run.py --apply-text-decisions 执行。
"""
from __future__ import annotations

import gzip
import json
import math
import re
from collections import Counter
from pathlib import Path

import opencc

from . import api, reranker, text_review, variants

T2S = opencc.OpenCC("t2s")
S2T = opencc.OpenCC("s2t")
CJK = re.compile(r"^[㐀-鿿豈-﫿]$")


def _key(s: str) -> str:
    return T2S.convert(s)


def _lm_form(s: str) -> str:
    return S2T.convert(T2S.convert(s))


class BigramLM:
    def __init__(self, path: str | Path):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            d = json.load(f)
        self.uni = d.get("unigrams") or {}
        self.bi = d.get("bigrams") or {}
        self.V = max(1, len(self.uni))

    def logp(self, a: str, b: str) -> float:
        ca = self.uni.get(a, 0)
        cab = self.bi.get(a + b, 0)
        return math.log((cab + 0.1) / (ca + 0.1 * self.V))

    def score(self, left: str | None, cand: str, right: str | None) -> float:
        c = _lm_form(cand)
        s = 0.0
        if left:
            s += self.logp(_lm_form(left), c)
        if right:
            s += self.logp(c, _lm_form(right))
        return s


def _context(ws, wi):
    left = None; right = None
    for j in range(wi - 1, -1, -1):
        t = (ws[j].get("text") or "").strip()
        if t and t not in ("○", "一", "□", " "):
            left = t[-1]; break
    for j in range(wi + 1, len(ws)):
        t = (ws[j].get("text") or "").strip()
        if t and t not in ("○", "一", "□", " "):
            right = t[0]; break
    return left, right


def _choice_list(w) -> list[str]:
    s = (w.get("choices") or "").strip()
    return [c for c in s if CJK.match(c)]


def build(cfg, token) -> dict:
    lm = BigramLM(cfg.get("lm_path") or ".tools/lm/classical_bigram.json.gz")
    gv = set()
    for o, n in (cfg.get("glyph_variants") or []):
        gv.add((o, n)); gv.add((n, o))
    book = cfg["book_id"]; pid = cfg.get("proofread_id") or 1491
    decisions = []; escalations = []
    for page in range(1, 16):
        cur = api.read_page(token, book, page, pid)["result"]
        models = {}
        for m in (cfg.get("fuse_models") or [0, 1, 2, 4, 5]):
            path = Path(cfg.get("fuse_cache_dir") or "work/model_matrix") / f"p{page}_det{m}.json"
            if path.exists():
                try:
                    models[m] = json.loads(path.read_text(encoding="utf-8"))
                except Exception:
                    pass
        for li, wi, w, ws in text_review._words(cur):
            t = (w.get("text") or "").strip()
            if not CJK.match(t):
                continue
            score = w.get("score") or 0
            score = float(score) if isinstance(score, (int, float)) else 0.0
            if score >= 80:
                continue
            left, right = _context(ws, wi)
            choices = _choice_list(w)
            alts = text_review._alts(page, w["position"], models) if models else []
            votes = Counter(_key(a["text"]) for a in alts if CJK.match(a["text"]))
            # 候选：当前 + 平台候选 + 模型票
            cands = {}
            def add(c, rank=None, vote=0):
                if not CJK.match(c):
                    return
                k = _key(c)
                e = cands.setdefault(k, {"texts": Counter(), "rank": 99, "vote": 0})
                e["texts"][c] += 1
                if rank is not None:
                    e["rank"] = min(e["rank"], rank)
                e["vote"] = max(e["vote"], vote)
            add(t, rank=99, vote=0)
            for i, c in enumerate(choices[:8]):
                add(c, rank=i)
            for a in alts:
                add(a["text"], vote=votes.get(_key(a["text"]), 0))
            # 当前上下文分
            cur_score = lm.score(left, t, right)
            ranked = []
            for k, e in cands.items():
                best_text = e["texts"].most_common(1)[0][0]
                ls = lm.score(left, best_text, right)
                ranked.append({"key": k, "text": best_text, "vote": e["vote"],
                               "rank": e["rank"], "lm": ls,
                               "delta": ls - cur_score})
            ranked.sort(key=lambda x: (x["delta"], x["vote"]), reverse=True)
            best = ranked[0]
            noncur = [x for x in ranked if x["key"] != _key(t)]
            by_vote = max(noncur, key=lambda x: (x["vote"], x["delta"])) if noncur else None
            by_lm = max(noncur, key=lambda x: (x["delta"], x["vote"])) if noncur else None
            # 决策门：票数优先，上下文只在明显否决时推翻票数
            auto = False; reason = ""
            excluded = page in (cfg.get("text_auto_exclude_pages") or [6, 9, 15])
            if not excluded and by_vote and by_lm:
                if by_vote["vote"] >= 2 and by_vote["delta"] >= 1.0:
                    if by_lm["rank"] <= 1 and (by_lm["delta"] - by_vote["delta"]) >= 3.0:
                        best = by_lm; reason = "平台次选+上下文否决模型票"
                    else:
                        best = by_vote; reason = "多模型票+上下文支持"
                    auto = best["key"] != _key(t)
                elif by_lm["rank"] <= 1 and by_lm["delta"] >= 3.0 and score < 40:
                    best = by_lm; reason = "平台次选+上下文强支持"
                    auto = best["key"] != _key(t)
                elif by_vote["vote"] >= 3 and by_vote["delta"] >= 0:
                    best = by_vote; reason = "多模型一致"
                    auto = best["key"] != _key(t)
            row = {"page": page, "line": li, "wi": wi, "old": t,
                   "pos": w["position"], "score": round(score, 2),
                   "left": left, "right": right,
                   "candidates": ranked[:6], "auto": auto, "reason": reason}
            if auto:
                ov = votes.get(_key(t), 0)
                nv = votes.get(best["key"], 0)
                if (t, best["text"]) in gv:
                    auto = False; reason = "字形异体保留（本地异体表）"
                elif variants.is_variant(t, best["text"]) and \
                        not variants.is_trad_conversion(t, best["text"]):
                    auto = False; reason = "异体字形保留（非简繁转换）"
                elif reranker.decide(t, best["text"], {
                        "ov": ov, "nv": nv, "score": score,
                        "rank": best["rank"], "delta": best["delta"],
                        "old": t, "new": best["text"], "ctx": ""}) < 0:
                    auto = False; reason = "重排器否决（历史字对/模型）"
            if auto:
                if cfg.get("text_vote_gate", True):
                    if ov >= 3:
                        auto = False; reason = "字形票否决（原书字形）"
                    elif not (nv >= 3 or (ov == 0 and nv >= 2)):
                        auto = False; reason = "字形票不足"
            if auto:
                decisions.append({"page": page, "pos": w["position"], "old": t,
                                  "new": best["text"], "reason": reason,
                                  "evidence": ranked[:4]})
            else:
                # 只升级当前字与最佳候选确有差异、且证据不足的
                if best["key"] != _key(t):
                    escalations.append(row)
    # 黑名单：模型票/上下文会改错的，拦掉
    block = {(b["page"], b["old"], b["new"])
             for b in (cfg.get("text_autofix_block") or [])}
    decisions = [d for d in decisions if (d["page"], d["old"], d["new"]) not in block]
    # 人工/参考确认的修改优先，覆盖同位置的自动决策
    manual = cfg.get("text_manual_fixes") or []
    mpos = {(m["page"], round((m["pos"][0] + m["pos"][2]) / 2),
             round((m["pos"][1] + m["pos"][3]) / 2)) for m in manual}
    decisions = [d for d in decisions
                 if (d["page"], round((d["pos"][0] + d["pos"][2]) / 2),
                     round((d["pos"][1] + d["pos"][3]) / 2)) not in mpos]
    for m in manual:
        decisions.append({"page": m["page"], "pos": m["pos"], "old": m["old"],
                          "new": m["new"], "reason": m.get("reason") or "参考/上下文确认",
                          "evidence": []})
    # 去重
    seen = set(); uniq = []
    for d in decisions:
        k = (d["page"], round((d["pos"][0] + d["pos"][2]) / 2),
             round((d["pos"][1] + d["pos"][3]) / 2))
        if k in seen:
            continue
        seen.add(k); uniq.append(d)
    decisions = uniq

    out_dir = Path(cfg.get("output_dir") or "产出") / "reviews"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "autofix_decisions.json").write_text(
        json.dumps(decisions, ensure_ascii=False, indent=1), encoding="utf-8")
    (out_dir / "text_escalations.json").write_text(
        json.dumps(escalations, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"decisions": decisions, "escalations": escalations}


def apply_structural(ops: list[dict], cfg, token) -> list[dict]:
    """应用参考结构增删：add_words 补框，delete 删框；保存回读。"""
    from . import platform_redo as pr
    by_page = {}
    for op in ops:
        by_page.setdefault(int(op["page"]), []).append(op)
    log = []
    for page, page_ops in sorted(by_page.items()):
        cur = api.read_page(token, cfg["book_id"], page,
                            cfg.get("proofread_id") or 1491)
        result = cur["result"]
        done = []
        for op in page_ops:
            if op["kind"] == "add_words":
                cands = [{"pos": w["pos"], "text": w["text"],
                          "flag": w.get("flag") or "Big",
                          "score": w.get("score") or 80} for w in op["words"]]
                n = pr.apply_fusion_candidates(result, cands)
                done.append({"kind": "add_words", "n": n,
                             "words": [w["text"] for w in op["words"]]})
            elif op["kind"] == "delete":
                n = 0
                for ch in op["chars"]:
                    n += pr.remove_words(result, ch["pos"], ch["c"])
                done.append({"kind": "delete", "n": n,
                             "words": [c["c"] for c in op["chars"]]})
        if not done:
            continue
        pr.ensure_line_ends(result)
        resp = api.save_page(token, cfg["book_id"], page, result,
                             cfg.get("proofread_id") or 1491)
        if resp.get("code") not in (None, 200):
            raise RuntimeError(f"第 {page} 页保存失败 {resp}")
        again = api.read_page(token, cfg["book_id"], page,
                              cfg.get("proofread_id") or 1491)["result"]
        back = sum(len(l.get("words") or []) for l in
                   (again.get("page") or {}).get("lines") or [])
        log.append({"page": page, "changes": done, "words": back})
    out_dir = Path(cfg.get("output_dir") or "产出") / "reviews"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "structural_changes.json").write_text(
        json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
    return log


def apply(decisions: list[dict], cfg, token) -> list[dict]:
    """把决策写回平台；按页保存并回读校验。"""
    by_page = {}
    for d in decisions:
        by_page.setdefault(int(d["page"]), []).append(d)
    log = []
    for page, ds in sorted(by_page.items()):
        cur = api.read_page(token, cfg["book_id"], page,
                            cfg.get("proofread_id") or 1491)
        result = cur["result"]
        done = []
        for d in ds:
            px = (d["pos"][0] + d["pos"][2]) / 2; py = (d["pos"][1] + d["pos"][3]) / 2
            best = None
            for line in (result.get("page") or {}).get("lines") or []:
                for w in line.get("words") or []:
                    p = w.get("position")
                    if not p:
                        continue
                    cx = (p[0] + p[2]) / 2; cy = (p[1] + p[3]) / 2
                    if abs(cx - px) <= 2.0 and abs(cy - py) <= 2.0 \
                            and (w.get("text") or "") == d["old"]:
                        best = w
                        break
                if best:
                    break
            if best:
                best["text"] = d["new"]
                done.append({"pos": d["pos"], "old": d["old"], "new": d["new"],
                             "reason": d.get("reason", "")})
        if not done:
            continue
        resp = api.save_page(token, cfg["book_id"], page, result,
                             cfg.get("proofread_id") or 1491)
        if resp.get("code") not in (None, 200):
            raise RuntimeError(f"第 {page} 页保存失败 {resp}")
        again = api.read_page(token, cfg["book_id"], page,
                              cfg.get("proofread_id") or 1491)["result"]
        words = [w for l in (again.get("page") or {}).get("lines") or []
                 for w in (l.get("words") or [])]
        for c in done:
            px = (c["pos"][0] + c["pos"][2]) / 2; py = (c["pos"][1] + c["pos"][3]) / 2
            near = min(words, key=lambda w: abs((w["position"][0] + w["position"][2]) / 2 - px)
                       + abs((w["position"][1] + w["position"][3]) / 2 - py))
            if (near.get("text") or "") != c["new"]:
                raise RuntimeError(f"第 {page} 页回读不一致 {c['old']}→{c['new']}")
        log.append({"page": page, "changes": done})
    out_dir = Path(cfg.get("output_dir") or "产出") / "reviews"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "text_changes.json").write_text(
        json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
    return log
