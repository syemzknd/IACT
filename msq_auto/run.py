# -*- coding: utf-8 -*-
"""run.py —— 批量自动标注（API 路线，无人值守，遇错即停）。

流程（每页）：
  1. GET readPageResultDetail 读页（含 155 字的 position/text/wordFlag）
  2. 下载原图，做字框体检（左右切字候选 / 粘连提示 / 重叠 / 低分字）
  3. POST proofread/PageResult 加密保存（原样回存，不盲改文字）
  4. 回读校验

用法：
    python -m msq_auto.run                 # 跑 config 的 start_page..end_page 未完成页
    python -m msq_auto.run --pages 2,3     # 指定页
    python -m msq_auto.run --dry           # 只体检/不保存
    python -m msq_auto.run --max 3
    python -m msq_auto.run --fix-boxes     # 自动扩左右越界的字框（默认关）
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from . import api, boxfix, escalate
from .lib.config import load_config
from .lib.log import error, info, set_log_file, warn
from .lib.state import State, today

PROOFREAD_ID_DEFAULT = 1491


def _pages(args, cfg, state) -> list[int]:
    if args.pages:
        pages = [int(x) for x in args.pages.replace("，", ",").split(",") if x.strip()]
    else:
        start = int(cfg.get("start_page", 1))
        end = int(cfg.get("end_page", 0)) or int(cfg.get("image_list", 0))
        pages = list(range(start, end + 1))
    if cfg.get("skip_completed", True) and not args.dry and not args.force:
        pages = [p for p in pages if not state.is_done(p)]
    if args.max:
        pages = pages[:args.max]
    return pages


def apply_box_fixes(result: dict, img) -> int:
    """按 boxfix.undercovered 的保守建议扩框（page 坐标）。"""
    fixes = boxfix.undercovered(result, img)
    for f in fixes:
        result["page"]["lines"][f["li"]]["words"][f["wi"]]["position"] = f["new_pos"]
    return len(fixes)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="msq_auto.run")
    ap.add_argument("--pages")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--max", type=int, default=0)
    ap.add_argument("--fix-boxes", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--verify", action="store_true", help="双模型验收门（需 BiMai 8800）")
    ap.add_argument("--rebuild", action="store_true",
                    help="按书影整页重建字框（检测层+逐字切分+识别+自检）")
    ap.add_argument("--from-report", action="store_true",
                    help="复用 产出/reports/rebuild_page_N.json 的结果落库（不重跑 OCR）")
    ap.add_argument("--apply-fixes", action="store_true",
                    help="按 config.page_fixes[N] 在平台原框上局部修框后保存")
    ap.add_argument("--det-side", type=int, default=1600, help="文字检测边长")
    ap.add_argument("--no-det", action="store_true", help="重建时不用检测层")
    ap.add_argument("--save-unverified", action="store_true",
                    help="重建自检未通过也保存（默认不保存）")
    ap.add_argument("--table", action="store_true", help="整页按表格/图表处理")
    ap.add_argument("--reversed", action="store_true", help="按配置补反色列逐字框")
    ap.add_argument("--repair-columns", action="store_true", help="按配置重建深底列字框")
    ap.add_argument("--drop-empty", action="store_true", help="删除 text 为空的框")
    ap.add_argument("--platform-redo", action="store_true",
                    help="平台重新识别(V2 不增强)后，只补每行末字换行和空白框再保存")
    ap.add_argument("--platform-fuse", action="store_true",
                    help="保留当前页已有框，融合 V1-V5 多模型结果补漏框，再补换行/空隙并保存")
    ap.add_argument("--fuse-cache-only", action="store_true",
                    help="融合时只用已缓存的模型结果，不再实时调平台")
    ap.add_argument("--text-review", action="store_true",
                    help="只读：生成图文复核清单（平台分数+多模型同位置投票）")
    ap.add_argument("--text-autofix", action="store_true",
                    help="只读：生成自动纠错决策/升级清单（平台候选+模型票+bigram）")
    ap.add_argument("--apply-text-decisions", action="store_true",
                    help="应用产出/reviews/autofix_decisions.json 并保存回读")
    ap.add_argument("--text-reference", action="store_true",
                    help="按 msq_auto/references/page_NN.txt 做整页原文对齐")
    ap.add_argument("--apply-reference-decisions", action="store_true",
                    help="应用产出/reviews/reference_decisions.json 并保存回读")
    ap.add_argument("--apply-reference-structural", action="store_true",
                    help="应用产出/reviews/reference_structural.json（补框/删框）并保存回读")
    ap.add_argument("--ref-pages", help="原文对齐/找参考只跑这些页，如 5,7")
    ap.add_argument("--find-reference", action="store_true",
                    help="自动在维基文库找参考原文并打分（不覆盖已有参考文件）")
    ap.add_argument("--auto-text", action="store_true",
                    help="一键：找参考→对齐→应用单字修改→应用结构增删")
    ap.add_argument("--char-lookup", help="自动查字（汉典异体/释义），如 爲")
    ap.add_argument("--collect-models", action="store_true",
                    help="安全采集 V1–V5 结果到 work/model_matrix（先备份/还原当前页）")
    ap.add_argument("--remove-words", action="store_true",
                    help="按 config.remove_words 删除误加框并保存回读")
    ap.add_argument("--apply-manual-fixes", action="store_true",
                    help="只应用 config.text_manual_fixes 的人工确认修改")
    ap.add_argument("--table-template", action="store_true",
                    help="表格/图表页：检测栏线、切单元格、输出模板 overlay")
    ap.add_argument("--lexicon-review", action="store_true",
                    help="用领域词典对指定页做药名/人名候选提名（只读）")
    ap.add_argument("--train-reranker", action="store_true",
                    help="用 work/reranker_samples.json 训练特征版重排器")
    ap.add_argument("--build-corpus-index", action="store_true",
                    help="建 SQLite FTS5 trigram 语料索引")
    ap.add_argument("--index-sources", help="只索引这些源，如 kanripo,daizhige_med")
    ap.add_argument("--index-limit-mb", type=int, default=0, help="小规模验证的字数上限（MB）")
    ap.add_argument("--corpus-index-status", action="store_true")
    ap.add_argument("--corpus-index-search", help="用 FTS 索引检索短语（测试）")
    ap.add_argument("--no-blank-boxes", action="store_true",
                    help="platform-redo 时不补空白框")
    ap.add_argument("--proofread-id", type=int, default=PROOFREAD_ID_DEFAULT)
    args = ap.parse_args(argv)

    cfg = load_config()
    log_dir = Path(cfg["log_dir"]); log_dir.mkdir(parents=True, exist_ok=True)
    set_log_file(log_dir / f"run_{today()}.log")
    state = State(cfg)
    token = api.load_token(Path(cfg["auto_dir"]) / ".msq_token.json")
    offline = bool(args.build_corpus_index or args.corpus_index_status
                   or args.corpus_index_search or args.train_reranker or args.char_lookup)
    if offline:
        uid = 0
    else:
        acct = api.get_account(token)
        uid = acct.get("id")
        if not uid:
            error(f"取不到 userId：{acct}")
            return 2
        info(f"账号 id={uid}")

    if args.text_review:
        from . import text_review
        rep = text_review.build(cfg, token)
        info("图文复核清单已生成：产出/reviews/text_review.md 与 .json")
        for p, c in rep["summary"].items():
            info(f"第 {p} 页：{c['words']} 字，低分 {c['low']}，"
                 f"P1={c['p1']} P2={c['p2']} P3={c['p3']} P4={c['p4']} P5={c['p5']}")
        return 0

    if args.text_autofix:
        from . import text_autofix
        rep = text_autofix.build(cfg, token)
        info(f"自动纠错决策 {len(rep['decisions'])} 条，升级 {len(rep['escalations'])} 条")
        for d in rep["decisions"]:
            info(f"第 {d['page']} 页：{d['old']}→{d['new']}（{d['reason']}）")
        return 0

    if args.remove_words:
        from . import platform_redo as pr
        for page_s, rules in (cfg.get("remove_words") or {}).items():
            page = int(page_s)
            cur = api.read_page(token, cfg["book_id"], page, args.proofread_id)["result"]
            n = 0
            for rr in rules:
                n += pr.remove_words(cur, rr["bbox"], rr.get("text"))
            if n:
                pr.ensure_line_ends(cur)
                resp = api.save_page(token, cfg["book_id"], page, cur, uid)
                if resp.get("code") not in (None, 200):
                    raise RuntimeError(f"第 {page} 页保存失败 {resp}")
                again = api.read_page(token, cfg["book_id"], page, args.proofread_id)["result"]
                back = sum(len(l.get("words") or []) for l in
                           (again.get("page") or {}).get("lines") or [])
                info(f"第 {page} 页：删除误加框 {n} 个，回读 {back} 字")
        return 0

    if args.apply_manual_fixes:
        from . import text_autofix
        log = text_autofix.apply(cfg.get("text_manual_fixes") or [], cfg, token)
        info(f"已应用 {sum(len(x['changes']) for x in log)} 条人工确认修改")
        return 0

    if args.train_reranker:
        from . import reranker
        s = reranker.train("work/reranker_samples.json")
        info(f"重排器训练：样本 {s['samples']}（正 {s['pos']}/负 {s['neg']}），"
             f"5 折准确率 {s['cv_mean']}±{s['cv_std']}")
        return 0

    if args.table_template:
        from . import table_template
        pages = ([int(x) for x in args.ref_pages.replace("，", ",").split(",") if x.strip()]
                 if args.ref_pages else [6, 9, 15])
        rep = table_template.build(cfg, token, pages)
        for p, s in rep.items():
            info(f"第 {p} 页表格模板：竖线 {s['x_lines']} 横线 {s['y_lines']} "
                 f"单元格 {s['cells']}（有字 {s['cells_with_words']}）；"
                 f"聚类行 {s['cluster_rows']} 列 {s['cluster_cols']} 格 {s['cluster_cells']}")
        return 0

    if args.lexicon_review:
        from . import lexicon
        pages = ([int(x) for x in args.ref_pages.replace("，", ",").split(",") if x.strip()]
                 if args.ref_pages else [int(p) for p in (cfg.get("page_domains") or {})])
        for p in pages:
            domain = (cfg.get("page_domains") or {}).get(str(p))
            if not domain:
                continue
            cur = api.read_page(token, cfg["book_id"], p, args.proofread_id)["result"]
            rep = lexicon.review_page(cur, domain)
            out = Path(cfg["output_dir"]) / "reviews" / f"lexicon_page_{p}.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
            info(f"第 {p} 页词典提名 {len(rep)} 条（{domain}）")
        return 0

    if args.collect_models:
        from . import platform_redo as pr
        pages = ([int(x) for x in args.ref_pages.replace("，", ",").split(",") if x.strip()]
                 if args.ref_pages else list(range(1, 16)))
        cache_dir = Path(cfg.get("fuse_cache_dir") or "work/model_matrix")
        cache_dir.mkdir(parents=True, exist_ok=True)
        for p in pages:
            base = api.read_page(token, cfg["book_id"], p,
                                 args.proofread_id)["result"]
            if not (base.get("page") or {}).get("lines"):
                info(f"第 {p} 页空白，跳过采模型")
                continue
            live = 0
            try:
                for m in (cfg.get("fuse_models") or [0, 1, 2, 4, 5]):
                    try:
                        r = pr.reocr(token, cfg["book_id"], p, det_model=m, timeout=120)
                        (cache_dir / f"p{p}_det{m}.json").write_text(
                            json.dumps(r, ensure_ascii=False), encoding="utf-8")
                        live += 1
                    except Exception as e:
                        warn(f"第 {p} 页 det={m} 失败：{e}")
            finally:
                if live:
                    resp = api.save_page(token, cfg["book_id"], p, base,
                                         args.proofread_id)
                    if resp.get("code") not in (None, 200):
                        error(f"第 {p} 页基页还原失败：{resp}")
                    else:
                        info(f"第 {p} 页：采集模型 {live} 个，已还原基页")
        return 0

    if args.char_lookup:
        from . import char_lookup
        rep = char_lookup.lookup_many(args.char_lookup)
        out = Path(cfg["output_dir"]) / "reviews" / "char_lookup.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
        for c, v in rep.items():
            info(f"{c}: 异体 {'/'.join(v.get('variants') or []) or '无'}")
        return 0

    if args.build_corpus_index:
        from . import corpus_index
        sources = cfg.get("corpus_sources") or []
        if args.index_sources:
            names = {x.strip() for x in args.index_sources.split(",") if x.strip()}
            sources = [s for s in sources if s.get("name") in names]
        info(f"建语料索引：{len(sources)} 个源")
        rep = corpus_index.build(sources, limit_mb=args.index_limit_mb, log=info)
        info(f"索引完成：文件 {rep['docs']}，{rep['chars']/1e6:.0f}M 字，"
             f"块 {rep['chunks']}，{rep['seconds']}s，{rep['db']}")
        return 0

    if args.corpus_index_status:
        from . import corpus_index
        info(f"索引状态：{corpus_index.status()}")
        return 0

    if args.corpus_index_search:
        from . import corpus_index, reference_sources
        qs = reference_sources._queries(args.corpus_index_search)
        hits = corpus_index.search(qs, limit=5)
        for h in hits:
            info(f"{h['source']} {h['file']} [{h['query']}]")
        info(f"命中 {len(hits)} 条")
        return 0

    if args.find_reference:
        from . import reference_finder
        pages = ([int(x) for x in args.ref_pages.replace("，", ",").split(",") if x.strip()]
                 if args.ref_pages else None)
        rep = reference_finder.find(cfg, token, pages)
        for p, s in rep.items():
            if s.get("found"):
                info(f"第 {p} 页：找到《{s['title']}》覆盖 {s['coverage']}"
                     f"{'，已保存' if s.get('saved') else '，未覆盖人工参考'}")
            else:
                info(f"第 {p} 页：未找到参考")
        return 0

    if args.auto_text:
        from . import reference_finder, text_autofix, text_reference
        pages = ([int(x) for x in args.ref_pages.replace("，", ",").split(",") if x.strip()]
                 if args.ref_pages else list(range(1, 16)))
        for p in pages:
            f = reference_finder.find(cfg, token, [p]).get(p, {})
            rep = text_reference.build(cfg, token, [p])
            n1 = len(rep.get("decisions") or [])
            n2 = sum(x.get("n", 0) for x in rep.get("structural") or [])
            if n1:
                text_autofix.apply(rep["decisions"], cfg, token)
            if rep.get("structural"):
                text_autofix.apply_structural(rep["structural"], cfg, token)
            info(f"第 {p} 页自动图文：参考={f.get('title') or '无'}"
                 f"（{f.get('coverage', '-')}），单字 {n1}，结构 {n2}，"
                 f"升级 {len(rep.get('escalations') or [])}")
        return 0

    if args.text_reference:
        from . import text_reference
        pages = ([int(x) for x in args.ref_pages.replace("，", ",").split(",") if x.strip()]
                 if args.ref_pages else None)
        rep = text_reference.build(cfg, token, pages)
        for p, s in rep["summary"].items():
            info(f"第 {p} 页原文对齐：覆盖 {s['coverage']}，自动 {s['auto']}，升级 {s['escalate']}")
        return 0

    if args.apply_reference_decisions:
        from . import text_autofix
        path = Path(cfg["output_dir"]) / "reviews" / "reference_decisions.json"
        decisions = json.loads(path.read_text(encoding="utf-8"))
        log = text_autofix.apply(decisions, cfg, token)
        info(f"已应用 {sum(len(x['changes']) for x in log)} 条原文对齐修改")
        return 0

    if args.apply_reference_structural:
        from . import text_autofix
        path = Path(cfg["output_dir"]) / "reviews" / "reference_structural.json"
        ops = json.loads(path.read_text(encoding="utf-8"))
        log = text_autofix.apply_structural(ops, cfg, token)
        info(f"已应用 {sum(len(x['changes']) for x in log)} 页结构增删")
        return 0

    if args.apply_text_decisions:
        from . import text_autofix
        path = Path(cfg["output_dir"]) / "reviews" / "autofix_decisions.json"
        decisions = json.loads(path.read_text(encoding="utf-8"))
        log = text_autofix.apply(decisions, cfg, token)
        info(f"已应用 {sum(len(x['changes']) for x in log)} 条文本修改")
        return 0

    pages = _pages(args, cfg, state)
    if not pages:
        info("没有待处理页，退出。")
        return 0
    info(f"待处理页：{pages}")

    reports = []
    for n in pages:
        t0 = time.time()
        try:
            data = api.read_page(token, cfg["book_id"], n, args.proofread_id)
            result = data["result"]
            img = boxfix.load_page_image(cfg["book_id"], n,
                                         Path(cfg["output_dir"]) / "images" / f"page_{n}.jpg")

            if args.platform_fuse:
                from . import platform_redo as pr
                base_lines = (result.get("page") or {}).get("lines") or []
                if not any(l.get("words") for l in base_lines):
                    info(f"第 {n} 页：空白/无框，跳过")
                    state.mark(n, "platform_blank")
                    reports.append({"page": n, "blank": True})
                    continue
                for rr in (cfg.get("fuse_remove") or {}).get(str(n), []):
                    rc = pr.remove_words(result, rr["bbox"], rr.get("text"))
                    if rc:
                        info(f"第 {n} 页：删除误加框 {rc} 个")
                img_path = Path(cfg["output_dir"]) / "images" / f"page_{n}.jpg"
                rgb = Image.open(img_path).convert("RGB")
                direction = 1 if (result.get("page") or {}).get("direction") == "H" else 0
                model_results = []
                cache_dir = Path(cfg.get("fuse_cache_dir") or "work/model_matrix")
                base_snapshot = json.loads(json.dumps(result))
                live_used = False
                try:
                    for m in (cfg.get("fuse_models") or [0, 1, 2, 4, 5]):
                        cache = cache_dir / f"p{n}_det{m}.json"
                        if args.fuse_cache_only:
                            if cache.exists():
                                model_results.append(json.loads(cache.read_text(encoding="utf-8")))
                            else:
                                warn(f"第 {n} 页 det={m} 无缓存")
                            continue
                        try:
                            model_results.append(pr.reocr(token, cfg["book_id"], n,
                                                          direction=direction, det_model=m,
                                                          timeout=120))
                            live_used = True
                        except Exception as e:
                            if cache.exists():
                                model_results.append(json.loads(cache.read_text(encoding="utf-8")))
                                warn(f"第 {n} 页 det={m} 实时识别失败，改用缓存：{e}")
                            else:
                                warn(f"第 {n} 页 det={m} 识别失败且无缓存：{e}")
                finally:
                    # manualReOCROne 会直接改写服务端当前页，融合前必须还原基页
                    if live_used:
                        resp = api.save_page(token, cfg["book_id"], n, base_snapshot, uid)
                        if resp.get("code") not in (None, 200):
                            error(f"第 {n} 页基页还原失败：{resp}")
                        else:
                            info(f"第 {n} 页：实时识别会覆盖当前页，已还原基页")
                        result = base_snapshot
                cands = pr.find_fusion_candidates(result, model_results, rgb)
                cands = pr.filter_fusion_candidates(cands, n, cfg)
                for e in (cfg.get("fuse_extra") or {}).get(str(n), []):
                    cands.append({"pos": e["bbox"], "text": e["text"],
                                  "flag": e.get("flag") or "Big", "score": 100,
                                  "ink": 1.0, "n_models": 0})
                added = pr.apply_fusion_candidates(result, cands)
                removed_la = []
                if (cfg.get("lineart_filter", True)
                        and n not in (cfg.get("lineart_exclude_pages") or [])):
                    removed_la = pr.drop_lineart_words(result, rgb)
                    if removed_la:
                        info(f"第 {n} 页：删除插图线稿假框 {len(removed_la)} 个")
                n_end_add = pr.ensure_line_ends(result)
                gap = {"stats": {"blank": 0, "one": 0, "circle": 0,
                                 "missing": 0, "skipped": 0}, "events": []}
                if n in (cfg.get("fuse_gap_pages") or []):
                    ovr = (cfg.get("gap_text_overrides") or {}).get(str(n), [])
                    gap = pr.fill_gaps(result, rgb, overrides=ovr, allow_missing=False)
                gs = gap["stats"]
                n_words = sum(len(l.get("words") or []) for l in
                              (result.get("page") or {}).get("lines") or [])
                n_end_total = sum(1 for l in (result.get("page") or {}).get("lines") or []
                                  for w in (l.get("words") or []) if w.get("isLineEnd"))
                ov = Path(cfg["output_dir"]) / "overlays" / f"fuse_page_{n}.png"
                ov.parent.mkdir(parents=True, exist_ok=True)
                pr.render_overlay(result, img, ov, n)
                if args.dry:
                    info(f"✔ 第 {n} 页：融合 dry（候选 {len(cands)}，新增 {added}，"
                         f"删线稿 {len(removed_la)}，{n_words} 字，换行 {n_end_total}，"
                         f"空隙 {gs}）；overlay={ov}")
                    reports.append({"page": n, "words": n_words, "line_ends": n_end_total,
                                    "candidates": len(cands), "added": added,
                                    "lineart_removed": len(removed_la),
                                    "gaps": gs, "dry": True})
                    continue
                resp = api.save_page(token, cfg["book_id"], n, result, uid)
                if resp.get("code") not in (None, 200):
                    raise RuntimeError(f"保存失败 {resp}")
                again = api.read_page(token, cfg["book_id"], n, args.proofread_id)
                back_lines = (again["result"].get("page") or {}).get("lines") or []
                back_words = sum(len(l.get("words") or []) for l in back_lines)
                back_end = sum(1 for l in back_lines for w in (l.get("words") or [])
                               if w.get("isLineEnd"))
                if back_words != n_words:
                    raise RuntimeError(f"回读字数不一致 {n_words}→{back_words}")
                if back_end != n_end_total:
                    raise RuntimeError(f"回读换行数不一致 {n_end_total}→{back_end}")
                st = None
                for p in again.get("page_state_list") or []:
                    if p.get("pageCount") == n:
                        st = p.get("pageProofreadState")
                if st != "OCR_PROOFREADED":
                    raise RuntimeError(f"保存后状态 {st}")
                state.mark(n, "saved", platform_fuse=True, words=n_words,
                           added=added, line_ends=n_end_total, gaps=gs)
                reports.append({"page": n, "words": n_words, "line_ends": n_end_total,
                                "candidates": len(cands), "added": added,
                                "lineart_removed": len(removed_la),
                                "gaps": gs, "state": st})
                info(f"✔ 第 {n} 页：融合新增 {added} 框，删线稿 {len(removed_la)}，"
                     f"{n_words} 字，换行 {n_end_total}，空隙 {gs}，状态 {st}")
                continue

            if args.platform_redo:
                from . import platform_redo as pr
                direction = 1 if (result.get("page") or {}).get("direction") == "H" else 0
                redo = pr.reocr(token, cfg["book_id"], n, direction=direction)
                lines = (redo.get("page") or {}).get("lines") or []
                if not lines:
                    info(f"第 {n} 页：平台识别为空白/无框，不保存")
                    state.mark(n, "platform_blank")
                    reports.append({"page": n, "blank": True})
                    continue
                n_end = pr.add_line_ends(redo)
                gap = {"stats": {"blank": 0, "one": 0, "circle": 0,
                                 "missing": 0, "skipped": 0}, "events": []}
                if (not args.no_blank_boxes
                        and n not in (cfg.get("gap_exclude_pages") or [])):
                    img_path = Path(cfg["output_dir"]) / "images" / f"page_{n}.jpg"
                    rgb = Image.open(img_path).convert("RGB")
                    ov = (cfg.get("gap_text_overrides") or {}).get(str(n), [])
                    gap = pr.fill_gaps(redo, rgb, overrides=ov)
                gs = gap["stats"]
                n_words = sum(len(l.get("words") or []) for l in lines)
                ov = Path(cfg["output_dir"]) / "overlays" / f"platform_page_{n}.png"
                ov.parent.mkdir(parents=True, exist_ok=True)
                pr.render_overlay(redo, img, ov, n)
                if args.dry:
                    info(f"✔ 第 {n} 页：平台重识别 dry（{n_words} 字，换行 {n_end}，"
                         f"空隙 {gs}）；overlay={ov}")
                    reports.append({"page": n, "words": n_words, "line_ends": n_end,
                                    "gaps": gs, "gaps_detail": gap["events"], "dry": True})
                    continue
                resp = api.save_page(token, cfg["book_id"], n, redo, uid)
                if resp.get("code") not in (None, 200):
                    raise RuntimeError(f"保存失败 {resp}")
                again = api.read_page(token, cfg["book_id"], n, args.proofread_id)
                back_page = (again["result"].get("page") or {})
                back_lines = back_page.get("lines") or []
                back_words = sum(len(l.get("words") or []) for l in back_lines)
                back_end = sum(1 for l in back_lines for w in (l.get("words") or [])
                               if w.get("isLineEnd"))
                if back_words != n_words:
                    raise RuntimeError(f"回读字数不一致 {n_words}→{back_words}")
                if back_end != n_end:
                    raise RuntimeError(f"回读换行数不一致 {n_end}→{back_end}")
                st = None
                for p in again.get("page_state_list") or []:
                    if p.get("pageCount") == n:
                        st = p.get("pageProofreadState")
                if st != "OCR_PROOFREADED":
                    raise RuntimeError(f"保存后状态 {st}")
                state.mark(n, "saved", platform_redo=True, words=n_words,
                           line_ends=n_end, gaps=gs)
                reports.append({"page": n, "words": n_words, "line_ends": n_end,
                                "gaps": gs, "gaps_detail": gap["events"], "state": st})
                info(f"✔ 第 {n} 页：平台重识别 {n_words} 字，换行 {n_end}，"
                     f"空隙 {gs}，状态 {st}")
                continue

            if args.from_report:
                from . import rebuild
                rj = Path(cfg["output_dir"]) / "reports" / f"rebuild_page_{n}.json"
                if not rj.exists():
                    raise RuntimeError(f"报告不存在：{rj}")
                rep_src = json.loads(rj.read_text(encoding="utf-8"))
                groups = rebuild.groups_from_report(rep_src)
                rebuilt, groups, rep = rebuild.run_from_groups(
                    img, result["page"], groups)
                ov = Path(cfg["output_dir"]) / "overlays" / f"page_{n}_rebuild.png"
                rebuild.render_overlay(img, groups, ov)
                rep["page"] = n
                reports.append(rep)
                state.add_run({"page": n, "gate": "FROM_REPORT",
                               "ok": rep["ok"], "nWords": rep["n_words"]})
                content = {k: v for k, v in result.items() if k != "page"}
                content["page"] = rebuilt
                if rep["ok"] or args.save_unverified:
                    if not args.dry:
                        resp = api.save_page(token, cfg["book_id"], n, content, uid)
                        if resp.get("code") not in (None, 200):
                            raise RuntimeError(f"保存失败 {resp}")
                        again = api.read_page(token, cfg["book_id"], n,
                                              args.proofread_id)
                        n_back = sum(len(l.get("words") or [])
                                     for l in again["result"]["page"]["lines"])
                        n_sent = sum(len(l.get("words") or [])
                                     for l in rebuilt["lines"])
                        if n_back != n_sent:
                            raise RuntimeError(f"回读字数不一致 {n_sent}→{n_back}")
                        st = None
                        for p in again.get("page_state_list") or []:
                            if p.get("pageCount") == n:
                                st = p.get("pageProofreadState")
                        if st != "OCR_PROOFREADED":
                            raise RuntimeError(f"保存后状态 {st}")
                        state.mark(n, "saved", from_report=True, words=n_sent)
                        info(f"✔ 第 {n} 页：按报告保存 {n_sent} 字，状态 {st}")
                else:
                    info(f"✖ 第 {n} 页：报告自检未通过，未保存；overlay={ov}")
                continue

            if args.apply_fixes:
                from . import pagefix
                spec = (cfg.get("page_fixes") or {}).get(str(n))
                if not spec:
                    raise RuntimeError(f"第 {n} 页没有 page_fixes 配置")
                page = result["page"]
                sx = img.width / float(page["width"])
                sy = img.height / float(page["height"])
                done = pagefix.apply_ops(result, spec, sx, sy)
                _, _, rep = pagefix.check(img, page)
                ov = Path(cfg["output_dir"]) / "overlays" / f"page_{n}_fix.png"
                pagefix.render(img, page, ov)
                rep["page"] = n
                rep["ops"] = done
                reports.append(rep)
                geom = not rep["multi"] and not rep["overlaps"]
                if geom and not args.dry:
                    resp = api.save_page(token, cfg["book_id"], n, result, uid)
                    if resp.get("code") not in (None, 200):
                        raise RuntimeError(f"保存失败 {resp}")
                    again = api.read_page(token, cfg["book_id"], n, args.proofread_id)
                    n_back = sum(len(l.get("words") or [])
                                 for l in again["result"]["page"]["lines"])
                    n_sent = sum(len(l.get("words") or [])
                                 for l in page["lines"])
                    if n_back != n_sent:
                        raise RuntimeError(f"回读字数不一致 {n_sent}→{n_back}")
                    st = None
                    for p in again.get("page_state_list") or []:
                        if p.get("pageCount") == n:
                            st = p.get("pageProofreadState")
                    if st != "OCR_PROOFREADED":
                        raise RuntimeError(f"保存后状态 {st}")
                    state.mark(n, "saved", fixes=done, words=n_sent)
                    info(f"✔ 第 {n} 页：局部修框 {done} 已保存 {n_sent} 字，状态 {st}")
                elif args.dry:
                    info(f"✔ 第 {n} 页：局部修框 dry（{done}）")
                else:
                    info(f"✖ 第 {n} 页：修框后自检未过（多字 {len(rep['multi'])} "
                         f"重叠 {len(rep['overlaps'])}），未保存；overlay={ov}")
                continue

            if args.rebuild:
                from . import rebuild
                from guji_ocr_app.engine import OpenAIVisionClient
                cv = OpenAIVisionClient("http://127.0.0.1:8800/v1", "local",
                                        "bimai", timeout=180)
                # 横排第二意见（Qwen3B）在 CPU 上很慢，默认不做；标题逐字用 BiMai
                ch = None
                rebuilt, groups, rep, meta = rebuild.run_page(
                    img, result["page"], cv, ch,
                    use_det=not args.no_det,
                    det_limit_side_len=args.det_side)
                ov = Path(cfg["output_dir"]) / "overlays" / f"page_{n}_rebuild.png"
                rebuild.render_overlay(img, groups, ov)
                rj = Path(cfg["output_dir"]) / "reports" / f"rebuild_page_{n}.json"
                rj.parent.mkdir(parents=True, exist_ok=True)
                rj.write_text(json.dumps(
                    {"meta": meta, "report": rep,
                     "groups": [{"orient": g.orient,
                                 "bbox": [g.x0, g.y0, g.x1, g.y1],
                                 "text": g.text, "note": g.note,
                                 "boxes": [b.as_tuple() for b in g.boxes]}
                                for g in groups]},
                    ensure_ascii=False, indent=1), encoding="utf-8")
                rep["page"] = n
                rep["overlay"] = str(ov)
                rep["meta"] = meta
                reports.append(rep)
                state.add_run({"page": n, "gate": "REBUILD",
                               "ok": rep["ok"], "nWords": rep["n_words"],
                               "missing": len(rep["missing"]),
                               "multi": len(rep["multi"]),
                               "overlaps": len(rep["overlaps"])})
                content = {k: v for k, v in result.items() if k != "page"}
                content["page"] = rebuilt
                if rep["ok"] or args.save_unverified:
                    if not args.dry:
                        resp = api.save_page(token, cfg["book_id"], n, content, uid)
                        if resp.get("code") not in (None, 200):
                            raise RuntimeError(f"保存失败 {resp}")
                        again = api.read_page(token, cfg["book_id"], n,
                                              args.proofread_id)
                        n_back = sum(len(l.get("words") or [])
                                     for l in again["result"]["page"]["lines"])
                        n_sent = sum(len(l.get("words") or [])
                                     for l in rebuilt["lines"])
                        if n_back != n_sent:
                            raise RuntimeError(f"回读字数不一致 {n_sent}→{n_back}")
                        st = None
                        for p in again.get("page_state_list") or []:
                            if p.get("pageCount") == n:
                                st = p.get("pageProofreadState")
                        if st != "OCR_PROOFREADED":
                            raise RuntimeError(f"保存后状态 {st}")
                        state.mark(n, "saved", rebuild=True, words=n_sent,
                                   ok=rep["ok"])
                        info(f"✔ 第 {n} 页：重建 {n_sent} 字已保存，状态 {st}")
                    else:
                        info(f"✔ 第 {n} 页：重建 dry 通过（{rep['n_words']} 字）")
                else:
                    state.mark(n, "rebuilt_review", ok=False,
                               missing=len(rep["missing"]),
                               multi=len(rep["multi"]))
                    info(f"✖ 第 {n} 页：重建自检未通过（漏 {len(rep['missing'])} "
                         f"多字 {len(rep['multi'])} 重叠 {len(rep['overlaps'])}），"
                         f"未保存；overlay={ov}")
                continue

            if args.drop_empty:
                removed = 0
                for l in result["page"]["lines"]:
                    ws = [w for w in (l.get("words") or []) if (w.get("text") or "") != ""]
                    removed += len(l.get("words") or []) - len(ws)
                    l["words"] = ws
                result["page"]["lines"] = [l for l in result["page"]["lines"] if l.get("words")]
                if not args.dry:
                    resp = api.save_page(token, cfg["book_id"], n, result, uid)
                    if resp.get("code") not in (None, 200):
                        raise RuntimeError(f"保存失败 {resp}")
                    state.mark(n, "saved", dropped=removed)
                info(f"✔ 第 {n} 页：删除空框 {removed} 个，已保存")
                continue

            if args.reversed:
                from . import layout
                bands = (cfg.get("reversed_bands") or {}).get(str(n))
                if not bands:
                    raise RuntimeError(f"第 {n} 页没有配置反色带")
                cnt = layout.reversed_boxes(result, bands)
                if not args.dry:
                    resp = api.save_page(token, cfg["book_id"], n, result, uid)
                    if resp.get("code") not in (None, 200):
                        raise RuntimeError(f"保存失败 {resp}")
                    again = api.read_page(token, cfg["book_id"], n, args.proofread_id)
                    st = None
                    for p in again.get("page_state_list") or []:
                        if p.get("pageCount") == n:
                            st = p.get("pageProofreadState")
                    if st != "OCR_PROOFREADED":
                        raise RuntimeError(f"保存后状态 {st}")
                    state.mark(n, "saved", reversed=cnt)
                info(f"✔ 第 {n} 页：反色列补框 {cnt} 个，已保存")
                continue

            if args.repair_columns:
                from . import reversed as rv
                spec = (cfg.get("column_repairs") or {}).get(str(n))
                if not spec:
                    raise RuntimeError(f"第 {n} 页没有配置列修复")
                added, patched = 0, 0
                for c in spec.get("replace") or []:
                    added += rv.replace_column(result, c["x0"], c["x1"], c["segments"],
                                               c["text"], c.get("y_min"), c.get("y_max"))
                for c in spec.get("prepend") or []:
                    added += rv.prepend_column(result, c["x0"], c["x1"], c["segments"], c["text"])
                patched = rv.patch_texts(result, spec.get("texts") or [])
                total = sum(len(l.get("words") or []) for l in result["page"]["lines"])
                if not args.dry:
                    resp = api.save_page(token, cfg["book_id"], n, result, uid)
                    if resp.get("code") not in (None, 200):
                        raise RuntimeError(f"保存失败 {resp}")
                    again = api.read_page(token, cfg["book_id"], n, args.proofread_id)
                    st = None
                    for p in again.get("page_state_list") or []:
                        if p.get("pageCount") == n:
                            st = p.get("pageProofreadState")
                    back = sum(len(l.get("words") or []) for l in again["result"]["page"]["lines"])
                    if back != total:
                        raise RuntimeError(f"回读字数不一致 {total} → {back}")
                    if st != "OCR_PROOFREADED":
                        raise RuntimeError(f"保存后状态 {st}")
                    state.mark(n, "saved", repaired=added, patched=patched, words=total)
                info(f"✔ 第 {n} 页：列重建 {added} 框，改字 {patched}，共 {total} 字"
                     + ("" if not args.dry else "（dry）"))
                continue

            if args.table:
                from . import layout
                if not layout.mark_table_page(result):
                    raise RuntimeError(f"第 {n} 页没有可标注的字框")
                if not args.dry:
                    resp = api.save_page(token, cfg["book_id"], n, result, uid)
                    if resp.get("code") not in (None, 200):
                        raise RuntimeError(f"保存失败 {resp}")
                    again = api.read_page(token, cfg["book_id"], n, args.proofread_id)
                    st = None
                    for p in again.get("page_state_list") or []:
                        if p.get("pageCount") == n:
                            st = p.get("pageProofreadState")
                    if st != "OCR_PROOFREADED":
                        raise RuntimeError(f"保存后状态 {st}")
                    state.mark(n, "saved", table=True)
                rep = {"page": n, "table": True, "seconds": round(time.time() - t0, 1)}
                reports.append(rep)
                state.add_run(rep)
                info(f"✔ 第 {n} 页：按表格处理 [=此处为表格=] 已保存")
                continue

            if args.verify:
                from .verify import verify_page
                from guji_ocr_app.engine import OpenAIVisionClient
                client = OpenAIVisionClient("http://127.0.0.1:8800/v1", "local", "bimai", timeout=180)
                img_rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
                g = verify_page(result, img, img_rgb, client)
                gate = "ACCEPT" if g["accept"] else "REVIEW"
                rep = {"page": n, "gate": gate, "nWords": g["nWords"], "nAgree": g["nAgree"],
                       "nVariants": g["nVariants"], "nRealFlags": g["nRealFlags"],
                       "nNoVote": g["nNoVote"], "noVoteRate": g["noVoteRate"],
                       "boxFixes": g["boxFixes"], "recolumned": g["recolumned"],
                       "lineEnds": g["lineEnds"], "blankGaps": g["blankGaps"],
                       "blanks": g["blanks"], "layoutAbnormal": g["layoutAbnormal"]}
                if g["accept"] and not args.dry:
                    for f in g["boxFixList"]:
                        result["page"]["lines"][f["li"]]["words"][f["wi"]]["position"] = f["new_pos"]
                    resp = api.save_page(token, cfg["book_id"], n, result, uid)
                    if resp.get("code") not in (None, 200):
                        raise RuntimeError(f"保存失败 {resp}")
                    again = api.read_page(token, cfg["book_id"], n, args.proofread_id)
                    st = None
                    for p in again.get("page_state_list") or []:
                        if p.get("pageCount") == n:
                            st = p.get("pageProofreadState")
                    rep["pageState"] = st
                    if st != "OCR_PROOFREADED":
                        raise RuntimeError(f"保存后状态 {st}")
                    state.mark(n, "saved", gate=gate, boxFixes=g["boxFixes"])
                elif g["accept"]:
                    state.mark(n, "checked", gate=gate)
                else:
                    reasons = []
                    if g.get("layoutAbnormal"):
                        reasons.append("复杂版式")
                    if g.get("nRealFlags"):
                        reasons.append(f"真分歧{g['nRealFlags']}")
                    if g.get("noVoteRate", 0) > 0.15:
                        reasons.append(f"无票{g['noVoteRate']:.1%}")
                    shot = None
                    try:
                        import shutil
                        ed = Path(cfg["state_dir"]) / "escalations"
                        ed.mkdir(parents=True, exist_ok=True)
                        shot = str(ed / f"page_{n}.jpg")
                        shutil.copyfile(img_path, shot)
                    except Exception:
                        pass
                    escalate.write(cfg, n, reasons or ["REVIEW"], details={
                        "realFlags": g.get("realFlags"), "layoutAbnormal": g.get("layoutAbnormal"),
                        "noVote": g.get("nNoVote"), "boxFixes": g.get("boxFixes"),
                    }, screenshot=shot)
                    state.mark(n, "escalated", gate=gate, reasons=reasons)
                    info(f"ESCALATE 第 {n} 页：{reasons}  截图={shot}")
                rep["seconds"] = round(time.time() - t0, 1)
                reports.append(rep)
                state.add_run({"page": n, **{k: rep.get(k) for k in (
                    "gate", "nAgree", "nRealFlags", "nNoVote", "boxFixes", "seconds")}})
                info(f"✔ 第 {n} 页：{gate} 一致{g['nAgree']} 异体{g['nVariants']} "
                     f"真分歧{g['nRealFlags']} 无票{g['nNoVote']}({g['noVoteRate']:.1%}) "
                     f"扩框{g['boxFixes']} 重切{g['recolumned']} 换行{g['lineEnds']} "
                     f"空白{g['blanks']}/{g['blankGaps']}")
                continue

            rep = boxfix.analyze(result, img)
            rep["page"] = n

            # 低分字
            low = []
            for li, ln in enumerate(result["page"].get("lines") or []):
                for w in ln.get("words") or []:
                    if (w.get("score") or 100) < 60:
                        low.append({"li": li, "text": w.get("text"), "score": w.get("score")})
            rep["lowConfidence"] = low

            fixed = 0
            if args.fix_boxes and not args.dry:
                fixed = apply_box_fixes(result, img)

            if not args.dry:
                resp = api.save_page(token, cfg["book_id"], n, result, uid)
                code = resp.get("code")
                rep["save"] = {"code": code, "msg": resp.get("msg")}
                if code not in (None, 200):
                    raise RuntimeError(f"保存失败 code={code} msg={resp.get('msg')}")
                again = api.read_page(token, cfg["book_id"], n, args.proofread_id)
                n2 = sum(len(l.get("words") or []) for l in (again["result"]["page"].get("lines") or []))
                n1 = sum(len(l.get("words") or []) for l in (result["page"].get("lines") or []))
                rep["verified"] = (n1 == n2)
                if not rep["verified"]:
                    raise RuntimeError("回读字数不一致")
                state_val = None
                for p in again.get("page_state_list") or []:
                    if p.get("pageCount") == n:
                        state_val = p.get("pageProofreadState")
                rep["pageState"] = state_val
                if state_val != "OCR_PROOFREADED":
                    raise RuntimeError(f"保存后页面状态仍为 {state_val}（应为 OCR_PROOFREADED）")
                state.mark(n, "saved", fixed=fixed, issues=rep["nIssues"], pageState=state_val)
            else:
                state.mark(n, "checked", issues=rep["nIssues"])

            rep["seconds"] = round(time.time() - t0, 1)
            reports.append(rep)
            state.add_run({k: rep[k] for k in ("page", "nWords", "nIssues", "kinds", "seconds")})
            info(f"✔ 第 {n} 页：{rep['nWords']} 字，问题 {rep['nIssues']} {rep['kinds']}，"
                 f"低分 {len(low)}，扩框 {fixed}，保存={rep.get('save')} 校验={rep.get('verified')}")
        except Exception as e:
            error(f"第 {n} 页失败并停止：{e}")
            state.mark(n, "error", error=str(e))
            state.add_run({"page": n, "error": str(e)})
            return 3

    out = Path(cfg["output_dir"]) / "reports" / f"run_{today()}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(reports, ensure_ascii=False, indent=1), encoding="utf-8")
    info(f"全部完成，报告：{out}")
    pending = escalate.list_pending(cfg)
    if pending:
        info(f"需要 AI 处理（升级队列）：{[p['page'] for p in pending]}")
        return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
