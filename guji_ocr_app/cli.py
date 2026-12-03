"""Command-line interface."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .confusions import Confusions
from .config import Config
from .evaluate import (align_errors, alignment_ops, classify_errors, detection,
                       score, segment_accuracy, spearman)
from .langmodel import build_bigram
from .pipeline import Recognizer
from .translate import Translator, _find, _strip_suspect

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def _collect(path: Path) -> list[Path]:
    if path.is_dir():
        return sorted(p for p in path.iterdir()
                      if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    return [path]


def cmd_recognize(args: argparse.Namespace) -> int:
    cfg = Config.load(args.config)
    if args.mode:
        cfg.layout_mode = args.mode
    if args.correct:
        cfg.correct_enabled = True
    if args.translate:
        cfg.translate_enabled = True
    if args.no_verify:
        cfg.verify_enabled = False
    if args.no_collate:
        cfg.collate_enabled = False
    if args.no_faithfulness:
        cfg.translate_faithfulness = False
    if args.views:
        cfg.ocr_views = [v.strip() for v in args.views.split(",") if v.strip()]
    if args.verify_model:
        cfg.verify_model = args.verify_model
    if args.source_dir:
        cfg.source_dir = args.source_dir
    if args.keep_verify_crops:
        cfg.verify_keep_crops = True
    if getattr(args, "ocr_engine", None):
        cfg.ocr_engine = args.ocr_engine
    if args.ocr_model:
        cfg.ocr_model = args.ocr_model
        cfg.ocr_models = []
    if args.ocr_base_url:
        cfg.ocr_base_url = args.ocr_base_url
    if args.second_model:
        cfg.ocr_second_model = args.second_model
    if args.second_base_url:
        cfg.ocr_second_base_url = args.second_base_url
    if args.superres:
        cfg.superres_enabled = True
    if args.sr_model:
        cfg.sr_model = args.sr_model
    if args.sr_algo:
        cfg.sr_algo = args.sr_algo
    if args.max_side is not None:
        cfg.max_side = args.max_side
    rec = Recognizer(cfg)

    src = Path(args.input)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    files = _collect(src)
    if not files:
        print(f"未找到图片: {src}", file=sys.stderr)
        return 1

    prev_tail = ""
    for path in files:
        keep = out / "preprocess" / f"{path.stem}_enhanced.png" if args.keep_preprocessed else None
        crop_dir = out / "verify" if cfg.verify_keep_crops else None
        print(f"[识别] {path.name}", flush=True)
        started = time.time()
        result = rec.recognize_file(path, page_pass=not args.no_page_pass,
                                    keep=keep, prev_tail=prev_tail,
                                    crop_dir=crop_dir)
        elapsed = time.time() - started

        (out / f"{path.stem}.txt").write_text(result.text + "\n", encoding="utf-8")
        (out / f"{path.stem}.json").write_text(result.to_json(), encoding="utf-8")

        disputed = sum(c.get("disputed", 0) for c in result.consensus)
        print(f"  列数={len(result.column_texts)} 字数={len(result.text.replace(chr(10), ''))}"
              f" 视角={len(result.views)} 分歧字={disputed} 复核={len(result.verification)}"
              f" 用时={elapsed:.1f}s")
        if result.view_errors:
            print(f"  告警: {'; '.join(result.view_errors[:3])}")

        if cfg.correct_enabled:
            corrected = rec.proofread(result)
            (out / f"{path.stem}.corrected.txt").write_text(corrected + "\n", encoding="utf-8")
            print(f"  校勘 → {path.stem}.corrected.txt")

        if cfg.translate_enabled:
            report = rec.translate(result, source="raw")
            entries = rec.recheck_suspects(result, report)
            if result.rechecked_text:
                (out / f"{path.stem}.verified.txt").write_text(
                    result.rechecked_text + "\n", encoding="utf-8")
            if entries:
                (out / f"{path.stem}.recheck.json").write_text(
                    json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")
            if args.translate_source == "verified" and result.rechecked_text:
                report = rec.translate(result, source="verified")
            _write_translation(out, path.stem, report)
            result.translation = report.to_text()
            result.translation_fluency = round(report.fluency, 2)
            result.translation_estimated_accuracy = round(report.estimated_accuracy, 4)
            result.translation_suspects = [s.to_dict() for s in report.suspects]
            result.translation_model = report.model
            faith = (f" 忠实度={report.faithfulness_score:.1f}"
                     if report.faithfulness_score is not None else "")
            print(f"  通顺度={report.fluency:.1f} 疑误字={report.flagged_chars}"
                  f" 估计准确率={report.estimated_accuracy * 100:.2f}%{faith}"
                  f" → {path.stem}.translation.txt")

        (out / f"{path.stem}.json").write_text(result.to_json(), encoding="utf-8")
        prev_tail = result.column_texts[-1] if result.column_texts else prev_tail
    print(f"完成，输出目录: {out}")
    return 0


def _write_translation(out: Path, stem: str, report) -> None:
    (out / f"{stem}.translation.txt").write_text(report.to_text() + "\n", encoding="utf-8")
    (out / f"{stem}.translation.json").write_text(report.to_json() + "\n", encoding="utf-8")


def cmd_translate(args: argparse.Namespace) -> int:
    cfg = Config.load(args.config)
    src = Path(args.input)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    if src.is_dir():
        files = sorted(p for p in src.iterdir()
                       if p.is_file() and p.suffix.lower() == ".txt"
                       and not p.stem.endswith(".translation")
                       and not p.stem.endswith(".corrected"))
    elif src.is_file():
        files = [src]
    else:
        print(f"未找到输入: {src}", file=sys.stderr)
        return 1
    if not files:
        print(f"未找到文本文件: {src}", file=sys.stderr)
        return 1

    translator = Translator(
        base_url=cfg.translate_base_url, api_key=cfg.translate_api_key,
        model=cfg.translate_model, temperature=cfg.translate_temperature,
        max_tokens=cfg.translate_max_tokens, timeout=cfg.translate_timeout,
        chunk_chars=cfg.translate_chunk_chars, json_mode=cfg.translate_json_mode,
        faithfulness=cfg.translate_faithfulness and not args.no_faithfulness,
        glossary_path=cfg.translate_glossary or None,
        context_chars=cfg.translate_context_chars,
    )
    prev_text = ""
    for k, path in enumerate(files):
        if args.source != "raw" and src.is_dir():
            suffix = ".corrected.txt" if args.source == "corrected" else ".verified.txt"
            alt = path.with_name(f"{path.stem}{suffix}")
            if alt.exists():
                path = alt
        print(f"[翻译] {path.name}", flush=True)
        lines = path.read_text(encoding="utf-8").splitlines()
        next_text = ""
        if k + 1 < len(files):
            try:
                nxt = files[k + 1].read_text(encoding="utf-8").splitlines()
                next_text = nxt[0] if nxt else ""
            except OSError:
                next_text = ""
        report = translator.translate_lines(lines, context_prev=prev_text,
                                            context_next=next_text)
        stem = (path.stem.replace(".corrected", "").replace(".verified", ""))
        _write_translation(out, stem, report)
        faith = (f" 忠实度={report.faithfulness_score:.1f}"
                 if report.faithfulness_score is not None else "")
        print(f"  通顺度={report.fluency:.1f} 疑误字={report.flagged_chars}"
              f" 估计准确率={report.estimated_accuracy * 100:.2f}%{faith}")
        if lines:
            prev_text = lines[-1]
    print(f"完成，输出目录: {out}")
    return 0


def _load_translation(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def cmd_eval_translation(args: argparse.Namespace) -> int:
    """Compare translation-derived signals with ground-truth character accuracy."""
    gt_dir = Path(args.gt)
    pred_dir = Path(args.pred)
    rows = []
    chunk_pairs = []
    details = []

    for gt_file in sorted(gt_dir.glob("*.txt")):
        report = _load_translation(pred_dir / f"{gt_file.stem}.translation.json")
        if not report:
            print(f"[缺失] {gt_file.stem}.translation.json（先运行 translate）")
            continue
        gt_text = gt_file.read_text(encoding="utf-8")
        pred_text = report.get("source_text", "")
        gt_n = "".join(ch for ch in gt_text if not ch.isspace())
        pred_n = "".join(ch for ch in pred_text if not ch.isspace())
        s = score(gt_text, pred_text)
        edits, error_pos, missing = align_errors(gt_n, pred_n)
        ops = alignment_ops(gt_n, pred_n)

        flagged = set()
        suspect_rows = []
        for suspect in report.get("suspects", []):
            wrong = _strip_suspect(suspect.get("wrong", ""))
            suggestion = _strip_suspect(suspect.get("suggestion", ""))
            start = _find(pred_n, wrong) if wrong else -1
            if start < 0:
                hits = set()
            elif suggestion and len(suggestion) == len(wrong):
                hits = {start + i for i, ch in enumerate(wrong) if ch != suggestion[i]}
            else:
                hits = set(range(start, start + len(wrong)))
            flagged |= hits
            suspect_rows.append((suspect, start, bool(hits & error_pos)))
        det = detection(flagged, error_pos, missing)
        faith = report.get("faithfulness_score")

        row = {
            "page": gt_file.stem,
            "chars": s.total_gt,
            "edits": edits,
            "actual": s.accuracy,
            "fluency": float(report.get("fluency", 0.0)),
            "estimated": float(report.get("estimated_accuracy", 0.0)),
            "faithfulness": float(faith) if faith is not None else None,
            "flagged": det.flagged,
            "precision": det.precision,
            "recall": det.recall,
        }
        rows.append(row)
        details.append((gt_file.stem, suspect_rows, pred_n))

        for seg in report.get("segments", []):
            units = seg.get("sentences") or [seg]
            for unit in units:
                if unit.get("start") is None:
                    continue
                length = len(unit.get("text", ""))
                if not length:
                    continue
                start = int(unit["start"])
                unit_gt, unit_errors = segment_accuracy(ops, start, start + length)
                if unit_gt:
                    chunk_pairs.append((float(unit.get("fluency", 0.0)),
                                        1.0 - unit_errors / unit_gt))

    if not rows:
        print("没有可评估的翻译结果")
        return 1

    header = ("页面 | 字数 | 编辑距离 | 实际准确率 | 通顺度 | 忠实度"
              " | 疑误字数 | 标记精度 | 标记召回")
    print(header)
    print("-" * 86)
    for r in rows:
        faith = f"{r['faithfulness']:.1f}" if r["faithfulness"] is not None else "—"
        print(f"{r['page']} | {r['chars']} | {r['edits']} | {r['actual'] * 100:.2f}%"
              f" | {r['fluency']:.1f} | {faith}"
              f" | {r['flagged']}"
              f" | {r['precision'] * 100:.1f}% | {r['recall'] * 100:.1f}%")

    total_chars = sum(r["chars"] for r in rows)
    total_edits = sum(r["edits"] for r in rows)
    actual = max(0.0, 1.0 - total_edits / total_chars) if total_chars else 0.0
    avg_fluency = sum(r["fluency"] * r["chars"] for r in rows) / total_chars if total_chars else 0.0
    estimated = sum(r["estimated"] * r["chars"] for r in rows) / total_chars if total_chars else 0.0
    faith_rows = [r for r in rows if r["faithfulness"] is not None]
    faith_chars = sum(r["chars"] for r in faith_rows)
    avg_faith = (sum(r["faithfulness"] * r["chars"] for r in faith_rows) / faith_chars
                 if faith_chars else None)
    print("-" * 86)
    faith_total = f"{avg_faith:.1f}" if avg_faith is not None else "—"
    print(f"合计 | {total_chars} | {total_edits} | {actual * 100:.2f}%"
          f" | {avg_fluency:.1f} | {faith_total} | | |")
    print(f"估计准确率 {estimated * 100:.2f}%  vs  实际准确率 {actual * 100:.2f}%"
          f"  （偏差 {(estimated - actual) * 100:+.2f} 个百分点）")

    rho_page = spearman([r["fluency"] for r in rows], [r["actual"] for r in rows])
    rho_chunk = spearman([a for a, _ in chunk_pairs], [b for _, b in chunk_pairs])
    rho_faith = (spearman([r["faithfulness"] for r in faith_rows],
                          [r["actual"] for r in faith_rows])
                 if len(faith_rows) >= 3 else None)
    if rho_page is not None:
        print(f"页面级 Spearman(通顺度, 实际准确率) = {rho_page:.3f}（n={len(rows)}）")
    else:
        print(f"页面级 Spearman 需至少 3 页，当前 {len(rows)} 页")
    if rho_chunk is not None:
        print(f"分块级 Spearman(通顺度, 实际准确率) = {rho_chunk:.3f}（n={len(chunk_pairs)}）")
    if rho_faith is not None:
        print(f"页面级 Spearman(忠实度, 实际准确率) = {rho_faith:.3f}"
              f"（n={len(faith_rows)}）")

    for name, suspects, pred_n in details:
        print(f"\n{name} 疑误标记逐条核对：")
        if not suspects:
            print("  （无）")
        for suspect, start, is_hit in suspects:
            where = f"第{start + 1}字" if start >= 0 else "未定位"
            verdict = "命中" if is_hit else "存疑/误报"
            fix = f" → 疑為「{suspect.get('suggestion', '')}」" if suspect.get("suggestion") else ""
            print(f"  [{verdict}] {where}「{suspect.get('wrong', '')}」{fix}"
                  f"：{suspect.get('reason', '')}")

    if args.report:
        _write_validation_report(Path(args.report), rows, total_chars, total_edits,
                                 actual, avg_fluency, avg_faith, estimated,
                                 rho_page, rho_chunk, rho_faith, details)
        print(f"\n报告已写入 {args.report}")
    return 0


def _write_validation_report(path: Path, rows, total_chars, total_edits, actual,
                             avg_fluency, avg_faith, estimated, rho_page,
                             rho_chunk, rho_faith, details) -> None:
    lines = [
        "# 翻译校验 OCR 识别质量",
        "",
        "> 翻译环节只作校验与定位，不改动 OCR 原文。"
        "「估计准确率」= 1 − 疑误标记字数 / 总字数。"
        "忠实度为译后逐句对照原文自检（增/删/臆测/误译）。",
        "",
        "| 页面 | 字数 | 编辑距离 | 实际字准确率 | 通顺度 | 忠实度 | 疑误标记字数 | 标记精度 | 标记召回 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        faith = f"{r['faithfulness']:.1f}" if r["faithfulness"] is not None else "—"
        lines.append(f"| {r['page']} | {r['chars']} | {r['edits']} | {r['actual'] * 100:.2f}%"
                     f" | {r['fluency']:.1f} | {faith} | {r['flagged']}"
                     f" | {r['precision'] * 100:.1f}% | {r['recall'] * 100:.1f}% |")
    acc = max(0.0, 1.0 - total_edits / total_chars) if total_chars else 0.0
    faith_total = f"{avg_faith:.1f}" if avg_faith is not None else "—"
    lines += [
        f"| **合计** | {total_chars} | {total_edits} | **{acc * 100:.2f}%**"
        f" | **{avg_fluency:.1f}** | **{faith_total}** | | | |",
        "",
        f"- 估计准确率：{estimated * 100:.2f}%",
        f"- 实际准确率：{actual * 100:.2f}%",
        f"- 页面级 Spearman(通顺度)：{'样本不足（<3 页）' if rho_page is None else f'{rho_page:.3f}'}",
        f"- 分块级 Spearman(通顺度)：{'样本不足（<3 块）' if rho_chunk is None else f'{rho_chunk:.3f}'}",
        f"- 页面级 Spearman(忠实度)：{'样本不足（<3 页）' if rho_faith is None else f'{rho_faith:.3f}'}",
        "",
        "## 疑误标记逐条核对",
        "",
    ]
    for name, suspects, _ in details:
        lines.append(f"### {name}")
        lines.append("")
        if not suspects:
            lines.append("无标记。")
        else:
            lines += ["| 判定 | 位置 | 原文片段 | 建议 | 理由 |", "|---|---|---|---|---|"]
            for suspect, start, is_hit in suspects:
                where = f"第 {start + 1} 字" if start >= 0 else "未定位"
                verdict = "命中真实错误" if is_hit else "存疑/误报"
                lines.append(f"| {verdict} | {where} | {suspect.get('wrong', '')}"
                             f" | {suspect.get('suggestion', '')} | {suspect.get('reason', '')} |")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def cmd_eval(args: argparse.Namespace) -> int:
    gt_dir = Path(args.gt)
    pred_dir = Path(args.pred)
    confusions = Confusions()
    total_gt = total_edit = 0
    rows = []
    breakdowns = []
    for gt_file in sorted(gt_dir.glob("*.txt")):
        pred_file = pred_dir / gt_file.name
        if not pred_file.exists():
            alt = pred_dir / f"{gt_file.stem}.verified.txt"
            if not alt.exists():
                alt = pred_dir / f"{gt_file.stem}.corrected.txt"
            if alt.exists():
                pred_file = alt
        if not pred_file.exists():
            print(f"[缺失] {pred_file}")
            continue
        gt_text = gt_file.read_text(encoding="utf-8")
        pred_text = pred_file.read_text(encoding="utf-8")
        s = score(gt_text, pred_text, gt_text.splitlines(), pred_text.splitlines())
        total_gt += s.total_gt
        total_edit += s.edits
        bd = classify_errors(gt_text, pred_text, confusions)
        rows.append((gt_file.stem, s.total_gt, s.edits, s.accuracy))
        breakdowns.append((gt_file.stem, bd))

    for name, n, e, acc in rows:
        bd = next(b for g, b in breakdowns if g == name)
        print(f"{name}: {n} 字, 编辑距离 {e}, 字准确率 {acc * 100:.2f}%"
              f" （{bd.summary()}）")
        for a, b in bd.shape:
            print(f"    形近: {a} → {b}")
        for a, b in bd.other_sub:
            print(f"    替换: {a} → {b}")
        if bd.extra:
            print(f"    多字: {''.join(bd.extra)}")
        if bd.missing:
            print(f"    脱字: {''.join(bd.missing)}")
    if total_gt:
        acc = max(0.0, 1.0 - total_edit / total_gt)
        print(f"合计: {total_gt} 字, 编辑距离 {total_edit}, 字准确率 {acc * 100:.2f}%"
              f" (CER {100 - acc * 100:.2f}%)")
        agg = {"shape": 0, "other_sub": 0, "extra": 0, "missing": 0}
        for _, bd in breakdowns:
            agg["shape"] += len(bd.shape)
            agg["other_sub"] += len(bd.other_sub)
            agg["extra"] += len(bd.extra)
            agg["missing"] += len(bd.missing)
        print(f"错误分类: 形近替换 {agg['shape']}，其他替换 {agg['other_sub']}，"
              f"多字 {agg['extra']}，脱字 {agg['missing']}")

    if args.report and rows:
        _write_eval_report(Path(args.report), rows, breakdowns,
                           total_gt, total_edit)
        print(f"报告已写入 {args.report}")
    return 0


def _write_eval_report(path: Path, rows, breakdowns, total_gt: int,
                       total_edit: int) -> None:
    acc = max(0.0, 1.0 - total_edit / total_gt) if total_gt else 0.0
    lines = [
        "# 识别评估报告",
        "",
        f"合计：{total_gt} 字，编辑距离 {total_edit}，"
        f"字准确率 **{acc * 100:.2f}%**（CER {100 - acc * 100:.2f}%）",
        "",
        "| 页面 | 字数 | 编辑距离 | 字准确率 | 形近替换 | 其他替换 | 多字 | 脱字 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, n, e, a in rows:
        bd = next(b for g, b in breakdowns if g == name)
        lines.append(f"| {name} | {n} | {e} | {a * 100:.2f}% | {len(bd.shape)}"
                     f" | {len(bd.other_sub)} | {len(bd.extra)} | {len(bd.missing)} |")
    lines += ["", "## 逐条错误", ""]
    for name, bd in breakdowns:
        lines.append(f"### {name}")
        lines.append("")
        if not bd.total:
            lines.append("无错误。")
        else:
            for a, b in bd.shape:
                lines.append(f"- 形近替换：{a} → {b}")
            for a, b in bd.other_sub:
                lines.append(f"- 其他替换：{a} → {b}")
            if bd.extra:
                lines.append(f"- 多字：{''.join(bd.extra)}")
            if bd.missing:
                lines.append(f"- 脱字：{''.join(bd.missing)}")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def cmd_build_lm(args: argparse.Namespace) -> int:
    cache = args.cache or str(Path(__file__).with_name(".cache") / "lm_bigram.json.gz")
    build_bigram(args.corpus, cache, max_chars=args.max_chars,
                 min_count=args.min_count)
    print("之后在 config.yaml 设置 langmodel.cache 为该路径即可启用。")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="guji-ocr",
        description="中国古籍图片识别（行草/竖排）：版面切列 + 视觉大模型 OCR",
    )
    p.add_argument("--config", default=None, help="config.yaml 路径")
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("recognize", help="识别图片或目录")
    r.add_argument("input")
    r.add_argument("-o", "--output", default="out")
    r.add_argument("--mode", choices=["column", "page"], default=None,
                   help="column=逐列识别（默认）, page=整页识别")
    r.add_argument("--no-page-pass", action="store_true",
                   help="只做逐列识别，不再整页复核")
    r.add_argument("--correct", action="store_true", help="启用 LLM 校勘")
    r.add_argument("--translate", action="store_true",
                   help="识别后追加文言文翻译，输出通顺度与疑误字校验")
    r.add_argument("--translate-source", choices=["raw", "verified"], default="raw",
                   help="翻译用原始识别文本（默认）或字级复核后的文本")
    r.add_argument("--views", default=None,
                   help="覆盖多视角，逗号分隔：page,halves,columns（如 page,columns）")
    r.add_argument("--no-verify", action="store_true",
                   help="关闭分歧字的稀疏字级复核")
    r.add_argument("--no-collate", action="store_true",
                   help="关闭证据约束校勘（参考原文/文本提名/单字复核）")
    r.add_argument("--ocr-engine", choices=["openai", "bimai", "ensemble", "local"],
                   default=None,
                   help="覆盖识别引擎：ensemble=双模型；bimai=仅BiMai；openai=本地VLM；local=传统OCR")
    r.add_argument("--second-model", default=None, help="ensemble 第二模型名")
    r.add_argument("--second-base-url", default=None, help="ensemble 第二模型地址")
    r.add_argument("--ocr-model", default=None, help="覆盖视觉模型名（如 qwen2.5vl:7b）")
    r.add_argument("--ocr-base-url", default=None,
                   help="覆盖视觉服务地址（如 http://127.0.0.1:11434/v1）")
    r.add_argument("--verify-model", default=None, help="字级复核使用的视觉模型")
    r.add_argument("--source-dir", default=None,
                   help="已知版本原文目录（按页名匹配 txt），用作检索约束")
    r.add_argument("--keep-verify-crops", action="store_true",
                   help="保存复核小图到 out/verify/")
    r.add_argument("--no-faithfulness", action="store_true",
                   help="关闭译后忠实性自检")
    r.add_argument("--superres", action="store_true",
                   help="识别前做超分高清化（需 opencv-contrib）")
    r.add_argument("--sr-model", default=None, help="超分模型路径（.pb）")
    r.add_argument("--sr-algo", choices=["espcn", "fsrcnn", "edsr"], default=None,
                   help="超分算法")
    r.add_argument("--max-side", type=int, default=None,
                   help="送视觉模型前最长边上限（0=不限制）")
    r.add_argument("--keep-preprocessed", action="store_true",
                   help="保存增强后的图片")
    r.set_defaults(func=cmd_recognize)

    e = sub.add_parser("eval", help="与人工基准比对字准确率")
    e.add_argument("--gt", required=True, help="基准 txt 目录（与图片同名）")
    e.add_argument("--pred", required=True, help="识别结果目录")
    e.add_argument("--report", default=None, help="可选：Markdown 报告路径")
    e.set_defaults(func=cmd_eval)

    t = sub.add_parser("translate", help="对已有识别文本做断句翻译与疑误校验")
    t.add_argument("input", help="识别结果目录或单个 txt")
    t.add_argument("-o", "--output", default="out/translation")
    t.add_argument("--source", choices=["raw", "corrected", "verified"],
                   default="raw",
                   help="raw=原始识别文本（默认）；corrected=校勘后；verified=字级复核后")
    t.add_argument("--no-faithfulness", action="store_true",
                   help="关闭译后忠实性自检")
    t.set_defaults(func=cmd_translate)

    lm = sub.add_parser("build-lm", help="从古籍语料构建字符 bigram 语言模型")
    lm.add_argument("--corpus", required=True,
                    help="corpus.jsonl 路径（每行含 content 字段）")
    lm.add_argument("--cache", default=None, help="输出缓存路径（.json.gz）")
    lm.add_argument("--max-chars", type=int, default=None,
                    help="最多读取多少字（调试时可用，默认全部）")
    lm.add_argument("--min-count", type=int, default=2,
                    help="二字组最低出现次数（默认 2）")
    lm.set_defaults(func=cmd_build_lm)

    v = sub.add_parser("eval-translation",
                       help="用人工基准检验翻译通顺度/疑误标记是否反映真实准确率")
    v.add_argument("--gt", required=True, help="基准 txt 目录")
    v.add_argument("--pred", required=True, help="含 *.translation.json 的目录")
    v.add_argument("--report", default=None, help="可选：Markdown 报告路径")
    v.set_defaults(func=cmd_eval_translation)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)
