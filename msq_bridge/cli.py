# -*- coding: utf-8 -*-
"""命令行入口：

  python -m msq_bridge.cli convert  --result out/1.json --out page.json
  python -m msq_bridge.cli fill     --page page.json --result out/1.json --out filled.json
  python -m msq_bridge.cli preview  --page filled.json --image 1.jpg --out preview.html
  python -m msq_bridge.cli login    --user msq张三
  python -m msq_bridge.cli fetch    --book-id 123 --page-num 1 --out page.json
  python -m msq_bridge.cli push     --book-id 123 --page-num 1 --page filled.json --dry-run
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import api, page_model, preview


def _load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _dump(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=1),
                          encoding="utf-8")
    print(f"已写出 {path}")


def _page_of(obj):
    """平台保存的 content 是 {page: {...}, ...}；返回 (容器, page)。"""
    if isinstance(obj, dict) and isinstance(obj.get("page"), dict):
        return obj, obj["page"]
    return {"page": obj}, obj


def _result_texts(result: dict):
    if result.get("column_texts"):
        return result["column_texts"]
    text = result.get("text") or ""
    return [ln for ln in text.splitlines() if ln]


def cmd_convert(args):
    result = _load(args.result)
    if args.image:
        from PIL import Image
        with Image.open(args.image) as im:
            result.setdefault("width", im.width)
            result.setdefault("height", im.height)
    page = page_model.build_page(result, image_path=args.image)
    problems = page_model.validate(page)
    _dump(page, args.out)
    print(f"{len(page['lines'])} 列，"
          f"{sum(len(l['words']) for l in page['lines'])} 字框；"
          f"问题 {len(problems)} 个")
    if args.image:
        preview.write_preview(page, args.image,
                              str(Path(args.out).with_suffix(".html")),
                              "OCR 主动标注预览")


def cmd_fill(args):
    obj, page = _page_of(_load(args.page))
    result = _load(args.result)
    stats = page_model.fill_page(page, _result_texts(result))
    _dump(obj, args.out)
    print(f"对齐：{stats}")
    problems = page_model.validate(page)
    if problems:
        print(f"校验问题 {len(problems)} 个（前 10 条）：")
        for p in problems[:10]:
            print("  -", p)
    if args.image:
        preview.write_preview(page, args.image,
                              str(Path(args.out).with_suffix(".html")),
                              "OCR 回填预览")


def cmd_preview(args):
    page = _load(args.page)
    if "page" in page:
        page = page["page"]
    preview.write_preview(page, args.image, args.out, args.title)
    print(f"已写出 {args.out}")


def cmd_login(args):
    api.browser_login(args.base, args.user, args.password,
                      token_path=args.token_file)


def _client(args):
    token = args.token or api.load_token(args.token_file)
    if not token:
        raise SystemExit("没有 token：先运行 login，或传 --token")
    return api.MsqClient(token, args.base)


def cmd_fetch(args):
    c = _client(args)
    data = c.get_page_result(args.book_id, args.page_num) if not args.mark \
        else c.get_mark_page(args.book_id, args.page_num)
    _dump(data, args.out)
    page = data.get("page", data) if isinstance(data, dict) else {}
    print(f"lines={len(page.get('lines') or [])} "
          f"size={page.get('width')}×{page.get('height')}")


def _find_result(out_dir: Path, stem: str):
    exact = out_dir / f"{stem}.json"
    if exact.exists():
        return exact
    cands = sorted(out_dir.glob("*.json"))
    return cands[0] if cands else None


def cmd_work(args):
    """一页全流程：拉平台页 + 本地 OCR + 回填 + 预览。"""
    import subprocess
    import shutil

    root = Path(__file__).resolve().parent.parent
    work = Path(args.dir)
    work.mkdir(parents=True, exist_ok=True)
    page_path = work / "page.json"
    filled_path = work / "page_filled.json"
    image_path = work / f"page{args.page_num}.jpg"
    ocr_dir = work / "ocr"

    c = _client(args)
    if not page_path.exists() or args.refresh:
        raw = c.get_page_result(args.book_id, args.page_num)
        _dump(raw, page_path)
        c.download_image(args.book_id, args.page_num, image_path)
        print(f"已下载页面图 {image_path}")
    if not image_path.exists():
        c.download_image(args.book_id, args.page_num, image_path)
        print(f"已下载页面图 {image_path}")
    obj, page = _page_of(_load(page_path))

    result_path = _find_result(ocr_dir, image_path.stem) if ocr_dir.exists() else None
    if not result_path or args.refresh_ocr:
        if ocr_dir.exists():
            shutil.rmtree(ocr_dir)
        ocr_dir.mkdir(parents=True)
        print("调用本地 OCR（BiMai + Qwen3B + 证据校勘）...")
        cmd = [sys.executable, "-m", "guji_ocr_app", "recognize",
               str(image_path), "-o", str(ocr_dir)]
        r = subprocess.run(cmd, cwd=str(root),
                           capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
        if r.returncode != 0:
            print(r.stdout[-1500:])
            print(r.stderr[-1500:])
            raise SystemExit("本地 OCR 失败：先启动 BiMai(8800) 和 Ollama(11434)")
        result_path = _find_result(ocr_dir, image_path.stem)
    if not result_path:
        raise SystemExit(f"没找到 OCR 结果：{ocr_dir}")
    result = _load(result_path)

    stats = page_model.fill_page(page, _result_texts(result))
    _dump(obj, filled_path)
    print(f"回填：{stats}")
    preview.write_preview(page, image_path,
                          str(filled_path.with_suffix(".html")),
                          f"第 {args.page_num} 页 回填预览")
    problems = page_model.validate(page)
    print(f"校验问题：{len(problems)} 个")
    for p in problems[:10]:
        print("  -", p)
    print(f"\n核对：{filled_path.with_suffix('.html')}")
    print(f"提交：python -m msq_bridge.cli push --book-id {args.book_id} "
          f"--page-num {args.page_num} --page {filled_path} --dry-run")


def cmd_push(args):
    content, page = _page_of(_load(args.page))
    problems = page_model.validate(page)
    print(f"待保存：{len(page.get('lines') or [])} 列，问题 {len(problems)} 个")
    for p in problems[:10]:
        print("  -", p)
    if args.dry_run:
        print("dry-run：未提交")
        return
    if not args.yes:
        raise SystemExit("真实提交会给平台写入结果，确认后加 --yes")
    c = _client(args)
    info = c.user_info()
    uid = (info.get("data") or info).get("id")
    if not uid:
        raise SystemExit(f"取不到 userId：{info}")
    if args.mark:
        resp = c.mark_page_submit(args.book_id, args.page_num, content, uid,
                                  encrypt=args.encrypt)
    else:
        resp = c.save_page_result(args.book_id, args.page_num, content, uid,
                                  format_text=args.format_text or "")
    print(json.dumps(resp, ensure_ascii=False)[:1000])


def main(argv=None):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser(prog="msq_bridge")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("convert", help="本地 OCR JSON -> 平台 page")
    p.add_argument("--result", required=True)
    p.add_argument("--image")
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_convert)

    p = sub.add_parser("fill", help="用本地 OCR 文字回填平台已有字框")
    p.add_argument("--page", required=True)
    p.add_argument("--result", required=True)
    p.add_argument("--image")
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_fill)

    p = sub.add_parser("preview", help="生成核对 HTML")
    p.add_argument("--page", required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--title", default="标注预览")
    p.set_defaults(func=cmd_preview)

    p = sub.add_parser("login", help="浏览器登录并保存 token")
    p.add_argument("--base", default=api.DEFAULT_BASE)
    p.add_argument("--user", default="")
    p.add_argument("--password", default="")
    p.add_argument("--token-file", default=".msq_token.json")
    p.set_defaults(func=cmd_login)

    p = sub.add_parser("fetch", help="拉取平台页面结果")
    p.add_argument("--book-id", required=True)
    p.add_argument("--page-num", type=int, required=True)
    p.add_argument("--mark", action="store_true", help="取标注页而不是校对页")
    p.add_argument("--out", required=True)
    p.add_argument("--base", default=api.DEFAULT_BASE)
    p.add_argument("--token")
    p.add_argument("--token-file", default=".msq_token.json")
    p.set_defaults(func=cmd_fetch)

    p = sub.add_parser("work", help="一页全流程：拉页+OCR+回填+预览")
    p.add_argument("--book-id", required=True)
    p.add_argument("--page-num", type=int, required=True)
    p.add_argument("--dir", required=True)
    p.add_argument("--refresh", action="store_true", help="重新拉取平台页")
    p.add_argument("--refresh-ocr", action="store_true", help="重新跑本地 OCR")
    p.add_argument("--base", default=api.DEFAULT_BASE)
    p.add_argument("--token")
    p.add_argument("--token-file", default=".msq_token.json")
    p.set_defaults(func=cmd_work)

    p = sub.add_parser("push", help="提交页面结果")
    p.add_argument("--book-id", required=True)
    p.add_argument("--page-num", type=int, required=True)
    p.add_argument("--page", required=True)
    p.add_argument("--mark", action="store_true", help="走标注接口")
    p.add_argument("--encrypt", action="store_true", help="标注接口也加密")
    p.add_argument("--format-text", default="")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--yes", action="store_true")
    p.add_argument("--base", default=api.DEFAULT_BASE)
    p.add_argument("--token")
    p.add_argument("--token-file", default=".msq_token.json")
    p.set_defaults(func=cmd_push)

    args = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    return args.func(args) or 0


if __name__ == "__main__":
    raise SystemExit(main())
