# -*- coding: utf-8 -*-
"""corpus_index.py —— 古籍语料 SQLite FTS5 trigram 索引。

- 归一化：只保留 CJK 字，按固定长度分块（带重叠）
- 检索：FTS5 trigram 子串匹配，返回 chunk 文本/文件/来源
- 建索引：按 corpus_sources 登记源，可限制 MB 做小规模验证
"""
from __future__ import annotations

import json
import re
import sqlite3
import time
from pathlib import Path

CJK = re.compile(r"[㐀-鿿豈-﫿]")
DB = Path("msq_auto/data/corpus/index.db")


def connect(db: str | Path = DB) -> sqlite3.Connection:
    p = Path(db)
    p.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(p))
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA synchronous=OFF")
    con.execute("PRAGMA temp_store=MEMORY")
    return con


def init(con: sqlite3.Connection) -> None:
    con.executescript("""
    CREATE TABLE IF NOT EXISTS docs(
      path TEXT PRIMARY KEY, source TEXT, license TEXT, chars INTEGER
    );
    CREATE VIRTUAL TABLE IF NOT EXISTS corpus_fts USING fts5(
      text, path UNINDEXED, source UNINDEXED, tokenize='trigram'
    );
    """)


def normalize(s: str) -> str:
    return "".join(CJK.findall(s))


def _iter_files(root: Path):
    for f in root.rglob("*"):
        if f.suffix.lower() in (".txt", ".md", ".org"):
            yield f


def build(sources: list[dict], db: str | Path = DB, chunk: int = 1800,
          overlap: int = 120, limit_mb: int = 0, log=print) -> dict:
    con = connect(db); init(con)
    started = time.time(); total_chars = 0; total_docs = 0; total_chunks = 0
    stop = False
    for src in sources:
        root = Path(src.get("path") or "")
        if not root.exists():
            log(f"跳过不存在：{root}")
            continue
        name = src.get("name") or root.name
        lic = src.get("license") or ""
        for f in _iter_files(root):
            rel = str(f)
            if con.execute("SELECT 1 FROM docs WHERE path=?", (rel,)).fetchone():
                continue
            try:
                text = f.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            norm = normalize(text)
            if len(norm) < 50:
                continue
            con.execute("INSERT OR REPLACE INTO docs(path,source,license,chars) VALUES(?,?,?,?)",
                        (rel, name, lic, len(norm)))
            rows = []
            step = max(200, chunk - overlap)
            for i in range(0, len(norm), step):
                piece = norm[i:i + chunk]
                if len(piece) < 50:
                    break
                rows.append((piece, rel, name))
            con.executemany("INSERT INTO corpus_fts(text,path,source) VALUES(?,?,?)", rows)
            con.commit()
            total_docs += 1; total_chars += len(norm); total_chunks += len(rows)
            if total_docs % 200 == 0:
                mb = total_chars / 1e6
                log(f"索引进度：{name} 文件 {total_docs}，{mb:.0f}M 字，{time.time()-started:.0f}s")
            if limit_mb and total_chars >= limit_mb * 1_000_000:
                stop = True
                break
        if stop:
            break
    con.commit()
    return {"docs": total_docs, "chars": total_chars, "chunks": total_chunks,
            "seconds": round(time.time() - started, 1), "db": str(db)}


def search(queries: list[str], sources: list[str] | None = None,
           limit: int = 5, db: str | Path = DB) -> list[dict]:
    p = Path(db)
    if not p.exists():
        return []
    con = connect(db); init(con)
    out = []; seen = set()
    for q in queries:
        nq = normalize(q)
        if len(nq) < 3:
            continue
        try:
            rows = con.execute(
                "SELECT text, path, source FROM corpus_fts WHERE corpus_fts MATCH ? LIMIT ?",
                (f'"{nq}"', limit * 2)).fetchall()
        except Exception:
            continue
        for text, path, source in rows:
            if sources and source not in sources:
                continue
            if path in seen:
                continue
            i = text.find(nq)
            seen.add(path)
            out.append({"file": path, "source": source, "query": q,
                        "snippet": text[max(0, i - 600):i + 2200]})
            if len(out) >= limit:
                return out
    return out


def status(db: str | Path = DB) -> dict:
    p = Path(db)
    if not p.exists():
        return {"exists": False}
    con = connect(db); init(con)
    docs = con.execute("SELECT COUNT(*), COALESCE(SUM(chars),0) FROM docs").fetchone()
    size = p.stat().st_size
    return {"exists": True, "docs": docs[0], "chars": docs[1],
            "db_mb": round(size / 1e6, 1), "path": str(p)}
