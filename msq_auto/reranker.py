# -*- coding: utf-8 -*-
"""reranker.py —— 改字对统计重排器（冷启动）。

数据：msq_auto/data/corrections.jsonl（old/new/label）。
label=1 已确认改字；label=0 已否决（原书异体/误判）。
当前用“字对接受/否决票”做重排；样本足够后再接特征模型。
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

DATA = Path(__file__).parent / "data" / "corrections.jsonl"
MODEL = Path(__file__).parent / "data" / "reranker_model.joblib"


def _vector(f: dict):
    return [
        float(f.get("ov") or 0),
        float(f.get("nv") or 0),
        float(f.get("score") or 0) / 100.0,
        float(f.get("rank") or 10),
        float(f.get("delta") or 0),
        float(len(f.get("old") or "")),
        float(len(f.get("new") or "")),
        float((f.get("nv") or 0) - (f.get("ov") or 0)),
        float(len(f.get("ctx") or "")),
    ]


def train(samples_path: str | Path, model_path: str | Path = MODEL) -> dict:
    """用带特征样本训练随机森林重排器；返回交叉验证结果。"""
    import joblib
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import StratifiedKFold, cross_val_score

    raw = Path(samples_path).read_text(encoding="utf-8")
    try:
        data = json.loads(raw)
        rows = data if isinstance(data, list) else [data]
    except Exception:
        rows = [json.loads(x) for x in raw.splitlines() if x.strip()]
    X = np.array([_vector(r) for r in rows], dtype=float)
    y = np.array([int(r["y"]) for r in rows])
    clf = RandomForestClassifier(n_estimators=300, max_depth=4,
                                 class_weight="balanced", random_state=0)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    scores = cross_val_score(clf, X, y, cv=cv, scoring="accuracy")
    clf.fit(X, y)
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, model_path)
    return {"samples": len(rows), "pos": int(y.sum()), "neg": int(len(y) - y.sum()),
            "cv_mean": round(float(scores.mean()), 3),
            "cv_std": round(float(scores.std()), 3)}


def _load():
    acc = defaultdict(int); rej = defaultdict(int)
    if DATA.exists():
        for line in DATA.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                d = json.loads(line)
            except Exception:
                continue
            key = (d.get("old"), d.get("new"))
            if d.get("label") == 1:
                acc[key] += 1
            else:
                rej[key] += 1
    return acc, rej


_CACHE = {"model": None}


def _model():
    if _CACHE["model"] is not None:
        return _CACHE["model"]
    if not MODEL.exists():
        return None
    try:
        import joblib
        _CACHE["model"] = joblib.load(MODEL)
    except Exception:
        _CACHE["model"] = None
    return _CACHE["model"]


def decide(old: str, new: str, features: dict | None = None) -> int:
    """1=历史支持改；-1=历史否决；0=未知/弃权。"""
    acc, rej = _load()
    key = (old, new)
    a, r = acc.get(key, 0), rej.get(key, 0)
    if a > r:
        return 1
    if r > a:
        return -1
    model = _model()
    if model is not None and features:
        f = dict(features)
        f.setdefault("old", old); f.setdefault("new", new)
        p = float(model.predict_proba([_vector(f)])[0][1])
        if p >= 0.65:
            return 1
        if p <= 0.35:
            return -1
    return 0


def stats() -> dict:
    acc, rej = _load()
    return {"accepted_pairs": len(acc), "rejected_pairs": len(rej),
            "accepted_total": sum(acc.values()), "rejected_total": sum(rej.values()),
            "model": MODEL.exists()}


def record(old: str, new: str, label: int, source: str = "auto") -> None:
    DATA.parent.mkdir(parents=True, exist_ok=True)
    with DATA.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"old": old, "new": new, "label": label,
                            "source": source}, ensure_ascii=False) + "\n")
