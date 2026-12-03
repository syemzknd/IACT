# -*- coding: utf-8 -*-
"""textdet.py —— 文字区域检测层（PP-OCR DB / RapidOCR，onnxruntime，本地 CPU）。

不再用固定阈值把整页硬切；先让检测模型找出“哪里有文字行/文字块”，
插图线条、表格框、钤印通常不会被当成文字区域。随后每个区域内再做逐字切分。
"""
from __future__ import annotations

import numpy as np

_DET = None


def get_detector(limit_side_len: int = 1600, box_thresh: float = 0.32,
                 thresh: float = 0.20, unclip_ratio: float = 1.5):
    """懒加载并缓存 RapidOCR 检测器（只开 det，不开 rec/cls）。"""
    global _DET
    if _DET is None:
        from rapidocr_onnxruntime import RapidOCR
        _DET = RapidOCR(use_rec=False, use_cls=False,
                        det_limit_side_len=limit_side_len,
                        det_limit_type="min",
                        det_box_thresh=box_thresh,
                        det_thresh=thresh,
                        det_unclip_ratio=unclip_ratio,
                        print_verbose=False)
    return _DET


def detect_regions(img_rgb: np.ndarray, limit_side_len: int = 1600,
                   box_thresh: float = 0.32, thresh: float = 0.20):
    """返回文字区域：[{bbox:(x0,y0,x1,y1), polygon:[[x,y]...]}]（原图像素坐标）。"""
    det = get_detector(limit_side_len, box_thresh, thresh)
    bgr = np.ascontiguousarray(img_rgb[:, :, ::-1])   # RGB -> BGR
    res, _ = det(bgr)
    out = []
    for item in res or []:
        # 关掉 rec 时，结果项本身就是 4 点多边形
        pts = np.asarray(item, dtype=np.float32)
        if pts.ndim != 2 or pts.shape[1] != 2:
            if isinstance(item, (list, tuple)) and item:
                pts = np.asarray(item[0], dtype=np.float32)
        if pts.ndim != 2 or pts.shape[0] < 3 or pts.shape[1] != 2:
            continue
        xs, ys = pts[:, 0], pts[:, 1]
        out.append({
            "bbox": (float(xs.min()), float(ys.min()),
                     float(xs.max()), float(ys.max())),
            "polygon": pts.tolist(),
        })
    return out
