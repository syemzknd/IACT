"""Image loading and enhancement for classical Chinese page scans."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def load_image(path: str | Path) -> np.ndarray:
    """Read an image from a path that may contain non-ASCII characters (Windows)."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"无法读取图片: {path}")
    return img


def save_image(path: str | Path, img: np.ndarray) -> None:
    ok, buf = cv2.imencode(Path(path).suffix or ".png", img)
    if not ok:
        raise ValueError(f"无法编码图片: {path}")
    buf.tofile(str(path))


def hd_resize(img: np.ndarray, long_side: int = 2000,
              sharpen: bool = True) -> np.ndarray:
    """Lanczos resize + mild unsharp, matching BiMai's column preprocessing."""
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest <= 0:
        return img
    if longest < 1100:
        factor = min(2.0, 1600 / longest)
    elif longest > 3100:
        factor = 3100 / longest
    else:
        factor = long_side / longest
    if abs(factor - 1.0) > 0.03:
        interp = cv2.INTER_LANCZOS4 if factor > 1 else cv2.INTER_AREA
        img = cv2.resize(img, None, fx=factor, fy=factor,
                         interpolation=interp)
    if sharpen:
        blur = cv2.GaussianBlur(img, (0, 0), 1.0)
        img = cv2.addWeighted(img, 1.45, blur, -0.45, 0)
    return img


_SR_CACHE: dict = {}


def superres(img: np.ndarray, model_path: str | Path,
             algo: str = "espcn", scale: int = 4) -> np.ndarray:
    """Upscale with OpenCV dnn_superres (requires opencv-contrib).

    ESPCN/FSRCNN x4 cost ~1–3s per page on CPU; EDSR is slower but sharper.
    """
    if not hasattr(cv2, "dnn_superres"):
        raise RuntimeError("当前 OpenCV 不含 dnn_superres，请安装 opencv-contrib-python")
    key = (str(model_path), algo, int(scale))
    sr = _SR_CACHE.get(key)
    if sr is None:
        sr = cv2.dnn_superres.DnnSuperResImpl_create()
        sr.readModel(str(model_path))
        sr.setModel(algo, int(scale))
        _SR_CACHE[key] = sr
    return sr.upsample(img)


def _deskew(gray: np.ndarray) -> np.ndarray:
    """Correct small rotations using the dominant near-vertical Hough line."""
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLines(edges, 1, np.pi / 360, 150)
    if lines is None:
        return gray
    angles = []
    for line in lines[:200]:
        rho, theta = line[0]
        deg = np.rad2deg(theta) - 90.0
        if abs(deg) < 6.0:
            angles.append(deg)
    if not angles:
        return gray
    angle = float(np.median(angles))
    if abs(angle) < 0.25:
        return gray
    h, w = gray.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(gray, m, (w, h), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REPLICATE)


def enhance(img: np.ndarray, *, upscale: float = 2.0, clahe: bool = True,
            denoise: bool = True, deskew: bool = True) -> np.ndarray:
    """Return an enhanced RGB page suitable for a vision model.

    We keep grayscale tone (no hard binarization): VLMs read brush strokes
    better from the original ink-on-paper appearance than from inverted
    binary masks.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    if deskew:
        gray = _deskew(gray)
    if denoise:
        gray = cv2.fastNlMeansDenoising(gray, None, h=7,
                                        templateWindowSize=7, searchWindowSize=21)
    if clahe:
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)

    if upscale and upscale > 1.0:
        gray = cv2.resize(gray, None, fx=upscale, fy=upscale,
                          interpolation=cv2.INTER_CUBIC)

    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
