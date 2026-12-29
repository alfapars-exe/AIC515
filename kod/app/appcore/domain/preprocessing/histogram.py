"""domain.preprocessing.histogram — histogram işleme."""
from __future__ import annotations

import cv2

from ..imaging import to_rgb
from .registry import op

CATEGORY = "3 · Histogram"


@op(CATEGORY, "Histogram eşitleme (global)")
def _he(img, p1, p2, p3, mode):
    if img.ndim == 2:
        return cv2.equalizeHist(img), "global eşitleme (gri)"
    ycc = cv2.cvtColor(to_rgb(img), cv2.COLOR_RGB2YCrCb)
    ycc[..., 0] = cv2.equalizeHist(ycc[..., 0])
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB), "Y kanalında global eşitleme"


@op(CATEGORY, "CLAHE", [("clip", "clip limit", 0.5, 10, 0.5, 2.0), ("tile", "tile boyutu", 2, 32, 1, 8)])
def _clahe(img, p1, p2, p3, mode):
    cl = cv2.createCLAHE(clipLimit=float(p1), tileGridSize=(int(p2), int(p2)))
    if img.ndim == 2:
        return cl.apply(img), f"CLAHE clip={p1}, tile={int(p2)}"
    ycc = cv2.cvtColor(to_rgb(img), cv2.COLOR_RGB2YCrCb)
    ycc[..., 0] = cl.apply(ycc[..., 0])
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB), f"CLAHE (Y) clip={p1}, tile={int(p2)}"
