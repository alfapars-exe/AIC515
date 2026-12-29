"""domain.preprocessing.threshold — eşikleme (Hafta 6)."""
from __future__ import annotations

import cv2
import numpy as np
from skimage.filters import threshold_sauvola

from ..imaging import odd, to_gray
from .registry import op

CATEGORY = "4 · Eşikleme"


@op(CATEGORY, "Global eşik", [("T", "T", 0, 255, 1, 128)], modes=["binary", "binary_inv"])
def _thr(img, p1, p2, p3, mode):
    g = to_gray(img)
    t = cv2.THRESH_BINARY if mode == "binary" else cv2.THRESH_BINARY_INV
    _, out = cv2.threshold(g, int(p1), 255, t)
    return out, f"T={int(p1)} ({mode})"


@op(CATEGORY, "Otsu", modes=["binary", "binary_inv"])
def _otsu(img, p1, p2, p3, mode):
    g = to_gray(img)
    t = cv2.THRESH_BINARY if mode == "binary" else cv2.THRESH_BINARY_INV
    T, out = cv2.threshold(g, 0, 255, t + cv2.THRESH_OTSU)
    return out, f"Otsu T*={T:.0f}"


@op(CATEGORY, "Adaptif eşik", [("block", "blok boyutu (tek)", 3, 101, 2, 31), ("C", "C", -30, 30, 1, 10)],
    modes=["gaussian", "mean"])
def _adapt(img, p1, p2, p3, mode):
    g = to_gray(img)
    m = cv2.ADAPTIVE_THRESH_GAUSSIAN_C if mode == "gaussian" else cv2.ADAPTIVE_THRESH_MEAN_C
    return cv2.adaptiveThreshold(g, 255, m, cv2.THRESH_BINARY, odd(p1), float(p2)), f"adaptif {mode}, blok={odd(p1)}, C={p2}"


@op(CATEGORY, "Sauvola (belge ikilileştirme)", [("w", "pencere", 5, 75, 2, 25), ("k", "k", 0.05, 0.5, 0.01, 0.2)],
    doc="GT türetiminde kullanılan belge ikilileştirmesi (make_gt.py: w=25, k=0.2)")
def _sauvola(img, p1, p2, p3, mode):
    g = to_gray(img)
    th = threshold_sauvola(g, window_size=odd(p1), k=float(p2))
    return ((g > th) * 255).astype(np.uint8), f"Sauvola w={odd(p1)}, k={p2:.2f} (metin siyah)"
