"""domain.preprocessing.edge — kenar tespiti."""
from __future__ import annotations

import cv2
import numpy as np

from ..imaging import odd, to_gray, to_u8
from .registry import op

CATEGORY = "7 · Kenar tespiti"


@op(CATEGORY, "Sobel", [("k", "çekirdek", 1, 7, 2, 3)], modes=["büyüklük", "x", "y"])
def _sobel(img, p1, p2, p3, mode):
    g = to_gray(img).astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=odd(p1)); gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=odd(p1))
    out = {"x": np.abs(gx), "y": np.abs(gy)}.get(mode, np.hypot(gx, gy))
    return to_u8(out), f"Sobel k={odd(p1)} ({mode})"


@op(CATEGORY, "Prewitt", modes=["büyüklük", "x", "y"])
def _prewitt(img, p1, p2, p3, mode):
    g = to_gray(img).astype(np.float32)
    kx = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], np.float32); ky = kx.T
    gx = cv2.filter2D(g, cv2.CV_32F, kx); gy = cv2.filter2D(g, cv2.CV_32F, ky)
    out = {"x": np.abs(gx), "y": np.abs(gy)}.get(mode, np.hypot(gx, gy))
    return to_u8(out), f"Prewitt ({mode})"


@op(CATEGORY, "Scharr")
def _scharr(img, p1, p2, p3, mode):
    g = to_gray(img).astype(np.float32)
    return to_u8(np.hypot(cv2.Scharr(g, cv2.CV_32F, 1, 0), cv2.Scharr(g, cv2.CV_32F, 0, 1))), "Scharr büyüklük"


@op(CATEGORY, "Laplacian", [("k", "çekirdek", 1, 7, 2, 3)])
def _lap(img, p1, p2, p3, mode):
    g = to_gray(img).astype(np.float32)
    return to_u8(np.abs(cv2.Laplacian(g, cv2.CV_32F, ksize=odd(p1)))), f"|∇²f| k={odd(p1)}"


@op(CATEGORY, "LoG (Laplacian of Gaussian)", [("sigma", "σ", 0.5, 8, 0.5, 2.0)])
def _log_edge(img, p1, p2, p3, mode):
    g = cv2.GaussianBlur(to_gray(img).astype(np.float32), (0, 0), float(p1))
    return to_u8(np.abs(cv2.Laplacian(g, cv2.CV_32F, ksize=1))), f"LoG σ={p1}"


@op(CATEGORY, "Canny", [("t1", "alt eşik", 0, 255, 1, 50), ("t2", "üst eşik", 0, 255, 1, 150)])
def _canny(img, p1, p2, p3, mode):
    return cv2.Canny(to_gray(img), int(p1), int(p2)), f"Canny ({int(p1)},{int(p2)})"
