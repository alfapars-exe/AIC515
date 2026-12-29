"""domain.preprocessing.noise — gürültü ve gürültü giderme (Hafta 3, 5)."""
from __future__ import annotations

import cv2
import numpy as np

from ..imaging import clip_u8, odd, to_rgb
from .registry import op

CATEGORY = "5 · Gürültü / giderme"


@op(CATEGORY, "Gürültü ekle", [("sigma", "Gauss σ / tuz-biber oranı(%)", 0, 50, 1, 10)],
    modes=["gauss", "tuz-biber", "speckle"])
def _noise(img, p1, p2, p3, mode):
    rng = np.random.default_rng(0)
    x = img.astype(np.float32)
    if mode == "gauss":
        out = x + rng.normal(0, p1, x.shape)
    elif mode == "speckle":
        out = x + x * rng.normal(0, p1 / 100.0, x.shape)
    else:
        out = x.copy()
        p = p1 / 100.0
        m = rng.random(x.shape[:2])
        out[m < p / 2] = 0; out[m > 1 - p / 2] = 255
    return clip_u8(out), f"{mode} gürültü, param={p1}"


@op(CATEGORY, "Ortalama (box) filtre", [("k", "çekirdek", 3, 31, 2, 5)])
def _box(img, p1, p2, p3, mode):
    return cv2.blur(img, (odd(p1), odd(p1))), f"box {odd(p1)}×{odd(p1)}"


@op(CATEGORY, "Medyan filtre", [("k", "çekirdek", 3, 31, 2, 5)])
def _median(img, p1, p2, p3, mode):
    return cv2.medianBlur(img, odd(p1)), f"medyan {odd(p1)}×{odd(p1)}"


@op(CATEGORY, "Gauss filtre", [("k", "çekirdek", 3, 31, 2, 5), ("sigma", "σ", 0.1, 10, 0.1, 1.0)])
def _gauss(img, p1, p2, p3, mode):
    return cv2.GaussianBlur(img, (odd(p1), odd(p1)), float(p2)), f"Gauss k={odd(p1)}, σ={p2:.1f}"


@op(CATEGORY, "Bilateral filtre", [("d", "d", 3, 25, 2, 9), ("sc", "σ renk", 5, 200, 5, 75), ("ss", "σ uzay", 5, 200, 5, 75)])
def _bilat(img, p1, p2, p3, mode):
    return cv2.bilateralFilter(img, int(p1), float(p2), float(p3)), f"bilateral d={int(p1)}, σc={p2}, σs={p3}"


@op(CATEGORY, "Non-local means", [("h", "h", 1, 40, 1, 10)])
def _nlm(img, p1, p2, p3, mode):
    if img.ndim == 2:
        return cv2.fastNlMeansDenoising(img, None, float(p1), 7, 21), f"NLM h={p1}"
    return cv2.fastNlMeansDenoisingColored(to_rgb(img), None, float(p1), float(p1), 7, 21), f"NLM renkli h={p1}"
