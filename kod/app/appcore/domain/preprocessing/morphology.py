"""domain.preprocessing.morphology — morfoloji (Hafta 6)."""
from __future__ import annotations

import cv2
import numpy as np

from ..imaging import odd, to_gray
from .registry import op

CATEGORY = "8 · Morfoloji"


_MORPH = {"Erozyon": cv2.MORPH_ERODE, "Genişleme": cv2.MORPH_DILATE, "Açma": cv2.MORPH_OPEN, "Kapama": cv2.MORPH_CLOSE,
          "Gradyan": cv2.MORPH_GRADIENT, "Top-hat": cv2.MORPH_TOPHAT, "Black-hat": cv2.MORPH_BLACKHAT}


_SHAPE = {"kare": cv2.MORPH_RECT, "elips": cv2.MORPH_ELLIPSE, "çarpı": cv2.MORPH_CROSS}


for _name in _MORPH:
    def _mk(nm):
        def _f(img, p1, p2, p3, mode):
            k = cv2.getStructuringElement(_SHAPE[mode], (odd(p1), odd(p1)))
            return cv2.morphologyEx(img, _MORPH[nm], k, iterations=int(p2)), f"{nm} {odd(p1)}×{odd(p1)} {mode}, iter={int(p2)}"
        return _f
    op(CATEGORY, _name, [("k", "yapı elemanı boyutu", 3, 31, 2, 3), ("it", "iterasyon", 1, 10, 1, 1)],
       modes=list(_SHAPE))(_mk(_name))


@op(CATEGORY, "Bağlı bileşen filtresi (min alan)", [("minA", "min alan (px)", 1, 2000, 1, 8)],
    doc="make_gt.py'deki <8 px bileşen filtresi")
def _ccfilter(img, p1, p2, p3, mode):
    g = to_gray(img)
    b = (g > 127).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
    keep = st[:, cv2.CC_STAT_AREA] >= int(p1); keep[0] = False
    return (keep[lab] * 255).astype(np.uint8), f"{int(keep.sum())}/{n - 1} bileşen kaldı (min {int(p1)} px)"
