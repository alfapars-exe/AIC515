"""domain.preprocessing.color — renk işleme (Hafta 1)."""
from __future__ import annotations

import cv2
import numpy as np

from ..imaging import clip_u8, to_gray, to_rgb
from ..marker import green_marker_mask
from .registry import op

CATEGORY = "1 · Renk işleme"


@op(CATEGORY, "Gri tonlama (luminance)", doc="Y = 0.299R + 0.587G + 0.114B")
def _gray(img, p1, p2, p3, mode):
    return to_gray(img), "RGB → gri (luminance)"


@op(CATEGORY, "Kanal seç", modes=["R", "G", "B", "H (HSV)", "S (HSV)", "V (HSV)", "L (Lab)", "a (Lab)", "b (Lab)"])
def _channel(img, p1, p2, p3, mode):
    rgb = to_rgb(img)
    if mode in ("R", "G", "B"):
        return rgb[..., "RGB".index(mode)], f"{mode} kanalı"
    if "HSV" in mode:
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        return hsv[..., "HSV".index(mode[0])], f"HSV {mode[0]} kanalı"
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    return lab[..., "Lab".index(mode[0])], f"Lab {mode[0]} kanalı"


@op(CATEGORY, "Renk kuantalama (K-Means renk)", [("k", "K (renk sayısı)", 2, 16, 1, 4)])
def _quant(img, p1, p2, p3, mode):
    rgb = to_rgb(img)
    Z = rgb.reshape(-1, 3).astype(np.float32)
    k = int(p1)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, lab, cen = cv2.kmeans(Z, k, None, crit, 2, cv2.KMEANS_PP_CENTERS)
    out = cen[lab.ravel()].reshape(rgb.shape)
    return clip_u8(out), f"{k} renge kuantalandı"


@op(CATEGORY, "Yeşil işaretçi maskesi (proje artefaktı)", doc="G − max(R,B) > 50 ve G > 110 (phase2 probu)")
def _green(img, p1, p2, p3, mode):
    m = green_marker_mask(to_rgb(img))
    return (m * 255).astype(np.uint8), f"yeşil işaretçi pikseli: {int(m.sum())}"
