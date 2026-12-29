"""domain.preprocessing.geometry — geometrik dönüşümler (Hafta 2)."""
from __future__ import annotations

import cv2
import numpy as np

from .registry import op

CATEGORY = "9 · Geometrik"


_INTERP = {"nearest": cv2.INTER_NEAREST, "bilinear": cv2.INTER_LINEAR, "bicubic": cv2.INTER_CUBIC, "area": cv2.INTER_AREA, "lanczos": cv2.INTER_LANCZOS4}


@op(CATEGORY, "Döndürme", [("ang", "açı (°)", -180, 180, 1, 15), ("s", "ölçek", 0.1, 3.0, 0.05, 1.0)], modes=list(_INTERP))
def _rot(img, p1, p2, p3, mode):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), float(p1), float(p2))
    return cv2.warpAffine(img, M, (w, h), flags=_INTERP[mode], borderMode=cv2.BORDER_REPLICATE), f"döndürme {p1}°, ölçek {p2}"


@op(CATEGORY, "Yeniden boyutlandırma", [("f", "ölçek çarpanı", 0.1, 4.0, 0.05, 0.75)], modes=list(_INTERP),
    doc="Not: dayanıklılık probu 0.75× küçült → 1× büyüt (bkz. 'Dayanıklılık' kategorisi)")
def _resize(img, p1, p2, p3, mode):
    h, w = img.shape[:2]
    out = cv2.resize(img, (max(1, int(round(w * p1))), max(1, int(round(h * p1)))), interpolation=_INTERP[mode])
    return out, f"{w}×{h} → {out.shape[1]}×{out.shape[0]} ({mode})"


@op(CATEGORY, "Öteleme", [("dx", "dx (px)", -500, 500, 1, 30), ("dy", "dy (px)", -500, 500, 1, 20)])
def _trans(img, p1, p2, p3, mode):
    h, w = img.shape[:2]
    M = np.float32([[1, 0, p1], [0, 1, p2]])
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_CONSTANT), f"öteleme ({int(p1)},{int(p2)})"


@op(CATEGORY, "Aynalama", modes=["yatay", "dikey", "her iki"])
def _flip(img, p1, p2, p3, mode):
    code = {"yatay": 1, "dikey": 0, "her iki": -1}[mode]
    return cv2.flip(img, code), f"aynalama ({mode}) — metin yönü bozulur; eğitimde KULLANILMADI"


@op(CATEGORY, "Afin (kaydırma/shear)", [("shx", "shear x", -1.0, 1.0, 0.05, 0.2), ("shy", "shear y", -1.0, 1.0, 0.05, 0.0)])
def _shear(img, p1, p2, p3, mode):
    h, w = img.shape[:2]
    M = np.float32([[1, p1, 0], [p2, 1, 0]])
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE), f"shear ({p1:.2f},{p2:.2f})"


@op(CATEGORY, "Kırpma (merkez)", [("S", "kenar (px)", 64, 2048, 32, 512)])
def _crop(img, p1, p2, p3, mode):
    h, w = img.shape[:2]; S = int(min(p1, h, w))
    y0, x0 = (h - S) // 2, (w - S) // 2
    return img[y0:y0 + S, x0:x0 + S], f"merkez kırpma {S}×{S} (natif çözünürlük, yeniden örnekleme yok)"
