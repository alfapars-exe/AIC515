"""domain.preprocessing.intensity — yoğunluk dönüşümleri (Hafta 2)."""
from __future__ import annotations

import numpy as np

from ..imaging import clip_u8, to_gray
from .registry import op

CATEGORY = "2 · Yoğunluk dönüşümü"


@op(CATEGORY, "Negatif")
def _neg(img, p1, p2, p3, mode):
    return 255 - img, "s = 255 − r"


@op(CATEGORY, "Log dönüşümü", [("c", "c (ölçek)", 0.1, 3.0, 0.05, 1.0)])
def _log(img, p1, p2, p3, mode):
    x = img.astype(np.float32)
    out = p1 * 255.0 / np.log1p(255.0) * np.log1p(x)
    return clip_u8(out), f"s = c·log(1+r), c={p1:.2f}"


@op(CATEGORY, "Gamma (güç yasası)", [("gamma", "γ", 0.1, 5.0, 0.05, 1.0)])
def _gamma(img, p1, p2, p3, mode):
    x = img.astype(np.float32) / 255.0
    return clip_u8(255.0 * np.power(x, p1)), f"s = r^γ, γ={p1:.2f}"


@op(CATEGORY, "Kontrast germe (yüzdelik)", [("lo", "alt yüzdelik", 0, 20, 0.5, 1), ("hi", "üst yüzdelik", 80, 100, 0.5, 99)])
def _stretch(img, p1, p2, p3, mode):
    x = img.astype(np.float32)
    lo, hi = np.percentile(x, p1), np.percentile(x, p2)
    out = (x - lo) / max(hi - lo, 1e-6) * 255.0
    return clip_u8(out), f"[{lo:.0f},{hi:.0f}] → [0,255]"


@op(CATEGORY, "Yoğunluk dilimleme", [("a", "alt", 0, 255, 1, 100), ("b", "üst", 0, 255, 1, 180)],
    modes=["dilim beyaz, diğerleri siyah", "dilim beyaz, diğerleri korunur"])
def _slice(img, p1, p2, p3, mode):
    g = to_gray(img)
    sel = (g >= p1) & (g <= p2)
    if mode.startswith("dilim beyaz, diğerleri siyah"):
        return (sel * 255).astype(np.uint8), f"dilim [{int(p1)},{int(p2)}]"
    out = g.copy(); out[sel] = 255
    return out, f"dilim [{int(p1)},{int(p2)}] beyazlatıldı"


@op(CATEGORY, "Bit düzlemi", [("bit", "bit (0=LSB)", 0, 7, 1, 7)])
def _bitplane(img, p1, p2, p3, mode):
    g = to_gray(img)
    return (((g >> int(p1)) & 1) * 255).astype(np.uint8), f"bit düzlemi {int(p1)}"
