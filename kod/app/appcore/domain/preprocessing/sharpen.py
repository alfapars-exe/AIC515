"""domain.preprocessing.sharpen — keskinleştirme (Hafta 3)."""
from __future__ import annotations

import cv2
import numpy as np

from ..imaging import clip_u8
from .registry import op

CATEGORY = "6 · Keskinleştirme"


@op(CATEGORY, "Laplacian keskinleştirme", [("c", "c (ağırlık)", 0.1, 3.0, 0.1, 1.0)], doc="g = f − c·∇²f")
def _lapsharp(img, p1, p2, p3, mode):
    x = img.astype(np.float32)
    lap = cv2.Laplacian(x, cv2.CV_32F, ksize=1)
    return clip_u8(x - p1 * lap), f"f − {p1:.1f}·∇²f"


@op(CATEGORY, "Unsharp mask / high-boost", [("sigma", "σ (bulanıklık)", 0.5, 10, 0.5, 2.0), ("k", "k (kuvvet; >1 high-boost)", 0.1, 5.0, 0.1, 1.0)])
def _unsharp(img, p1, p2, p3, mode):
    x = img.astype(np.float32)
    bl = cv2.GaussianBlur(x, (0, 0), float(p1))
    return clip_u8(x + p2 * (x - bl)), f"f + {p2:.1f}·(f − G_σ={p1}*f)"
