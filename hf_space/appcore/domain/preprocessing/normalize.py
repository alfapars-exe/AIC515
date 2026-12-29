"""domain.preprocessing.normalize — normalizasyon."""
from __future__ import annotations

import cv2
import numpy as np

from ..imaging import clip_u8, to_rgb, to_u8, IMAGENET_MEAN, IMAGENET_STD
from .registry import op

CATEGORY = "10 · Normalizasyon"


@op(CATEGORY, "Min-max [0,255]")
def _minmax(img, p1, p2, p3, mode):
    return to_u8(img.astype(np.float32)), "min-max ölçekleme"


@op(CATEGORY, "Z-score (görüntüleme için yeniden ölçeklendi)")
def _z(img, p1, p2, p3, mode):
    x = img.astype(np.float32); z = (x - x.mean()) / (x.std() + 1e-6)
    return clip_u8(z * 64 + 128), f"μ={x.mean():.1f}, σ={x.std():.1f} → z·64+128"


@op(CATEGORY, "ImageNet normalizasyonu (model girdisi önizleme)")
def _imnet(img, p1, p2, p3, mode):
    x = to_rgb(img).astype(np.float32) / 255.0
    z = (x - IMAGENET_MEAN) / IMAGENET_STD
    return clip_u8(z * 64 + 128), "(x/255 − μ)/σ ImageNet; görüntüleme için ×64+128"


@op(CATEGORY, "Boyut normalizasyonu (uzun kenar)", [("L", "uzun kenar (px)", 128, 4096, 32, 1024)])
def _sizenorm(img, p1, p2, p3, mode):
    h, w = img.shape[:2]; s = p1 / max(h, w)
    out = cv2.resize(img, (max(1, int(round(w * s))), max(1, int(round(h * s)))), interpolation=cv2.INTER_AREA)
    return out, f"uzun kenar {int(p1)} px (proje: >4096 ise küçültülür, aksi hâlde natif)"
