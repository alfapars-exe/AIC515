"""modeling.windows — kayan pencere, normalizasyon ve girdi hazırlığı (çıkarım ve XAI aynı işlevleri kullanır)."""
from __future__ import annotations

import cv2
import numpy as np

from ..domain.imaging import IMAGENET_MEAN, IMAGENET_STD


def norm_chw(rgb_u8: np.ndarray) -> np.ndarray:
    x = rgb_u8.astype(np.float32) / 255.0
    return ((x - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)


def window_grid(H, W, win, stride):
    ys = list(range(0, max(H - win, 0) + 1, stride)); xs = list(range(0, max(W - win, 0) + 1, stride))
    if ys[-1] + win < H: ys.append(H - win)
    if xs[-1] + win < W: xs.append(W - win)
    return [(y, x) for y in ys for x in xs]


def pad_to(img, side):
    """Kısa kenar < side ise sağ/alttan replicate dolgu."""
    h, w = img.shape[:2]
    ph, pw = max(0, side - h), max(0, side - w)
    return cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_REPLICATE) if ph or pw else img


def prepare_fullimage(rgb_u8, win=512, max_side=4096):
    """U-Net girdi hazırlığı: uzun kenar > max_side ise INTER_AREA ile küçült, sonra dolgu.
    Dönüş: (görüntü, (h, w) dolgusuz boyut, ölçek)."""
    H0, W0 = rgb_u8.shape[:2]
    s, img = 1.0, rgb_u8
    if max(H0, W0) > max_side:
        s = max_side / max(H0, W0)
        img = cv2.resize(img, (max(1, int(round(W0 * s))), max(1, int(round(H0 * s)))), interpolation=cv2.INTER_AREA)
    return pad_to(img, win), img.shape[:2], s
