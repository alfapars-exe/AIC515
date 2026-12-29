"""domain.imaging — tür/kanal dönüşümleri ve paylaşılan çekirdekler (yalnız numpy + OpenCV)."""
from __future__ import annotations

import cv2
import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

K3 = np.ones((3, 3), np.uint8)
KX = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))  # Faz 3 sondaları (scipy.ndimage varsayılan yapı elemanı)


def to_u8(x: np.ndarray) -> np.ndarray:
    """float dizi → uint8 (min-max ile [0,255] ölçekleme; zaten uint8 ise dokunma)."""
    if x.dtype == np.uint8:
        return x
    x = x.astype(np.float32)
    lo, hi = float(np.nanmin(x)), float(np.nanmax(x))
    if hi - lo < 1e-8:
        return np.zeros(x.shape, np.uint8)
    return np.clip((x - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)


def to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    if img.shape[2] == 4:
        img = img[:, :, :3]
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


def to_rgb(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return np.stack([img] * 3, axis=2)
    if img.shape[2] == 4:
        return img[:, :, :3]
    return img


def clip_u8(x):
    return np.clip(np.round(x), 0, 255).astype(np.uint8)


def odd(k):
    k = int(round(k))
    return k if k % 2 == 1 else k + 1


def q_u8(prob):
    return np.clip(np.round(prob * 255.0), 0, 255).astype(np.uint8)
