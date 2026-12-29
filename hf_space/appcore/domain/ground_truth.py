"""domain.ground_truth — piksel-değişim GT türetimi (phase2/gt/make_gt.py: pixel_eps8_morph) ve maske kutusu."""
from __future__ import annotations

import cv2
import numpy as np

from .imaging import K3


def derive_pixel_gt(forged_rgb: np.ndarray, auth_rgb: np.ndarray, eps: int = 8):
    if forged_rgb.shape != auth_rgb.shape:
        return None
    D = np.abs(forged_rgb.astype(np.int16) - auth_rgb.astype(np.int16)).max(axis=2).astype(np.uint8)
    e = (D > eps).astype(np.uint8)
    o = cv2.morphologyEx(e, cv2.MORPH_OPEN, K3)
    n, lab, st, _ = cv2.connectedComponentsWithStats(o, connectivity=8)
    keep = st[:, cv2.CC_STAT_AREA] >= 8
    keep[0] = False
    o = keep[lab].astype(np.uint8)
    return cv2.morphologyEx(o, cv2.MORPH_CLOSE, K3).astype(bool), D


def bbox_of(mask):
    if mask is None:
        return None
    ys, xs = np.where(mask > 127)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
