"""domain.preprocessing.segmentation — klasik segmentasyon (Hafta 7)."""
from __future__ import annotations

import cv2
import numpy as np
from skimage.feature import peak_local_max
from skimage.segmentation import watershed

from ..imaging import K3, to_gray, to_rgb, to_u8
from .registry import op

CATEGORY = "12 · Klasik segmentasyon"


@op(CATEGORY, "K-Means (yoğunluk/renk)", [("k", "K", 2, 10, 1, 3)], modes=["gri", "RGB"])
def _kmeans(img, p1, p2, p3, mode):
    src = to_gray(img)[..., None] if mode == "gri" else to_rgb(img)
    Z = src.reshape(-1, src.shape[-1]).astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, lab, cen = cv2.kmeans(Z, int(p1), None, crit, 2, cv2.KMEANS_PP_CENTERS)
    lab = lab.reshape(src.shape[:2])
    out = to_u8(lab.astype(np.float32))
    return out, f"K-Means K={int(p1)} ({mode}); etiketler gri seviyeye eşlendi"


@op(CATEGORY, "Watershed (uzaklık dönüşümü işaretçili)", [("md", "min işaretçi uzaklığı", 3, 100, 1, 15)])
def _ws(img, p1, p2, p3, mode):
    g = to_gray(img)
    _, b = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    b = cv2.morphologyEx(b, cv2.MORPH_OPEN, K3, iterations=2)
    dist = cv2.distanceTransform(b, cv2.DIST_L2, 5)
    coords = peak_local_max(dist, min_distance=int(p1), labels=b)
    markers = np.zeros(dist.shape, np.int32)
    for i, (y, x) in enumerate(coords, 1):
        markers[y, x] = i
    lab = watershed(-dist, markers, mask=b > 0)
    rng = np.random.default_rng(0)
    pal = np.vstack([[0, 0, 0], rng.integers(40, 255, (max(lab.max(), 1), 3))]).astype(np.uint8)
    return pal[lab], f"watershed: {lab.max()} bölge (Otsu-inv + açma + uzaklık dönüşümü)"


@op(CATEGORY, "Bağlı bileşen etiketleme (renkli)", [("minA", "min alan", 1, 5000, 1, 20)])
def _cc(img, p1, p2, p3, mode):
    g = to_gray(img)
    if len(np.unique(g)) > 2:
        _, g = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    n, lab, st, _ = cv2.connectedComponentsWithStats((g > 127).astype(np.uint8), connectivity=8)
    keep = st[:, cv2.CC_STAT_AREA] >= int(p1); keep[0] = False
    lab = np.where(keep[lab], lab, 0)
    rng = np.random.default_rng(1)
    pal = np.vstack([[0, 0, 0], rng.integers(40, 255, (max(n - 1, 1), 3))]).astype(np.uint8)
    return pal[lab], f"{int(keep.sum())} bileşen (min alan {int(p1)})"
