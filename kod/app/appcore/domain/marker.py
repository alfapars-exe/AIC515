"""domain.marker — üretim hattının yeşil işaretçi kalıntısı: dedektör, onarım/aktarım ve kutu çevresi sayımı.

Dedektör phase2/experiments/probe_green_marker.py ile aynıdır.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from .imaging import K3

RESIDUE_MIN_PX = 20          # kutu çevresinde bu sayıdan itibaren "kalıntı var"
MAGENTA = (255, 0, 255)


def green_marker_mask(rgb_u8: np.ndarray) -> np.ndarray:
    r, g, b = [rgb_u8[..., i].astype(np.int16) for i in range(3)]
    return (g - np.maximum(r, b) > 50) & (g > 110)


def transfer_mask(forged, auth) -> np.ndarray:
    """Yalnız sahte görüntüde bulunan işaretçi pikselleri, 3×3 genişletilmiş."""
    gm = green_marker_mask(forged) & ~green_marker_mask(auth)
    return cv2.dilate(gm.astype(np.uint8), K3, iterations=1) > 0


def copy_where(target, source, sel) -> np.ndarray:
    out = target.copy()
    out[sel] = source[sel]
    return out


def repair_marker(img, reference):
    """(işaretçisi authentic'ten geri kopyalanmış görüntü, kopyalanan piksel sayısı)."""
    gm = transfer_mask(img, reference)
    return copy_where(img, reference, gm), int(gm.sum())


def highlight(rgb, marker) -> np.ndarray:
    out = rgb.copy()
    out[cv2.dilate(marker.astype(np.uint8), K3) > 0] = list(MAGENTA)
    return out


def mask_edge_ring(mask) -> np.ndarray:
    """GT maskesinin kenar halkası (±6 px)."""
    m = (mask > 127).astype(np.uint8)
    k = np.ones((13, 13), np.uint8)
    return (cv2.dilate(m, k) > 0) & ~(cv2.erode(m, k) > 0)


def count_on_box_edges(marker, boxes, r=8) -> int:
    """Kutuların ±r px kenar halkasındaki işaretçi pikseli toplamı (GT maskesi olmayan belge analizinde kullanılır)."""
    H, W = marker.shape[:2]
    n = 0
    for x0, y0, x1, y1 in boxes:
        top, left = max(0, y0 - r), max(0, x0 - r)
        ring = np.ones((min(H, y1 + r) - top, min(W, x1 + r) - left), bool)
        ring[y0 + r - top:max(y0 + r, y1 - r) - top, x0 + r - left:max(x0 + r, x1 - r) - left] = False
        n += int((marker[top:top + ring.shape[0], left:left + ring.shape[1]] & ring).sum())
    return n


@dataclass(frozen=True)
class MarkerScan:
    mask: np.ndarray
    total: int
    ring: Optional[int]      # kutu kenarında; GT yoksa None
    inside: Optional[int]

    @property
    def residue(self) -> bool:
        return (self.ring or 0) >= RESIDUE_MIN_PX


def scan_marker(rgb, gt_mask=None, authentic=None) -> MarkerScan:
    """İşaretçi taraması; authentic verilirse belgenin kendi yeşil pikselleri düşülür."""
    gm = green_marker_mask(rgb)
    if authentic is not None and authentic.shape == rgb.shape:
        gm &= ~green_marker_mask(authentic)
    if gt_mask is None or gt_mask.shape != rgb.shape[:2]:
        return MarkerScan(gm, int(gm.sum()), None, None)
    return MarkerScan(gm, int(gm.sum()), int((gm & mask_edge_ring(gt_mask)).sum()), int((gm & (gt_mask > 127)).sum()))
