"""domain.preprocessing.robustness — dayanıklılık bozulmaları (projede test-zamanı probları)."""
from __future__ import annotations

import cv2

from ..imaging import to_rgb
from ..marker import repair_marker
from ...errors import MissingPairError
from .registry import op

CATEGORY = "13 · Dayanıklılık (bozulma)"


@op(CATEGORY, "JPEG yeniden kodlama", [("q", "kalite", 10, 100, 1, 75)])
def _jpeg(img, p1, p2, p3, mode):
    rgb = to_rgb(img)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, int(p1)])
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB), f"JPEG Q{int(p1)} ({len(buf) / 1024:.0f} KB)"


@op(CATEGORY, "Yeniden ölçekleme (küçült→büyüt)", [("f", "çarpan", 0.25, 0.95, 0.05, 0.75)])
def _rescale(img, p1, p2, p3, mode):
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(1, int(round(w * p1))), max(1, int(round(h * p1)))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR), f"{p1:.2f}× → 1× (yeniden örnekleme izi)"


@op(CATEGORY, "Gauss bulanıklık σ", [("sigma", "σ", 0.2, 5.0, 0.1, 1.0)])
def _blur(img, p1, p2, p3, mode):
    return cv2.GaussianBlur(img, (0, 0), float(p1)), f"Gauss blur σ={p1:.1f}"


@op(CATEGORY, "Yeşil işaretçiyi onar (authentic'ten kopyala)", doc="Authentic eş gerekir; yalnız işaretçi pikselleri kopyalanır (Ek-C probu)",
    needs_reference=True)
def _repair(img, p1, p2, p3, mode, reference):
    if reference is None or reference.shape[:2] != img.shape[:2]:
        raise MissingPairError("Bu adım aynı boyutta bir authentic eş gerektirir.")
    repaired, n = repair_marker(to_rgb(img), reference)
    return repaired, f"işaretçi onarıldı: {n} px authentic'ten kopyalandı"
