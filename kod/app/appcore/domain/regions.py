"""domain.regions — olasılık haritasından şüpheli bölgeler ve numaralı çizimi."""
from __future__ import annotations

import cv2
import numpy as np

from .metrics import postprocess
from .rendering import overlay

MAX_REGIONS = 10
BOX_COLOR = (67, 56, 202)


def find_regions(prob, threshold):
    """(ikili maske, bölge listesi). Bölgeler bağlı bileşenlerdir; skor = bileşendeki en yüksek olasılık.
    Bölge sözlüğünün anahtarları JSON çıktısının parçasıdır."""
    binm, _ = postprocess(prob, threshold, 0, False)
    n, lab, st, _ = cv2.connectedComponentsWithStats(binm.astype(np.uint8), connectivity=8)
    total = float(prob.shape[0] * prob.shape[1])
    min_area = max(16, int(2e-5 * total))  # tek tük pikselleri ele
    out = []
    for i in range(1, n):
        x, y, w, h, a = (int(v) for v in st[i])
        if a < min_area:
            continue
        out.append(dict(x0=x, y0=y, x1=x + w, y1=y + h, skor=round(float(prob[y:y + h, x:x + w][lab[y:y + h, x:x + w] == i].max()), 3),
                        alan_yuzde=round(100.0 * a / total, 3)))
    out.sort(key=lambda r: -r["skor"])
    out = out[:MAX_REGIONS]
    for k, r in enumerate(out, 1):
        r["no"] = k
    return binm, out


def region_boxes(regions):
    return [(r["x0"], r["y0"], r["x1"], r["y1"]) for r in regions]


def draw_regions(img, binm, regions):
    out = overlay(img, binm)
    t = max(2, round(max(img.shape[:2]) / 500))
    fs = max(0.6, max(img.shape[:2]) / 1400)
    for r in regions:
        cv2.rectangle(out, (r["x0"], r["y0"]), (r["x1"] - 1, r["y1"] - 1), BOX_COLOR, t)
        label = str(r["no"])
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, t)
        x, y = r["x0"], max(r["y0"], th + 8)
        cv2.rectangle(out, (x, y - th - 8), (x + tw + 8, y), BOX_COLOR, -1)
        cv2.putText(out, label, (x + 4, y - 4), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), t, cv2.LINE_AA)
    return out
