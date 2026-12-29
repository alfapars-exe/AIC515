"""domain.metrics — piksel ve görüntü düzeyi ölçütler, son işleme."""
from __future__ import annotations

import math

import cv2
import numpy as np

from .imaging import odd, q_u8


def hist_metrics(prob: np.ndarray, gt: np.ndarray, thr: float):
    """Boru hattıyla aynı: olasılıklar 8-bit'e nicemlenir (PNG tahmin), 256 kutulu histogramla TÜM pikseller üzerinde
    kesin AP; F1/IoU eşik τ'da (u8/255 ≥ τ); Oracle-F1 = görüntü başına en iyi eşik."""
    u = q_u8(prob); g = gt.astype(bool)
    hp = np.bincount(u[g], minlength=256)[:256].astype(np.float64)
    hn = np.bincount(u[~g], minlength=256)[:256].astype(np.float64)
    P = hp.sum()
    tp = np.cumsum(hp[::-1])[::-1]; fp = np.cumsum(hn[::-1])[::-1]  # tp[t] = #pos(u ≥ t)
    TPd, FPd = tp[::-1], fp[::-1]                                   # eşik azalan sırada
    prec = TPd / np.maximum(TPd + FPd, 1); rec = TPd / max(P, 1)
    ap = float(np.sum((rec - np.r_[0, rec[:-1]]) * prec)) if P > 0 else float("nan")
    k = int(min(255, max(0, math.ceil(thr * 255 - 1e-9))))
    TP, FP = tp[k], fp[k]; FN = P - TP
    f1 = 2 * TP / max(2 * TP + FP + FN, 1) if P > 0 else float("nan")
    iou = TP / max(TP + FP + FN, 1) if P > 0 else float("nan")
    f1all = 2 * tp / np.maximum(2 * tp + fp + (P - tp), 1)
    return dict(F1=float(f1), IoU=float(iou), AP=ap, OracleF1=float(f1all.max()) if P > 0 else float("nan"),
                TP=int(TP), FP=int(FP), FN=int(FN), P=int(P))


def image_score(prob):
    u = q_u8(prob).ravel()
    k = max(1, int(0.01 * u.size))
    return float(np.partition(u, -k)[-k:].mean() / 255.0)


def rectangularity(binm: np.ndarray):
    ys, xs = np.where(binm)
    if len(xs) == 0:
        return float("nan"), None
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    return float(binm.sum() / ((x1 - x0) * (y1 - y0))), (int(x0), int(y0), int(x1), int(y1))


def postprocess(prob: np.ndarray, thr: float, morph_k: int, use_otsu: bool):
    if use_otsu:
        T, b = cv2.threshold(q_u8(prob), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        binm = b > 0; thr_used = T / 255.0
    else:
        binm = q_u8(prob) >= int(min(255, max(0, math.ceil(thr * 255 - 1e-9)))); thr_used = thr
    if morph_k and morph_k >= 3:
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (odd(morph_k), odd(morph_k)))
        b = cv2.morphologyEx(binm.astype(np.uint8), cv2.MORPH_OPEN, k)
        binm = cv2.morphologyEx(b, cv2.MORPH_CLOSE, k) > 0
    return binm, thr_used
