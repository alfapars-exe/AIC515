"""domain.rendering — olasılık haritası, bindirme, küçültme ve yakın plan çerçevesi (OpenCV)."""
from __future__ import annotations

import cv2
import numpy as np

from .imaging import q_u8, to_rgb


def heatmap_rgb(prob: np.ndarray):
    return cv2.cvtColor(cv2.applyColorMap(q_u8(prob), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)


def overlay(rgb_u8: np.ndarray, binm, gt=None, bbox=None, alpha=0.45, gt_color=(0, 160, 255)):
    out = to_rgb(rgb_u8).copy()
    if gt is not None:
        g = gt.astype(bool)
        out[g] = (out[g] * 0.65 + np.array(gt_color) * 0.35).astype(np.uint8)
        ys, xs = np.where(g)
        if len(xs):
            cv2.rectangle(out, (int(xs.min()), int(ys.min())), (int(xs.max()), int(ys.max())), gt_color, max(1, out.shape[1] // 400))
    if binm is not None:
        b = binm.astype(bool)
        out[b] = (out[b] * (1 - alpha) + np.array([255, 40, 40]) * alpha).astype(np.uint8)
    if bbox is not None:
        cv2.rectangle(out, (bbox[0], bbox[1]), (bbox[2] - 1, bbox[3] - 1), (40, 220, 40), max(1, out.shape[1] // 400))
    return out


def disp(img, maxside=1280):
    """Galeri için küçültme (yalnız görüntüleme)."""
    if img is None:
        return None
    h, w = img.shape[:2]
    s = maxside / max(h, w)
    if s >= 1:
        return img
    return cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)


def zoom_box(bb, shape, pad_frac=0.8, min_side=180):
    H, W = shape[:2]
    if bb is None:
        cx, cy, bw, bh = W // 2, H // 2, min(W, 600), min(H, 400)
    else:
        cx, cy = (bb[0] + bb[2]) // 2, (bb[1] + bb[3]) // 2
        bw, bh = bb[2] - bb[0], bb[3] - bb[1]
    hw = max(min_side, int(bw * (1 + pad_frac))) // 2; hh = max(min_side // 2, int(bh * (1 + 2 * pad_frac))) // 2
    hw = max(hw, hh * 3 // 2)
    x0, x1 = max(0, cx - hw), min(W, cx + hw); y0, y1 = max(0, cy - hh), min(H, cy + hh)
    return x0, y0, x1, y1


def change_heatmap(diff):
    """|sahte − authentic| × 4, INFERNO renk haritası (RGB)."""
    return cv2.cvtColor(cv2.applyColorMap(np.clip(diff.astype(np.int32) * 4, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)


def blend_heatmap(rgb, prob):
    """Görüntü %55 + ısı haritası %45."""
    return cv2.addWeighted(rgb, 0.55, heatmap_rgb(prob), 0.45, 0)
