"""xai.filters.regions — analiz bölgesi ve modelin kendi ön işlemesi."""
from __future__ import annotations

import math

import cv2
import numpy as np

from ...domain.frequency import project_freq_channels
from ...domain.imaging import to_rgb
from ...modeling.windows import IMAGENET_MEAN, IMAGENET_STD
from ...runtime import torch
from .stages import MAX_REGION, MODE_SCALED



def select_region(img, mask, mode: str, size: int):
    """Analiz bölgesi. Natif kırpma adli izleri korur (modeller natif çözünürlükte eğitildi); tam görüntü küçültülür."""
    img = to_rgb(img)
    H, W = img.shape[:2]
    size = int(max(32, min(MAX_REGION, size)))
    m = None if mask is None else (mask if mask.ndim == 2 else mask[..., 0])
    if m is not None and m.shape != (H, W):
        m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
    if mode == MODE_SCALED:
        s = min(1.0, size / max(H, W))
        if s < 1.0:
            nw, nh = max(1, int(round(W * s))), max(1, int(round(H * s)))
            reg = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
            mr = None if m is None else cv2.resize(m, (nw, nh), interpolation=cv2.INTER_NEAREST)
        else:
            reg, mr = img, m
        desc = f"tam görüntü {W}×{H} → {reg.shape[1]}×{reg.shape[0]} px (ölçek {s:.3f}, INTER_AREA)"
        return reg.copy(), (None if mr is None else mr.copy()), desc, dict(x=0, y=0, w=W, h=H, scale=s)
    if m is not None and (m > 127).any():
        ys, xs = np.nonzero(m > 127)
        cy, cx = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2
        how = "sahte bölge (GT kutusu) merkezli"
    else:
        cy, cx = H // 2, W // 2
        how = "görüntü merkezi"
    hh, ww = min(size, H), min(size, W)
    y0 = int(np.clip(cy - hh // 2, 0, H - hh)); x0 = int(np.clip(cx - ww // 2, 0, W - ww))
    reg = img[y0:y0 + hh, x0:x0 + ww].copy()
    mr = None if m is None else m[y0:y0 + hh, x0:x0 + ww].copy()
    desc = f"natif çözünürlük kırpma {ww}×{hh} px @ (x={x0}, y={y0}) — {how}; kaynak {W}×{H} px"
    return reg, mr, desc, dict(x=x0, y=y0, w=ww, h=hh, scale=1.0)


def preprocess(region_u8, how: str, multiple: int = 32):
    """Modelin eğitimdeki ön işlemesi. Sağ/alt dolgu 32'nin katına (smp kodlayıcı şartı / YOLO adımı) — haritalar sonra
    dolgusuz alana kırpılır. Dönüş: (1,C,Hp,Wp) float32 tensör, açıklama."""
    h, w = region_u8.shape[:2]
    Hp, Wp = int(math.ceil(h / multiple) * multiple), int(math.ceil(w / multiple) * multiple)
    if how == "yolo":
        pad = cv2.copyMakeBorder(region_u8, 0, Hp - h, 0, Wp - w, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        x = (pad.astype(np.float32) / 255.0).transpose(2, 0, 1)
        desc = "Ultralytics: RGB / 255 (ImageNet normalizasyonu yok), sağ/alt 114 gri dolgu (letterbox), fp32"
        return torch.from_numpy(np.ascontiguousarray(x))[None], desc
    pad = cv2.copyMakeBorder(region_u8, 0, Hp - h, 0, Wp - w, cv2.BORDER_REPLICATE)
    x = ((pad.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)
    t = torch.from_numpy(np.ascontiguousarray(x))[None]
    desc = "RGB / 255 → ImageNet ortalama/std normalizasyonu (eğitimdeki tanım), sağ/alt replicate dolgu, fp32"
    if how == "imagenet+freq":
        fc = torch.from_numpy(project_freq_channels(pad))[None]
        mu = fc.mean(dim=(2, 3), keepdim=True); sd = fc.std(dim=(2, 3), keepdim=True) + 1e-6
        t = torch.cat([t, (fc - mu) / sd], 1)
        desc += " + 2 frekans kanalı (FFT-HP D0=20, Laplacian) pencere başına standartlaştırma (_predict_unet ile aynı)"
    return t, desc
