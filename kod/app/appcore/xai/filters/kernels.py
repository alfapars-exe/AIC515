"""xai.filters.kernels — kernel geometrisi: kanal katkıları ve sezgisel filtre etiketi."""
from __future__ import annotations

import math

import numpy as np

from ...runtime import torch
from .analysis import Analysis, LayerRecord, block_mean
from .regions import preprocess



def is_color_layer(L: LayerRecord):
    return L.idx == 0 and L.weight.shape[1] in (3, 5)


def channel_label(an, L, c):
    if L.idx == 0 and c < len(an.channel_names):
        return an.channel_names[c]
    return f"giriş kanalı {c}"


def channel_contributions(an: Analysis, L: LayerRecord, f: int):
    """İlk katman (girdi = görüntü kanalları): filtre f'nin her giriş kanalına ayrı uygulanması W[f,c] ⋆ x_c.
    Toplam + bias = conv çıktısı (kanal birleştirmesinin açık gösterimi). Dönüş: (katkılar (C,h,w), toplam+bias)."""
    c = L.conv
    if L.idx != 0 or c["groups"] != 1:
        return None, None
    xa = an.x if an.x is not None else preprocess(an.region, an.preprocess)[0][0].numpy()
    if L.weight.shape[1] != xa.shape[0]:
        return None, None
    x = torch.from_numpy(xa.astype(np.float32))[None]
    Wf = torch.from_numpy(L.weight[f:f + 1].astype(np.float32))
    pad = c["padding"]
    contrib = []
    for ch in range(x.shape[1]):
        y = torch.nn.functional.conv2d(x[:, ch:ch + 1], Wf[:, ch:ch + 1], None, c["stride"], pad, c["dilation"], 1)
        contrib.append(y[0, 0].numpy())
    fct = an.store_factor
    contrib = np.stack(contrib)
    if fct > 1:
        s = int(round(L.out_stride))
        contrib = block_mean(contrib[:, :-(-an.region.shape[0] // s), :-(-an.region.shape[1] // s)], fct)
    hh, ww = L.out_shape[1], L.out_shape[2]
    contrib = contrib[:, :hh, :ww]
    total = contrib.sum(0) + (float(L.bias[f]) if L.bias is not None else 0.0)
    return contrib, total


def describe_filter(w: np.ndarray, channel_names=None) -> str:
    """İlk katman kernel'i için SEZGİSEL düşük-seviye özellik etiketi (kenar / çizgi / renk karşıtlığı / doku / düşük geçiren).
    Yalnız kernel geometrisinden hesaplanır; kesin sınıflandırma değildir."""
    a = np.abs(w).sum() + 1e-12
    dc = abs(w.sum()) / a
    rgb = w[:3] if w.shape[0] >= 3 else None
    if rgb is not None:
        s = rgb.reshape(3, -1).sum(1)
        if (s.max() > 0 > s.min()) and min(abs(s.max()), abs(s.min())) > 0.25 * np.abs(rgb).sum() / 3:
            hi, lo = int(np.argmax(s)), int(np.argmin(s))
            names = channel_names or ["R", "G", "B"]
            return f"renk karşıtlığı ({names[hi]}+ / {names[lo]}−)"
    g = w.mean(0)
    if dc > 0.6:
        return "düşük geçiren / ortalama parlaklık"
    gy, gx = np.gradient(g)
    jxx, jyy, jxy = (gx * gx).sum(), (gy * gy).sum(), (gx * gy).sum()
    coh = math.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (jxx + jyy + 1e-12)
    if coh > 0.45:
        theta = 0.5 * math.degrees(math.atan2(2 * jxy, jxx - jyy))  # gradyan yönü
        edge_dir = (theta + 90) % 180
        sym = float(np.corrcoef(g.ravel(), np.rot90(g, 2).ravel())[0, 1]) if g.std() > 0 else 0.0
        kind = "kenar" if sym < -0.3 else ("çizgi / çubuk" if sym > 0.3 else "kenar / çizgi")
        return f"{kind} (yön ≈ {edge_dir:.0f}°)"
    return "doku / nokta (yüksek frekans)"
