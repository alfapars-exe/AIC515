"""appcore.figures — matplotlib şekilleri (histogram, yakın plan montajı); domain dışındadır çünkü pyplot durumu tutar."""
from __future__ import annotations

import io
import math

import cv2
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .domain.imaging import to_gray  # noqa: E402


def hist_figure(before: np.ndarray, after: np.ndarray):
    fig, ax = plt.subplots(1, 2, figsize=(7.5, 2.6), dpi=100)
    for a, im, t in ((ax[0], before, "Önce"), (ax[1], after, "Sonra")):
        g = to_gray(im) if im.ndim == 3 else im
        a.hist(g.ravel(), bins=256, range=(0, 255), color="#4C72B0")
        a.set_title(f"{t} — histogram (gri)", fontsize=9)
        a.set_xlim(0, 255); a.tick_params(labelsize=7)
    fig.tight_layout()
    return fig


def montage(panels, zb, title):
    """Yakın plan paneli: (başlık, görüntü) listesi → tek görüntü (matplotlib; Türkçe karakter destekli)."""
    x0, y0, x1, y1 = zb
    n = len(panels); cols = min(4, n); rows = int(math.ceil(n / cols))
    aspect = (x1 - x0) / max(1, (y1 - y0))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 4.2 * rows / max(aspect, 0.6) + 0.6), dpi=110, squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (t, im) in zip(axes.ravel(), panels):
        crop = im[y0:y1, x0:x1]
        if crop.size == 0:  # farklı boyutlu panel (güvenlik): tüm görüntüyü göster
            crop = im
        ax.imshow(crop, cmap="gray" if crop.ndim == 2 else None, interpolation="nearest")
        ax.set_title(t, fontsize=9)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    buf = io.BytesIO(); fig.savefig(buf, format="png"); plt.close(fig)
    return cv2.cvtColor(cv2.imdecode(np.frombuffer(buf.getvalue(), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def batch_figure(per):
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), dpi=100)
    f = per[per["Etiket"] == 1]
    models = list(dict.fromkeys(per["Model"]))
    x = np.arange(len(models)); w = 0.38
    vb = [pd.to_numeric(f[f["Model"] == m]["F1 bbox-GT"], errors="coerce").mean() for m in models]
    vp = [pd.to_numeric(f[f["Model"] == m]["F1 piksel-GT"], errors="coerce").mean() for m in models]
    ax[0].bar(x - w / 2, np.nan_to_num(vb), w, label="bbox-GT", color="#4C72B0")
    ax[0].bar(x + w / 2, np.nan_to_num(vp), w, label="piksel-değişim GT", color="#DD8452")
    ax[0].set_xticks(x); ax[0].set_xticklabels([m.replace(" · ", "\n", 1) for m in models], fontsize=7)
    ax[0].set_ylim(0, 1); ax[0].set_ylabel("ortalama F1@τ"); ax[0].set_title("Lokalizasyon: aynı tahmin, iki GT", fontsize=9); ax[0].legend(fontsize=7)
    for i, m in enumerate(models):
        d = per[per["Model"] == m]
        for lab, col in ((1, "#C44E52"), (0, "#55A868")):
            s = d[d["Etiket"] == lab]["Görüntü skoru"]
            ax[1].scatter(np.full(len(s), i) + (0.12 if lab else -0.12), s, s=12, color=col, alpha=0.7, label=("sahte" if lab else "authentic") if i == 0 else None)
    ax[1].set_xticks(range(len(models))); ax[1].set_xticklabels([m.replace(" · ", "\n", 1) for m in models], fontsize=7)
    ax[1].set_ylabel("görüntü skoru (top-%1)"); ax[1].set_title("Görüntü-düzeyi skorlar", fontsize=9); ax[1].legend(fontsize=7)
    fig.tight_layout()
    return fig
