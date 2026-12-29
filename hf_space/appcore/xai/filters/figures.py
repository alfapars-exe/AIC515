"""xai.filters.figures — kernel ve aktivasyon şekilleri (hepsi RGB uint8)."""
from __future__ import annotations

import functools
import io
import math
import textwrap
import threading

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
import numpy as np  # noqa: E402

from ..viewer import display, display_mask  # noqa: E402
from .analysis import Analysis, LayerRecord  # noqa: E402
from .kernels import channel_contributions, channel_label, is_color_layer  # noqa: E402
from .report import stats_df  # noqa: E402
from .stages import NORMS, PER_PAGE, STAGES  # noqa: E402

PLOT_LOCK = threading.RLock()  # pyplot/mathtext iş parçacığı güvenli değil; Gradio olayları eşzamanlı çalışabilir


def plot_locked(fn):
    @functools.wraps(fn)
    def wrap(*a, **k):
        with PLOT_LOCK:
            return fn(*a, **k)
    return wrap


def fig_to_np(fig, dpi=100):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    arr = cv2.imdecode(np.frombuffer(buf.getvalue(), np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)


def kernel_image(L: LayerRecord, f: int, per_filter=True):
    """Kernel görüntüsü (0 = gri). İlk katmanda RGB bileşik (5 kanallıda ilk 3 kanal), diğerlerinde Σ giriş kanalı."""
    w = L.weight[f]
    if is_color_layer(L):
        v = w[:3].transpose(1, 2, 0)
        s = np.abs(v).max() if per_filter else np.abs(L.weight[:, :3]).max()
        return np.clip(v / (2 * s + 1e-12) + 0.5, 0, 1)
    v = w.sum(0)
    s = np.abs(v).max() if per_filter else np.abs(L.weight.sum(1)).max()
    return np.clip(v / (2 * s + 1e-12) + 0.5, 0, 1)


def norm_map(a, mode, L: LayerRecord = None, stage=None):
    a = a.astype(np.float32)
    if mode == NORMS[1]:
        lo, hi = np.percentile(a, [1, 99])
    elif mode == NORMS[2] and L is not None:
        m = L.stage_stats(stage)[2]
        lo, hi = -m, m
    elif mode == NORMS[3] and L is not None:
        lo, hi = L.stage_stats(stage)[:2]
    else:
        lo, hi = float(a.min()), float(a.max())
    return np.clip((a - lo) / (hi - lo + 1e-12), 0, 1)


def _thumb(a, side=192):
    h, w = a.shape[:2]
    s = min(1.0, side / max(h, w))
    if s < 1:
        a = cv2.resize(a.astype(np.float32), (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    return a


def _kern_ticks(ax, k):
    kh, kw = k
    ax.set_xticks([0, kw - 1]); ax.set_yticks([0, kh - 1])
    ax.tick_params(labelsize=6, length=2)


def _title_strip(text, width_px, line_h=16):
    """Türkçe karakterli başlık şeridi (yalnız tek metin → hızlı); genişliğe göre satırlara bölünür."""
    lines = textwrap.wrap(text, max(30, int(width_px / 6.2)))
    h = line_h * len(lines) + 10
    fig = plt.figure(figsize=(width_px / 100, h / 100), dpi=100)
    fig.text(0.005, 0.5, "\n".join(lines), fontsize=8.5, va="center", ha="left", linespacing=1.3)
    fig.canvas.draw()
    arr = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return arr


def _mosaic(tiles, labels, cols, tile_px, title="", nearest=False, gap=6, label_h=15):
    """Hızlı grid: [0,1] aralığında gri (H,W) ya da RGB (H,W,3) karolar → tek uint8 görüntü (matplotlib alt-grafiksiz)."""
    n = len(tiles)
    cols = max(1, min(cols, n))
    rows = int(math.ceil(n / cols))
    cw, ch = tile_px + gap, tile_px + gap + label_h
    canvas = np.full((rows * ch + gap, cols * cw + gap, 3), 255, np.uint8)
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        t = np.clip(np.asarray(t, np.float32), 0, 1)
        h, w = t.shape[:2]
        s = tile_px / max(h, w)
        nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
        interp = cv2.INTER_NEAREST if (nearest or s >= 2) else cv2.INTER_AREA
        t = cv2.resize(t, (nw, nh), interpolation=interp)
        if t.ndim == 2:
            t = np.repeat(t[..., None], 3, 2)
        x0, y0 = gap + c * cw, gap + r * ch + label_h
        canvas[y0:y0 + nh, x0:x0 + nw] = (t * 255).astype(np.uint8)
        cv2.putText(canvas, str(labels[i]), (x0, y0 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (20, 20, 20), 1, cv2.LINE_AA)
    if title:
        strip = _title_strip(title, canvas.shape[1])
        if strip.shape[1] != canvas.shape[1]:
            strip = cv2.resize(strip, (canvas.shape[1], strip.shape[0]), interpolation=cv2.INTER_AREA)
        canvas = np.vstack([strip, canvas])
    return canvas


def fig_kernel_grid(L: LayerRecord, per_filter=True, cols=8):
    n = L.n_filters
    tiles = [kernel_image(L, i, per_filter) for i in range(n)]
    o, c, kh, kw = L.weight.shape
    kind = "RGB bileşik (5 kanallıda ilk 3 kanal)" if is_color_layer(L) else "Σ giriş kanalları (gri)"
    title = (f"Filtre ağırlıkları — {L.name} · {o}×{c}×{kh}×{kw} · {kind} · 0 = gri · "
             f"{'filtre başına' if per_filter else 'katman geneli'} ölçek")
    return _mosaic(tiles, [f"#{i}" for i in range(n)], cols if n <= 64 else 16, 72, title, nearest=True)


def fig_pairs(an: Analysis, L: LayerRecord, stage: str, page: int, norm: str, per_filter=True, cols_pairs=4):
    """Referans görseldeki düzen: 'filtre #i' kernel'i ile 'öznitelik haritası #i' yan yana."""
    n = L.n_filters
    a0 = max(0, (int(page) - 1) * PER_PAGE)
    idx = list(range(a0, min(n, a0 + PER_PAGE)))
    rows = int(math.ceil(len(idx) / cols_pairs))
    fig, axes = plt.subplots(rows, cols_pairs * 2, figsize=(cols_pairs * 2 * 1.75, rows * 1.85), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    maps = L.stages[stage]
    for j, f in enumerate(idx):
        r, c = divmod(j, cols_pairs)
        axk, axm = axes[r, 2 * c], axes[r, 2 * c + 1]
        im = kernel_image(L, f, per_filter)
        axk.axis("on"); axk.imshow(im, cmap=None if im.ndim == 3 else "gray", vmin=0, vmax=1, interpolation="nearest")
        _kern_ticks(axk, L.conv["kernel"]); axk.set_title(f"filtre #{f}", fontsize=7)
        mp = norm_map(_thumb(maps[f], 220), norm, L, stage)
        axm.axis("on"); axm.imshow(mp, cmap="gray", vmin=0, vmax=1, extent=(0, maps.shape[2], maps.shape[1], 0))
        flat = " (sabit/0)" if float(maps[f].max()) == float(maps[f].min()) else ""
        axm.tick_params(labelsize=5, length=2); axm.set_title(f"öznitelik haritası #{f}{flat}", fontsize=7)
    fig.suptitle(f"{an.model_label} · {L.name} · {STAGES[stage]} · filtre {idx[0]}–{idx[-1]} / {n}", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return fig_to_np(fig)


def fig_act_grid(an: Analysis, L: LayerRecord, stage: str, norm: str, cols=8):
    maps = L.stages[stage]
    n = maps.shape[0]
    tiles = [norm_map(_thumb(maps[i], 160), norm, L, stage) for i in range(n)]
    c, hh, ww = maps.shape
    title = f"Aktivasyon haritaları — {L.name} · {STAGES[stage]} · {c}×{hh}×{ww} · normalizasyon: {norm}"
    return _mosaic(tiles, [f"#{i}" for i in range(n)], cols if n <= 64 else 16, 150, title)


def fig_kernel_detail(an: Analysis, L: LayerRecord, f: int):
    w = L.weight[f]
    cin, kh, kw = w.shape
    m = float(np.abs(w).max()) + 1e-12
    annotate = kh * kw <= 49 and cin <= 8
    b = f" · bias {float(L.bias[f]):+.4f}" if L.bias is not None else " · bias yok"
    if cin > 8:  # çok kanallı (2.+ katman): hızlı mozaik, RdBu (mavi −, kırmızı +), ortak simetrik ölçek
        cmap = plt.get_cmap("RdBu_r")
        tiles = [cmap((w[c] / m + 1) / 2)[..., :3] for c in range(cin)]
        title = (f"{L.name} · filtre #{f} · {cin}×{kh}×{kw} gerçek ağırlıklar (checkpoint){b} · her karo bir giriş kanalı · "
                 f"mavi −{m:.3f} … kırmızı +{m:.3f} · değerler tabloda")
        return _mosaic(tiles, [str(c) for c in range(cin)], 16, 48, title, nearest=True)
    if cin <= 8:
        cols = cin + (1 if is_color_layer(L) else 0)
        fig, axes = plt.subplots(1, cols, figsize=(cols * 2.3, 2.6), squeeze=False)
        axes = axes[0]
    else:
        cols = int(math.ceil(math.sqrt(cin)))
        rows = int(math.ceil(cin / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 0.9, rows * 0.95 + 0.6), squeeze=False)
        axes = axes.ravel()
    im = None
    for c in range(len(axes)):
        ax = axes[c]
        if c >= cin:
            if is_color_layer(L) and c == cin:
                ax.imshow(kernel_image(L, f, True), interpolation="nearest")
                ax.set_title("RGB bileşik", fontsize=8); _kern_ticks(ax, (kh, kw))
            else:
                ax.axis("off")
            continue
        im = ax.imshow(w[c], cmap="RdBu_r", vmin=-m, vmax=m, interpolation="nearest")
        if annotate:
            ax.set_title(channel_label(an, L, c), fontsize=8)
            for yy in range(kh):
                for xx in range(kw):
                    ax.text(xx, yy, f"{w[c, yy, xx]:.2f}", ha="center", va="center", fontsize=6 if kw > 5 else 7,
                            color="white" if abs(w[c, yy, xx]) > 0.55 * m else "black")
            _kern_ticks(ax, (kh, kw))
        else:
            ax.set_title(str(c), fontsize=6, pad=1); ax.axis("off")
    if im is not None:
        fig.colorbar(im, ax=list(np.atleast_1d(axes)), fraction=0.025, pad=0.02, label="ağırlık değeri")
    fig.suptitle(f"{L.name} · filtre #{f} · {cin}×{kh}×{kw} gerçek ağırlıklar (checkpoint){b}", fontsize=9)
    return fig_to_np(fig)


def fig_act_detail(an: Analysis, L: LayerRecord, stage: str, f: int):
    a = L.stages[stage][f].astype(np.float32)
    fig, (ax, axh) = plt.subplots(1, 2, figsize=(10.5, 4.2), gridspec_kw=dict(width_ratios=[2.2, 1]))
    if a.min() < 0:
        m = float(np.abs(a).max()) + 1e-12
        im = ax.imshow(a, cmap="RdBu_r", vmin=-m, vmax=m)
    else:
        im = ax.imshow(a, cmap="magma")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="ham aktivasyon değeri")
    ax.set_title(f"{L.name} · filtre #{f} · {STAGES[stage]} · {a.shape[1]}×{a.shape[0]} (1/{L.out_stride:g})", fontsize=9)
    axh.hist(a.ravel(), bins=80, color="#4c72b0")
    axh.set_yscale("log")
    axh.yaxis.set_major_formatter(matplotlib.ticker.LogFormatter())  # mathtext'siz etiketler
    axh.set_title(f"min {a.min():.3f} · maks {a.max():.3f}\nort {a.mean():.3f} · std {a.std():.3f} · >0 %{100 * (a > 0).mean():.1f}", fontsize=8)
    axh.tick_params(labelsize=7)
    fig.tight_layout()
    return fig_to_np(fig)


def _overlay(rgb, a01, alpha=0.5):
    hm = cv2.applyColorMap((cv2.resize(a01, (rgb.shape[1], rgb.shape[0])) * 255).astype(np.uint8), cv2.COLORMAP_JET)
    hm = cv2.cvtColor(hm, cv2.COLOR_BGR2RGB)
    return (rgb.astype(np.float32) * (1 - alpha) + hm.astype(np.float32) * alpha).astype(np.uint8)


def _draw_mask_box(rgb, mask):
    out = rgb.copy()
    if mask is not None and (mask > 127).any():
        ys, xs = np.nonzero(mask > 127)
        cv2.rectangle(out, (int(xs.min()), int(ys.min())), (int(xs.max()), int(ys.max())), (40, 120, 255), max(1, out.shape[1] // 250))
    return out


def _rd(an, maxside=1600):
    """Şekiller için ekran çözünürlüğünde orijinal bölge + maske (en-boy korunur)."""
    r = display(an.region, maxside)
    m = None if an.mask is None else (display_mask(an.mask > 127, r.shape[:2]).astype(np.uint8) * 255)
    return r, m


def fig_compare(an: Analysis, L: LayerRecord, f: int, stage: str, norm: str):
    """D · Orijinal ↔ filtre çıktısı. İlk katmanda kanal katkıları W[f,c]⋆x_c ve toplamları da gösterilir."""
    rgb_d, msk_d = _rd(an)
    reg = _draw_mask_box(rgb_d, msk_d)
    contrib, total = channel_contributions(an, L, f)
    stage_keys = list(L.stages.keys())
    if contrib is not None:
        nC = contrib.shape[0]
        cols = max(nC + 2, len(stage_keys) + 1)
        fig, axes = plt.subplots(2, cols, figsize=(cols * 2.6, 5.6), squeeze=False)
        for ax in axes.ravel():
            ax.axis("off")
        axes[0, 0].imshow(reg); axes[0, 0].set_title("Orijinal bölge (mavi: GT)", fontsize=8)
        im = kernel_image(L, f, True)
        axes[0, 1].imshow(im, interpolation="nearest"); axes[0, 1].set_title(f"filtre #{f} (RGB bileşik)", fontsize=8)
        m = float(np.abs(contrib).max()) + 1e-12
        for c in range(nC):
            axes[0, 2 + c].imshow(contrib[c], cmap="RdBu_r", vmin=-m, vmax=m)
            axes[0, 2 + c].set_title(f"W[{f},{channel_label(an, L, c)}] ⋆ x_{channel_label(an, L, c)}", fontsize=8)
        d = float(np.abs(total - L.stages["conv"][f].astype(np.float32)).max())
        axes[1, 0].imshow(norm_map(total, norm), cmap="gray"); axes[1, 0].set_title(f"Σ kanallar + bias\n(max|Δ| conv'a göre {d:.1e})", fontsize=8)
        for j, sk in enumerate(stage_keys):
            axes[1, 1 + j].imshow(norm_map(L.stages[sk][f], norm, L, sk), cmap="gray")
            axes[1, 1 + j].set_title(STAGES[sk], fontsize=8)
        a = norm_map(np.abs(L.stages[stage][f].astype(np.float32)), NORMS[1])
        axes[1, 1 + len(stage_keys)].imshow(_overlay(rgb_d, a)); axes[1, 1 + len(stage_keys)].set_title("|aktivasyon| bindirme", fontsize=8)
    else:
        fig, axes = plt.subplots(1, 4, figsize=(13, 3.6))
        for ax in axes:
            ax.axis("off")
        axes[0].imshow(reg); axes[0].set_title("Orijinal bölge (mavi: GT)", fontsize=8)
        axes[1].imshow(norm_map(L.stages[stage][f], norm, L, stage), cmap="gray"); axes[1].set_title(f"filtre #{f} · {STAGES[stage]}", fontsize=8)
        a = norm_map(np.abs(L.stages[stage][f].astype(np.float32)), NORMS[1])
        axes[2].imshow(_overlay(rgb_d, a)); axes[2].set_title("|aktivasyon| bindirme", fontsize=8)
        e = np.abs(L.stages[stage].astype(np.float32)).mean(0)
        axes[3].imshow(_overlay(rgb_d, norm_map(e, NORMS[1]))); axes[3].set_title("katman enerjisi: ort|a| (tüm filtreler)", fontsize=8)
    fig.suptitle(f"{an.model_label} · {L.name} · filtre #{f}", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig_to_np(fig)


def fig_top_filters(an: Analysis, L: LayerRecord, stage: str, norm: str, k=8):
    df = stats_df(an, L, stage)
    key = "iç/dış oranı" if "iç/dış oranı" in df.columns else "ort|a|"
    top = df.sort_values(key, ascending=False).head(k)
    cols = 3
    rows = int(math.ceil((len(top) + 1) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.4, rows * 3.0), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    axes[0, 0].imshow(_draw_mask_box(*_rd(an))); axes[0, 0].set_title("Orijinal bölge", fontsize=8)
    for j, r in enumerate(top.itertuples(index=False)):
        f = int(r[0])
        ax = axes.ravel()[j + 1]
        ax.imshow(norm_map(L.stages[stage][f], norm, L, stage), cmap="gray")
        lab = f"#{f} · {key} {df.loc[f, key]}"
        if "sezgisel tür" in df.columns:
            lab += f"\n{df.loc[f, 'sezgisel tür']}"
        ax.set_title(lab, fontsize=7)
    crit = "GT kutusu içi/dışı ort|a| oranı" if key == "iç/dış oranı" else "ortalama |aktivasyon|"
    fig.suptitle(f"En güçlü {len(top)} filtre ({crit}) — {L.name} · {STAGES[stage]}", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig_to_np(fig)


def cmap_rgb(a01, name):
    return (matplotlib.colormaps[name](np.clip(a01, 0, 1))[..., :3] * 255).astype(np.uint8)


def act_on_original(an: Analysis, L: LayerRecord, f: int, stage: str, norm: str, maxside=2400):
    """Seçili filtrenin aktivasyonu ORİJİNAL görüntü koordinatlarında: her çıktı hücresi (stride × saklama ölçeği) px'lik
    bloğu kaplar. Dönüş: (orijinal (ekran), renkli harita (ekran), bindirme (ekran), açıklama)."""
    H0, W0 = an.region.shape[:2]
    img_d = display(an.region, maxside)
    hd, wd = img_d.shape[:2]
    cell = L.out_stride * an.store_factor
    a = L.stages[stage][f].astype(np.float32)
    z = norm_map(a, norm, L, stage)
    sc = wd / W0
    big = cv2.resize(z, (max(1, int(round(a.shape[1] * cell * sc))), max(1, int(round(a.shape[0] * cell * sc)))),
                     interpolation=cv2.INTER_NEAREST if cell * sc >= 2 else cv2.INTER_AREA)[:hd, :wd]
    if big.shape != (hd, wd):
        big = cv2.copyMakeBorder(big, 0, hd - big.shape[0], 0, wd - big.shape[1], cv2.BORDER_REPLICATE)
    signed = a.min() < 0 and stage != "act"
    col = cmap_rgb(big, "RdBu_r" if signed else "magma")
    w = (np.abs(big - 0.5) * 2 if signed else big)[..., None]
    ov = (img_d.astype(np.float32) * (1 - 0.8 * w) + col.astype(np.float32) * 0.8 * w).astype(np.uint8)
    if an.mask is not None and (an.mask > 127).any():
        ov = _draw_mask_box(ov, cv2.resize(an.mask, (wd, hd), interpolation=cv2.INTER_NEAREST))
    desc = (f"{L.name} · filtre #{f} · {STAGES[stage]} · çıktı {a.shape[1]}×{a.shape[0]} hücre → orijinal {W0}×{H0} px "
            f"(1 hücre = {cell:g}×{cell:g} px) · ekran {wd}×{hd} · {'tam görüntü' if an.full else 'kırpılmış bölge'}")
    return img_d, col, ov, desc
