"""xai.filters.report — tablolar ve açıklama metinleri."""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .analysis import Analysis, LayerRecord
from .kernels import channel_label, describe_filter, is_color_layer
from .loading import LoadedModel
from .stages import STAGES



def kernel_values_df(an: Analysis, L: LayerRecord, f: int, max_rows=512):
    w = L.weight[f]
    cin, kh, kw = w.shape
    rows = []
    for c in range(cin):
        for yy in range(kh):
            rows.append([channel_label(an, L, c), yy] + [round(float(v), 6) for v in w[c, yy]])
            if len(rows) >= max_rows:
                break
    return pd.DataFrame(rows, columns=["giriş kanalı", "satır"] + [f"k{j}" for j in range(kw)])


def _mask_at(an: Analysis, shape_hw):
    if an.mask is None or not (an.mask > 127).any():
        return None
    return cv2.resize((an.mask > 127).astype(np.uint8), (shape_hw[1], shape_hw[0]), interpolation=cv2.INTER_NEAREST) > 0


def stats_df(an: Analysis, L: LayerRecord, stage: str):
    maps = L.stages[stage]
    mk = _mask_at(an, maps.shape[1:])
    rows = []
    for f in range(maps.shape[0]):
        a = maps[f].astype(np.float32)
        r = dict(filtre=f, min=round(float(a.min()), 4), maks=round(float(a.max()), 4), ort=round(float(a.mean()), 4),
                 std=round(float(a.std()), 4), **{"%>0": round(100 * float((a > 0).mean()), 1)}, **{"ort|a|": round(float(np.abs(a).mean()), 4)})
        if mk is not None and mk.any() and (~mk).any():
            i, o = float(np.abs(a[mk]).mean()), float(np.abs(a[~mk]).mean())
            r.update({"GT içi ort|a|": round(i, 4), "GT dışı ort|a|": round(o, 4), "iç/dış oranı": round(i / (o + 1e-9), 3)})
        if is_color_layer(L):
            r["sezgisel tür"] = describe_filter(L.weight[f], an.channel_names)
        rows.append(r)
    return pd.DataFrame(rows)


def layers_df(an: Analysis):
    rows = []
    for L in an.layers:
        c = L.conv
        rows.append({"#": L.idx, "katman": L.name, "ağırlık şekli": "×".join(map(str, L.weight.shape)),
                     "filtre": L.n_filters, "kernel": f"{c['kernel'][0]}×{c['kernel'][1]}", "stride": str(c["stride"]),
                     "padding": str(c["padding"]), "dilation": str(c["dilation"]), "groups": c["groups"], "bias": c["bias"],
                     "çıkış (C×h×w)": "×".join(map(str, L.out_shape)), "çözünürlük": f"1/{L.out_stride:g}",
                     "aşamalar": " → ".join(["conv"] + [L.stage_ops[k] for k in L.stages if k != "conv"]),
                     "doğrulama max|Δ|": f"{L.verify['max_abs']:.2e}", "göreli": f"{L.verify['rel']:.1e}",
                     "ağırlık = checkpoint": L.verify["weight_is_checkpoint"]})
    return pd.DataFrame(rows)


def verify_ok(L: LayerRecord, tol_rel=1e-4):
    return L.verify["weight_is_checkpoint"] and L.verify["rel"] <= tol_rel


def verify_md(an: Analysis):
    ok_all = all(verify_ok(L) for L in an.layers)
    worst = max(L.verify["rel"] for L in an.layers)
    s = (f"**Doğrulama:** {'✅' if ok_all and an.input_equal and an.sha_before == an.sha_after else '⚠️'} "
         f"bağımsız F.conv2d (checkpoint kernel'i) = modelin kendi conv çıktısı — en kötü göreli fark **{worst:.1e}** "
         f"(tolerans 1e-4; fp32{' / cuDNN-TF32' if an.device == 'cuda' else ''}) · "
         f"ilk conv'un girdisi = ön işlenmiş tensör: **{'evet' if an.input_equal else 'HAYIR'}** · "
         f"ağırlık SHA-256 analiz öncesi/sonrası: **{'aynı' if an.sha_before == an.sha_after else 'FARKLI'}** "
         f"(`{an.sha_after[:16]}…`)  \n"
         f"**Hesap:** {an.device} · {an.sec:.2f} s · tepe GPU {an.peak_gpu_mb:.0f} MiB · saklanan haritalar "
         f"{an.stored_mb:.1f} MiB ({an.store_dtype}) · forward ilk katmanlardan sonra durduruldu (derin katmanlar hesaplanmadı).")
    return s


def arch_md(lm: LoadedModel, layers=None):
    s = (f"**Mimari:** `{lm.arch}` · {lm.n_params / 1e6:.2f} M parametre · giriş {lm.in_ch} kanal "
         f"({', '.join(lm.channel_names)}) · ön işleme `{lm.preprocess}`  \n**Kaynak:** `{Path(lm.spec.path).name}` "
         f"({lm.spec.group}) · {lm.note}")
    if layers:
        s += "  \n**Tespit edilen ilk conv katmanları** (yürütme sırası, çıkış ≥ girdinin 1/4'ü): " + \
             " · ".join(f"`{L.name}` {L.weight.shape[0]}×{L.weight.shape[1]}×{L.conv['kernel'][0]}×{L.conv['kernel'][1]} "
                        f"s{L.conv['stride'][0]} (1/{L.out_stride:g})" for L in layers)
    return s


def layer_md(an: Analysis, L: LayerRecord):
    c = L.conv
    w = L.weight
    s = (f"**Katman:** `{L.name}` ({c['type']}) · **filtre sayısı** {L.n_filters} · **kernel** {c['kernel'][0]}×{c['kernel'][1]} · "
         f"giriş {c['in_ch']} → çıkış {c['out_ch']} kanal · stride {c['stride']} · padding {c['padding']} ({c['padding_mode']}) · "
         f"dilation {c['dilation']} · groups {c['groups']} · bias {'var' if c['bias'] else 'yok'}  \n"
         f"**Ağırlıklar:** min {w.min():+.4f} · maks {w.max():+.4f} · ort {w.mean():+.5f} · std {w.std():.4f} · "
         f"‖W‖₂ {np.linalg.norm(w):.3f}")
    if L.norm_params is not None:
        s += f"  \n**Sonraki normalizasyon:** `{L.norm_params['op']}` (eps {L.norm_params['eps']:g}) — filtre başına γ, β, μ, σ² ayrıntıda."
    s += f"  \n**Kayıtlı aşamalar:** " + " → ".join([STAGES[k] + (f" `{L.stage_ops[k]}`" if k in L.stage_ops else "") for k in L.stages])
    s += f"  \n**Girdi bölgesi:** {an.region_desc}  \n**Ön işleme:** {an.prep_desc}"
    return s


def filter_md(an: Analysis, L: LayerRecord, f: int):
    s = f"**Filtre #{f}** · `{L.name}`"
    if is_color_layer(L):
        s += f" · sezgisel tür: **{describe_filter(L.weight[f], an.channel_names)}** (kernel geometrisinden; kesin değildir)"
    if L.norm_params is not None:
        p = L.norm_params
        g, b, mu, var = p["gamma"][f], p["beta"][f], p["mean"][f], p["var"][f]
        s += (f"  \nBN: γ {g:+.4f} · β {b:+.4f} · μ {mu:+.4f} · σ² {var:.4f} → BN(z) = {g / math.sqrt(var + p['eps']):+.4f}·z "
              f"{b - g * mu / math.sqrt(var + p['eps']):+.4f}")
    return s
