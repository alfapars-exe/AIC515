"""xai.filters.export — ham değerler ve yüksek çözünürlüklü yayın şekilleri."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import cv2
import numpy as np

from .. import viewer
from .analysis import Analysis, LayerRecord
from .figures import act_on_original, cmap_rgb, norm_map
from .report import kernel_values_df, layers_df
from .stages import STAGES



def export_full_hr(an: Analysis, L: LayerRecord, f: int, stage: str, norm: str):
    """Yüksek çözünürlüklü dışa aktarım: natif çıktı haritası (PNG + float32 NPY), orijinal çözünürlükte bindirme PNG
    (≤ 50 MP), 300 dpi PNG + PDF yayın şekli (orijinal | aktivasyon (renk çubuklu) | bindirme, piksel eksenleri)."""
    out = viewer.new_export_dir("kernel")
    stem = f"{an.model_key.replace('/', '_')}__{L.name.replace('.', '_')}__f{f}__{stage}"
    a = L.stages[stage][f].astype(np.float32)
    H0, W0 = an.region.shape[:2]
    cell = L.out_stride * an.store_factor
    native = cmap_rgb(norm_map(a, norm, L, stage), "RdBu_r" if (a.min() < 0 and stage != "act") else "magma")
    lim = 50e6
    sc = min(1.0, (lim / (H0 * W0)) ** 0.5)
    _, _, ov_full, _ = act_on_original(an, L, f, stage, norm, maxside=int(max(H0, W0) * sc))
    files = viewer.export_native(out, stem, {"aktivasyon_natif": native, "bindirme_orijinal": ov_full, "orijinal": an.region},
                            {"aktivasyon_ham": a})
    up = cv2.resize(a, (int(round(a.shape[1] * cell)), int(round(a.shape[0] * cell))), interpolation=cv2.INTER_NEAREST)[:H0, :W0]
    signed = a.min() < 0 and stage != "act"
    files += viewer.publication_figure(an.region, up, f"{an.model_label} · {L.name} · filtre #{f} · {STAGES[stage]}", out, stem,
                                  gt=None if an.mask is None else an.mask > 127, cmap="RdBu_r" if signed else "magma",
                                  cbar_label="ham aktivasyon", symmetric=signed)
    return files


def export_raw(an: Analysis, L: LayerRecord, f: int):
    out = Path(tempfile.mkdtemp(prefix="xai_filters_"))
    base = f"{an.model_key.replace('/', '_')}__{L.name.replace('.', '_')}"
    npz = out / f"{base}.npz"
    np.savez_compressed(npz, weight=L.weight, bias=L.bias if L.bias is not None else np.zeros(0),
                        **{f"act_{k}": v.astype(np.float32) for k, v in L.stages.items()}, region=an.region)
    csv = out / f"{base}__filtre{f}.csv"
    kernel_values_df(an, L, f, max_rows=10 ** 6).to_csv(csv, index=False)
    js = out / f"{base}__ozet.json"
    js.write_text(json.dumps(dict(model=an.model_key, label=an.model_label, arch=an.arch, region=an.region_desc,
                                  preprocess=an.prep_desc, device=an.device, layers=layers_df(an).to_dict("records"),
                                  sha256=an.sha_after, input_equal=an.input_equal), ensure_ascii=False, indent=1, default=str),
                  encoding="utf-8")
    return [str(npz), str(csv), str(js)]
