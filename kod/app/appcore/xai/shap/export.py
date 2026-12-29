"""xai.shap.export — sonuçların dışa aktarımı (JSON · PNG · NPZ(float16) · MD)."""
from __future__ import annotations

import datetime
import json
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


def _f(x, nd=4):
    try:
        return f"{float(x):.{nd}f}"
    except Exception:
        return "—"


def write_markdown(results, meta: dict, comparison: Optional[dict] = None, panels_index: Optional[dict] = None):
    L = [f"# SHAP açıklama raporu · {meta.get('title', '')}", "",
         f"- Tarih: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}",
         f"- Görüntü: {meta.get('image', '?')} · kaynak: {meta.get('source', '?')}",
         f"- Yöntem ayarları: {meta.get('config', {})}", "",
         "## Model bazında sonuçlar", "",
         "| Model | Hedef | Yöntem | Referans | f(x) | E[f] | ΣSHAP | Toplamsallık hatası | Süre s | Durum |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        L.append(f"| {r.label} | {r.target.get('label', '')} | {r.method} | {r.reference} | {_f(r.fx)} | {_f(r.base)} | "
                 f"{_f(r.sum_shap)} | {_f(r.add_err, 5)} | {_f(r.seconds, 1)} | {r.status} |")
    L += ["", "Notlar:", "- Tüm hedefler olasılık ölçeğindedir (sigmoid). SHAP toplamı = f(x) − f(referans).",
          "- GERÇEK sınıfının SHAP haritası SAHTE'nin tam negatifidir (tek çıkışlı ikili model: p(gerçek) = 1 − p(sahte)).",
          "- Pozitif değer: pikselin bu hedefi SAHTE yönüne ittiği; negatif: GERÇEK yönüne ittiği anlamına gelir."]
    for r in results:
        if r.groups:
            L.append(f"- {r.label} kanal grubu katkıları: " + ", ".join(f"{k} {_f(v)}" for k, v in r.groups.items()))
        if r.status != "OK":
            L.append(f"- {r.label}: **{r.status}** — {r.message}")
    if comparison:
        L += ["", "## Model karşılaştırması", "", comparison.get("note", "")]
        for title, tab in (("Top-%5 pozitif bölge IoU", "iou"), ("Top-%5 pozitif bölge Dice", "dice"),
                           ("16×16 blok Spearman", "spearman")):
            M = comparison.get(tab)
            names = comparison.get("names", [])
            if M is None:
                continue
            L += ["", f"### {title}", "", "| | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
            for i, n in enumerate(names):
                L.append(f"| {n} | " + " | ".join(_f(v, 3) for v in M[i]) + " |")
    if panels_index:
        L += ["", "## Paneller", ""] + [f"- `{v}` — {k}" for k, v in panels_index.items()]
    return "\n".join(L) + "\n"


def export_results(results, outdir, meta: dict, panels: Optional[dict] = None, comparison: Optional[dict] = None,
                   extra_images: Optional[dict] = None):
    """panels: {model_label: {panel_adı: RGB uint8}} · extra_images: {dosya_adı: RGB uint8}. Dönüş: dosya yolları."""
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
    files, index = [], {}

    def save_png(name, img):
        p = out / name
        cv2.imwrite(str(p), cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if img.ndim == 3 else img)
        files.append(str(p)); return p.name

    for mi, (lab, pd_) in enumerate((panels or {}).items()):
        for pj, (pname, img) in enumerate(pd_.items()):
            if img is not None:
                index[f"{lab} · {pname}"] = save_png(f"m{mi:02d}_{pj:02d}.png", img)
    for name, img in (extra_images or {}).items():
        if img is not None:
            index[name] = save_png(name, img)
    arrays = {}
    for i, r in enumerate(results):
        if r.values is not None:
            arrays[f"r{i:02d}_values"] = r.values.astype(np.float16)
    if arrays:
        p = out / "shap_values.npz"; np.savez_compressed(p, **arrays); files.append(str(p))
    js = dict(meta=meta, results=[r.summary() for r in results],
              comparison={k: (np.asarray(v).tolist() if isinstance(v, np.ndarray) else v) for k, v in (comparison or {}).items()
                          if k not in ("masks", "maps", "common_rgb")})
    p = out / "shap_report.json"
    p.write_text(json.dumps(js, ensure_ascii=False, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)),
                 encoding="utf-8")
    files.append(str(p))
    p = out / "shap_report.md"; p.write_text(write_markdown(results, meta, comparison, index), encoding="utf-8"); files.append(str(p))
    return files
