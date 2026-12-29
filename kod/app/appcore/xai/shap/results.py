"""xai.shap.results — açıklama sonucu veri yapısı ve sonuç tablosu."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np


@dataclass
class ExplanationResult:
    model: str
    label: str
    family: str
    method: str                      # partition | gradient
    target: dict                     # TargetSpec.to_dict()
    reference: str                   # kullanılan referans (authentic eş / blur(32,32) / inpaint_telea …)
    values: Optional[np.ndarray] = None   # (h, w, C) float16 — SHAP değerleri (C = 3 RGB; Gradient 5 kanallıda 5)
    fx: float = float("nan")         # f(x): hedefin modeldeki gerçek değeri
    base: float = float("nan")       # E[f] / f(referans)
    sum_shap: float = float("nan")
    add_err: float = float("nan")    # |base + ΣSHAP − f(x)|
    n_evals: int = 0
    seconds: float = 0.0
    peak_mem_mb: Optional[float] = None
    status: str = "OK"               # OK | UNSUPPORTED | FAIL
    message: str = ""
    groups: dict = field(default_factory=dict)   # kanal grubu katkıları (5 kanal U-Net, Gradient)
    notes: list = field(default_factory=list)
    cached: bool = False
    key: str = ""

    @property
    def ok(self):
        return self.status == "OK" and self.values is not None

    def shap_map(self):
        """(h, w) — kanallar üzerinden toplam (piksel başına katkı)."""
        return None if self.values is None else self.values.astype(np.float32).sum(axis=-1)

    def summary(self):
        d = {k: v for k, v in asdict(self).items() if k != "values"}
        d["values_shape"] = None if self.values is None else list(self.values.shape)
        return d


def result_table_rows(results):
    rows = []
    for r in results:
        rows.append({"Model": r.label, "Hedef": r.target.get("label", r.target.get("kind")), "Yöntem": r.method,
                     "Referans": r.reference, "f(x)": r.fx, "E[f]": r.base, "ΣSHAP": r.sum_shap,
                     "Toplamsallık hatası": r.add_err, "Değerlendirme": r.n_evals, "Süre s": r.seconds,
                     "Tepe bellek MB": r.peak_mem_mb, "Durum": r.status + (" (önbellek)" if r.cached else ""),
                     "Not": "; ".join([r.message] + list(r.notes)).strip("; ")})
    return rows
