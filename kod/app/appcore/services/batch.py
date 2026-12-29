"""services.batch — toplu test: tohumlu örneklem × modeller, örnek bazında tablo, özet, grafik ve dosyalar."""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any, Optional

import pandas as pd

from ..domain.degradations import get_degradation
from ..domain.ground_truth import derive_pixel_gt
from ..errors import InputError
from ..figures import batch_figure

MODES = ["Yalnız sahte görüntüler (lokalizasyon)", "Sahte + authentic eşi (dengeli tespit)"]
COLUMNS = ["Örnek", "Kaynak", "Üretici", "Alan", "İşaretçi", "Girdi", "Etiket", "Model", "Görüntü skoru", "Karar", "Doğru",
           "F1 bbox-GT", "IoU bbox-GT", "AP bbox-GT", "F1 piksel-GT", "AP piksel-GT", "Uyg. F1@0.5", "Ref F1@0.5", "Uyg. AP", "Ref AP", "Pozitif piksel %"]
REFERENCE_NOTE = ("Referans (rapor, resmî test 812 görüntü, 3 tohum): bbox-GT modeli F1@τ* 0,846 · AUPRC 0,950; aynı tahminler piksel-GT ile F1 ≈ 0,45. "
                  "Küçük örneklemde değerler örnekleme hatası içerir; 'Ref' sütunları aynı görüntülerde boru hattının kayıtlı sonuçlarıdır.")


@dataclass(frozen=True)
class SampleFilter:
    split: str
    source: str
    tool: str
    area: str
    marker: str
    max_mp: float


@dataclass(frozen=True)
class BatchRequest:
    filter: SampleFilter
    n: int
    seed: int
    mode: str
    degradation: str
    localizers: list
    classifiers: list

    @property
    def paired(self) -> bool:
        return self.mode == MODES[1]


@dataclass
class BatchUpdate:
    progress: str
    per_sample: pd.DataFrame
    summary: pd.DataFrame
    figure: Any = None
    files: Optional[list] = None


class BatchTestService:
    def __init__(self, samples, engine, evaluator, names, reports):
        self._samples = samples
        self._engine = engine
        self._evaluator = evaluator
        self._names = names
        self._reports = reports

    def run(self, q: BatchRequest):
        t0, dev = time.time(), self._engine.compute.label
        if not q.localizers and not q.classifiers:
            raise InputError("En az bir model seçin.")
        keys = self._draw(q)
        rows, skipped = [], []
        for i, key in enumerate(keys, 1):
            try:
                sample = self._samples.load(key)
            except Exception as e:  # noqa: BLE001 — bozuk tek örnek toplu testi durdurmasın
                skipped.append(f"{key}: {e}"); continue
            rows += self._sample_rows(q, sample)
            per = pd.DataFrame(rows, columns=COLUMNS)
            yield BatchUpdate(f"**{i}/{len(keys)}** örnek işlendi · {time.time() - t0:.0f} s · {dev}"
                              + (f"  \n⚠ {len(skipped)} örnek atlandı" if skipped else ""), per, aggregate(per))
        per = pd.DataFrame(rows, columns=COLUMNS)
        summary, figure = aggregate(per), batch_figure(per)
        config = dict(filtre=asdict(q.filter), n=len(keys), seed=q.seed, mod=q.mode, bozulma=q.degradation, unet=q.localizers, resnet=q.classifiers,
                      cihaz=self._engine.compute.device, zero_gpu=self._engine.compute.zero_gpu,
                      sure_s=round(time.time() - t0, 1), ornekler=keys)
        files = self._reports.batch(config, per, summary, figure)
        yield BatchUpdate(f"### Tamamlandı — {len(keys)} örnek, {time.time() - t0:.0f} s ({dev})\n{REFERENCE_NOTE}", per, summary, figure, files)

    def _draw(self, q):
        f = q.filter
        keys = self._samples.draw(self._samples.filter(f.split, f.source, f.tool, f.area, q.paired, f.marker, f.max_mp), q.n, q.seed)
        if not keys:
            raise InputError("Filtrelere uyan (ve bucket'ta mevcut) örnek yok. Filtreleri gevşetin.")
        return keys

    def _sample_rows(self, q, sample):
        degradation, meta, auth = get_degradation(q.degradation), sample.meta, sample.authentic
        inputs = [("sahte", degradation.apply(sample.image), 1)]
        if q.paired and auth is not None:
            inputs.append(("authentic", degradation.apply(auth), 0))
        gt_pixel = derive_pixel_gt(sample.image, auth)[0] if auth is not None else None
        rows = []
        for (kind, _, label), res in zip(inputs, self._engine.predict(q.localizers, q.classifiers, [x[1] for x in inputs], 112)):
            base = {"Örnek": sample.key, "Kaynak": meta.get("source"), "Üretici": meta.get("tool"), "Alan": meta.get("area_bin"),
                    "İşaretçi": "var" if meta.get("has_marker_index") else "yok", "Girdi": kind, "Etiket": label}
            for n in q.classifiers:
                rows.append({**base, **self._decision_cells(n, self._evaluator.patches(n, res[n].scores), label)})
            for n in q.localizers:
                ev = self._evaluator.localization(n, res[n].probability, label, sample.mask, gt_pixel if sample.mask is not None else None,
                                                  meta, degradation.identity)
                rows.append({**base, **self._decision_cells(n, ev.decision, label), **self._metric_cells(ev)})
        return rows

    def _decision_cells(self, model, d, label):
        return {"Model": self._names.label(model), "Görüntü skoru": d.score, "Karar": int(d.forged), "Doğru": int(int(d.forged) == label)}

    @staticmethod
    def _metric_cells(ev):
        r = {"Pozitif piksel %": 100 * ev.binary.mean()}
        if ev.bbox:
            r.update({"F1 bbox-GT": ev.bbox["F1"], "IoU bbox-GT": ev.bbox["IoU"], "AP bbox-GT": ev.bbox["AP"],
                      "Uyg. F1@0.5": ev.bbox_at_half["F1"], "Uyg. AP": ev.bbox["AP"]})
        if ev.reference is not None:
            r.update({"Ref F1@0.5": float(ev.reference["f1_0p5"]), "Ref AP": float(ev.reference["ap_img"])})
        if ev.pixel:
            r.update({"F1 piksel-GT": ev.pixel["F1"], "AP piksel-GT": ev.pixel["AP"]})
        return r


def _mean(series, nd):
    v = pd.to_numeric(series, errors="coerce").dropna()
    return round(float(v.mean()), nd) if len(v) else None


def _auroc(d):
    from sklearn.metrics import roc_auc_score
    try:
        return round(float(roc_auc_score(d["Etiket"], d["Görüntü skoru"])), 3)
    except ValueError:
        return None


def aggregate(per: pd.DataFrame) -> pd.DataFrame:
    """Model bazında özet."""
    out = []
    for m, d in per.groupby("Model", sort=False):
        f = d[d["Etiket"] == 1]; a = d[d["Etiket"] == 0]
        r = {"Model": m, "n sahte": len(f), "n authentic": len(a)}
        for c in ("F1 bbox-GT", "IoU bbox-GT", "AP bbox-GT", "F1 piksel-GT", "AP piksel-GT"):
            r[c] = _mean(f[c], 4)
        r["Tespit TPR"] = _mean(f["Karar"], 3)
        r["Yanlış alarm FPR"] = _mean(a["Karar"], 3)
        r["Doğruluk"] = _mean(d["Doğru"], 3)
        r["Görüntü AUROC"] = _auroc(d) if (len(f) and len(a)) else None
        both = f.dropna(subset=["Ref F1@0.5", "Uyg. F1@0.5"])
        r["Yeniden üretim n"] = len(both)
        r["|ΔF1@0.5| ort."] = _mean((both["Uyg. F1@0.5"] - both["Ref F1@0.5"]).abs(), 4)
        r["|ΔAP| ort."] = _mean((both["Uyg. AP"] - both["Ref AP"]).abs(), 4)
        out.append(r)
    return pd.DataFrame(out)
