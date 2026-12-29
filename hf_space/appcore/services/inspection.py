"""services.inspection — tek modeli yüklü belge üzerinde çalıştırma (U-Net / YOLO ve ResNet-18 sekmeleri)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from ..domain.entities import DocumentInput
from ..domain.ground_truth import bbox_of, derive_pixel_gt
from ..domain.imaging import to_rgb
from ..domain.metrics import hist_metrics, image_score, postprocess, rectangularity
from ..domain.rendering import blend_heatmap, overlay
from ..formatting import fmt

SOURCE_ORIGINAL, SOURCE_PIPELINE = "Orijinal görüntü", "Pipeline çıktısı"
PATCH = 224


@dataclass(frozen=True)
class MapOptions:
    threshold: float
    use_otsu: bool
    morph: int
    gt_kind: str


@dataclass
class LocalizationReport:
    probability: np.ndarray
    overlay: np.ndarray
    binary: np.ndarray
    rows: list          # [(ölçüt, değer)]
    gt_note: str


@dataclass
class PatchReport:
    overlay: np.ndarray
    rows: list


def _uncalibrated(d) -> str:
    return "" if d.calibrated else ", kalibre değil"


def _mean_max(v) -> str:
    return f"{np.mean(v):.3f} / {np.max(v):.3f}" if v else "—"


class ModelInspector:
    def __init__(self, engine, policy, names):
        self._engine = engine
        self._policy = policy
        self._names = names

    def localize(self, model, img, source, doc: DocumentInput, opt: MapOptions) -> LocalizationReport:
        """img: modele giren görüntü (orijinal ya da pipeline çıktısı); doc: yüklü belge (GT buradan)."""
        pred = self._engine.predict([model], [], [img])[0][model]
        prob = pred.probability
        binm, thr = postprocess(prob, opt.threshold, opt.morph, opt.use_otsu)
        rect, box = rectangularity(binm)
        d = self._policy.for_map(model, image_score(prob))
        gt, note = self._ground_truth(img, doc, opt.gt_kind)
        rows = [("model", self._names.label(model)), ("girdi", source), ("cihaz", self._engine.compute.label),
                ("pencere sayısı", pred.n_windows), ("süre (s)", f"{pred.seconds:.2f}"),
                ("eşik", f"{thr:.2f}" + (" (Otsu)" if opt.use_otsu else "")),
                ("pozitif piksel", f"{int(binm.sum())} (%{100 * binm.mean():.3f})"),
                ("tahmin dikdörtgenselliği", fmt(rect, 2)), ("görüntü skoru (top-%1)", f"{d.score:.3f}"),
                ("görüntü kararı", f"{d.text} (eşik {d.threshold:.3f}{_uncalibrated(d)})")]
        if gt is not None:
            m = hist_metrics(prob, gt, thr)
            rows += [("F1@eşik", fmt(m["F1"])), ("IoU@eşik", fmt(m["IoU"])), ("AP (görüntü, kesin)", fmt(m["AP"])),
                     ("Oracle-F1", fmt(m["OracleF1"])), ("TP/FP/FN", f"{m['TP']}/{m['FP']}/{m['FN']}")]
        return LocalizationReport(prob, overlay(img, binm, gt, box), binm, rows, note)

    @staticmethod
    def _ground_truth(img, doc, kind) -> tuple[Optional[np.ndarray], str]:
        if kind.startswith("piksel"):
            if doc.authentic is not None and doc.authentic.shape[:2] == img.shape[:2]:
                return derive_pixel_gt(to_rgb(doc.image), doc.authentic)[0], "GT: piksel-değişim (D>8, morfolojik)"
            return None, "⚠ piksel GT için aynı boyutta authentic gerekir; GT yok."
        if doc.mask is None:
            return None, ""
        if doc.mask.shape == img.shape[:2]:
            return doc.mask > 127, "GT: resmî bbox maskesi"
        return None, "⚠ GT boyutu görüntüyle uyuşmuyor (geometrik adım?) — metrik hesaplanmadı."

    def classify(self, model, img, source, mask, stride) -> PatchReport:
        pred = self._engine.predict([], [model], [img], stride)[0][model]
        d = self._policy.for_patches(model, pred.scores)
        rows = [("model", self._names.label(model)), ("girdi", source), ("patch sayısı", len(pred.scores)), ("süre (s)", f"{pred.seconds:.2f}"),
                ("görüntü skoru (maks patch)", f"{d.score:.3f}"), (f"karar (eşik {d.threshold:.3f}{_uncalibrated(d)})", d.text),
                ("ortalama patch skoru", f"{np.mean([s for s, _, _ in pred.scores]):.3f}")]
        view = blend_heatmap(img, pred.heatmap)
        if mask is not None and mask.shape == img.shape[:2]:
            rows += self._gt_patch_rows(pred.scores, bbox_of(mask))
            view = overlay(view, None, mask > 127)
        return PatchReport(view, rows)

    @staticmethod
    def _gt_patch_rows(scores, box):
        if not box:
            return []
        x0, y0, x1, y1 = box
        hit, clean = [], []
        for s, y, x in scores:
            (clean if (x + PATCH <= x0 or x >= x1 or y + PATCH <= y0 or y >= y1) else hit).append(s)
        return [("GT ile kesişen patch skoru (ort/maks)", _mean_max(hit)), ("temiz patch skoru (ort/maks)", _mean_max(clean))]
